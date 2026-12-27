//+------------------------------------------------------------------+
//|                                            GradientBoosting.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai        |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_GRADIENTBOOSTING_MQH
#define FORGEAI_GRADIENTBOOSTING_MQH

//+------------------------------------------------------------------+
//|  GradientBoosting.mqh — GBDT nativo (estilo XGBoost / LightGBM)   |
//|                                                                   |
//|  Arboles CART por histograma + boosting por gradiente. 100% MQL5: |
//|  sin DLL, sin ONNX y sin Python en runtime.                       |
//|                                                                   |
//|  Objetivos:                                                       |
//|    GBDT_REGRESSION : L2 sobre etiqueta continua.                  |
//|    GBDT_BINARY     : logistica, y in {0,1} (probabilidad).        |
//|    GBDT_MULTICLASS : softmax, y in {0..K-1}.                      |
//|                                                                   |
//|  Persistencia:                                                    |
//|    Save()/Load()         binario .fgb (rapido, interno).          |
//|    SaveText()/LoadText() texto .fgb.txt compatible con            |
//|      tools/bridge/forgeai_xgboost_bridge.py, que exporta modelos  |
//|      entrenados con XGBoost o LightGBM en Python.                 |
//|                                                                   |
//|  Notas de implementacion:                                         |
//|    - El reparto usa "x <= threshold -> hijo izquierdo", igual que |
//|      XGBoost y LightGBM para variables numericas.                 |
//|    - Un valor NaN/Inf se envia al ultimo bin (rama derecha).      |
//|    - Las hojas guardan el margen SIN learning rate; el learning   |
//|      rate se aplica al sumar el arbol, como en XGBoost.           |
//|    - Los modelos importados de Python deben venir con             |
//|      learning_rate = 1.0 porque las hojas ya vienen encogidas.    |
//+------------------------------------------------------------------+

#define FGBDT_MAGIC            0x46474231   // 'FGB1'
#define FGBDT_FORMAT_VERSION   1
#define FGBDT_MAX_DEPTH_LIMIT  24
#define FGBDT_MAX_BINS_LIMIT   255
#define FGBDT_MAX_CLASSES      16
#define FGBDT_MAX_BIN_CELLS    20000000    // guarda de memoria para m_bins

//+------------------------------------------------------------------+
//| Objetivo de entrenamiento                                        |
//+------------------------------------------------------------------+
enum ENUM_GBDT_OBJECTIVE
  {
   GBDT_REGRESSION = 0,   // L2 sobre etiqueta continua
   GBDT_BINARY     = 1,   // logistica, y in {0,1}
   GBDT_MULTICLASS = 2    // softmax, y in {0..K-1}
  };

//+------------------------------------------------------------------+
//| Nodo de arbol. feature < 0 => hoja.                              |
//| Los indices left/right son absolutos dentro de m_nodes.          |
//+------------------------------------------------------------------+
struct SGBDTNode
  {
   int      feature;
   double   threshold;
   int      left;
   int      right;
   double   value;        // margen de la hoja (sin learning rate)
   double   gain;         // ganancia del split (importancia)
   int      n_samples;
  };

//+------------------------------------------------------------------+
//| CGBDTModel                                                       |
//+------------------------------------------------------------------+
class CGBDTModel
  {
private:
   ENUM_GBDT_OBJECTIVE m_objective;
   int      m_n_features;
   int      m_n_classes;
   int      m_n_rounds;
   int      m_n_trees;
   int      m_max_depth;
   int      m_max_bins;
   int      m_min_samples_leaf;
   double   m_learning_rate;
   double   m_lambda;
   double   m_gamma;
   double   m_subsample;
   double   m_base_score;
   uint     m_seed;
   bool     m_trained;
   string   m_last_error;

   //--- modelo
   SGBDTNode m_nodes[];
   int       m_tree_offset[];
   int       m_tree_count[];
   double    m_importance[];
   double    m_importance_total;

   //--- cache de entrenamiento (reutilizado entre arboles)
   double    m_edges[];
   int       m_edge_off[];
   int       m_edge_cnt[];
   int       m_bins[];
   double    m_hist_g[];
   double    m_hist_h[];
   int       m_hist_c[];

   //--- RNG determinista (xorshift32): no toca MathSrand global
   uint NextRand()
     {
      m_seed ^= (m_seed << 13);
      m_seed ^= (m_seed >> 17);
      m_seed ^= (m_seed << 5);
      if(m_seed == 0) m_seed = 0x9E3779B9;
      return m_seed;
     }

   double NextUniform()
     {
      return (double)(NextRand() & 0x00FFFFFF) / 16777216.0;
     }

   static double Sigmoid(const double z)
     {
      if(z >= 35.0)  return 1.0;
      if(z <= -35.0) return 0.0;
      return 1.0 / (1.0 + MathExp(-z));
     }

   //+---------------------------------------------------------------+
   //| Bordes de bin por cuantiles (una vez por feature)              |
   //+---------------------------------------------------------------+
   bool BuildBins(const double &X[], const int n, const int nf)
     {
      ArrayResize(m_edge_off, nf);
      ArrayResize(m_edge_cnt, nf);
      ArrayResize(m_edges, 0);

      double col[];
      ArrayResize(col, n);
      int max_bins_used = 1;

      for(int f = 0; f < nf; f++)
        {
         for(int i = 0; i < n; i++) col[i] = X[i * nf + f];
         ArraySort(col);

         //--- valores unicos ordenados
         double uniq[];
         int nu = 0;
         ArrayResize(uniq, n);
         for(int i = 0; i < n; i++)
           {
            if(!MathIsValidNumber(col[i])) continue;
            if(nu == 0 || col[i] > uniq[nu - 1] + 1e-15) { uniq[nu++] = col[i]; }
           }
         ArrayResize(uniq, nu);

         int nb = 0;
         m_edge_off[f] = ArraySize(m_edges);

         if(nu >= 2)
           {
            if(nu <= m_max_bins)
              {
               //--- cada valor unico es su propio bin
               nb = nu;
               ArrayResize(m_edges, m_edge_off[f] + nb);
               for(int b = 0; b < nb; b++) m_edges[m_edge_off[f] + b] = uniq[b];
              }
            else
              {
               //--- cuantiles equiespaciados
               ArrayResize(m_edges, m_edge_off[f] + m_max_bins);
               double last = -DBL_MAX;
               for(int b = 0; b < m_max_bins; b++)
                 {
                  int pos = (int)(((long)(b + 1) * (long)nu) / (long)m_max_bins) - 1;
                  if(pos < 0) pos = 0;
                  if(pos >= nu) pos = nu - 1;
                  double e = uniq[pos];
                  if(e <= last) e = last + 1e-12;
                  m_edges[m_edge_off[f] + b] = e;
                  last = e;
                  nb++;
                 }
              }
           }
         else
           {
            //--- feature constante o vacia: un solo bin, inservible para splits
            nb = 1;
            ArrayResize(m_edges, m_edge_off[f] + 1);
            m_edges[m_edge_off[f]] = (nu == 1 ? uniq[0] : 0.0);
           }

         m_edge_cnt[f] = nb;
         if(nb > max_bins_used) max_bins_used = nb;
        }

      ArrayResize(m_hist_g, max_bins_used);
      ArrayResize(m_hist_h, max_bins_used);
      ArrayResize(m_hist_c, max_bins_used);
      return true;
     }

   //+---------------------------------------------------------------+
   //| Bin de un valor: primer b tal que value <= edge[b]             |
   //+---------------------------------------------------------------+
   int BinIndex(const int f, const double value) const
     {
      int off = m_edge_off[f];
      int cnt = m_edge_cnt[f];
      if(cnt <= 0) return 0;
      if(!MathIsValidNumber(value)) return cnt - 1;   // NaN/Inf -> derecha

      int lo = 0, hi = cnt - 1;
      while(lo < hi)
        {
         int mid = (lo + hi) / 2;
         if(value <= m_edges[off + mid]) hi = mid;
         else                            lo = mid + 1;
        }
      return lo;
     }

   //+---------------------------------------------------------------+
   //| Muestreo de filas por arbol (sin reemplazo)                    |
   //+---------------------------------------------------------------+
   int BuildRowSample(const int n, int &out[])
     {
      ArrayResize(out, n);
      for(int i = 0; i < n; i++) out[i] = i;

      if(m_subsample >= 1.0) return n;

      int m = (int)MathRound((double)n * m_subsample);
      if(m < 1) m = 1;
      if(m > n) m = n;

      for(int i = 0; i < m; i++)
        {
         int span = n - i;
         int j = i + (int)(NextRand() % (uint)span);
         int t = out[i];
         out[i] = out[j];
         out[j] = t;
        }
      ArrayResize(out, m);
      return m;
     }

   //+---------------------------------------------------------------+
   //| Gradiente y hessiano por objetivo                              |
   //+---------------------------------------------------------------+
   void ComputeGradients(const double &raw[], const double &y[], const int n,
                         const int k, double &g[], double &h[]) const
     {
      ArrayResize(g, n);
      ArrayResize(h, n);

      if(m_objective == GBDT_REGRESSION)
        {
         for(int i = 0; i < n; i++)
           {
            g[i] = raw[i] - y[i];
            h[i] = 1.0;
           }
         return;
        }

      if(m_objective == GBDT_BINARY)
        {
         for(int i = 0; i < n; i++)
           {
            double p = Sigmoid(raw[i]);
            g[i] = p - y[i];
            double hh = p * (1.0 - p);
            h[i] = (hh < 1e-16 ? 1e-16 : hh);
           }
         return;
        }

      //--- multiclase softmax
      int K = m_n_classes;
      for(int i = 0; i < n; i++)
        {
         double zmax = raw[i * K];
         for(int c = 1; c < K; c++) if(raw[i * K + c] > zmax) zmax = raw[i * K + c];
         double sum = 0.0;
         for(int c = 0; c < K; c++) sum += MathExp(raw[i * K + c] - zmax);
         if(sum <= 0.0) sum = 1.0;
         double pk = MathExp(raw[i * K + k] - zmax) / sum;
         int label = (int)MathRound(y[i]);
         g[i] = pk - ((label == k) ? 1.0 : 0.0);
         double hh = 2.0 * pk * (1.0 - pk);
         h[i] = (hh < 1e-16 ? 1e-16 : hh);
        }
     }

   //+---------------------------------------------------------------+
   //| Crecimiento recursivo del arbol (indices locales)              |
   //+---------------------------------------------------------------+
   int BuildRec(int &idx[], const int n, const double &g[], const double &h[],
                const int depth, SGBDTNode &tree[], double &imp[])
     {
      double G = 0.0, H = 0.0;
      for(int i = 0; i < n; i++)
        {
         int s = idx[i];
         G += g[s];
         H += h[s];
        }

      SGBDTNode node;
      node.feature   = -1;
      node.threshold = 0.0;
      node.left      = -1;
      node.right     = -1;
      node.value     = -G / (H + m_lambda);
      node.gain      = 0.0;
      node.n_samples = n;

      int me = ArraySize(tree);
      ArrayResize(tree, me + 1);
      tree[me] = node;

      if(depth >= m_max_depth)              return me;
      if(n < 2 * m_min_samples_leaf)        return me;
      if(H <= 1e-12)                        return me;

      double parent = G * G / (H + m_lambda);
      double best_gain = 0.0;
      int    best_feature = -1;
      int    best_bin = -1;

      for(int f = 0; f < m_n_features; f++)
        {
         int nb = m_edge_cnt[f];
         if(nb < 2) continue;

         for(int b = 0; b < nb; b++)
           {
            m_hist_g[b] = 0.0;
            m_hist_h[b] = 0.0;
            m_hist_c[b] = 0;
           }

         for(int i = 0; i < n; i++)
           {
            int s = idx[i];
            int b = m_bins[s * m_n_features + f];
            m_hist_g[b] += g[s];
            m_hist_h[b] += h[s];
            m_hist_c[b]++;
           }

         double gl = 0.0, hl = 0.0;
         int    cl = 0;
         for(int b = 0; b < nb - 1; b++)
           {
            gl += m_hist_g[b];
            hl += m_hist_h[b];
            cl += m_hist_c[b];

            int cr = n - cl;
            if(cl < m_min_samples_leaf || cr < m_min_samples_leaf) continue;
            if(hl <= 1e-12) continue;

            double gr = G - gl;
            double hr = H - hl;
            if(hr <= 1e-12) continue;

            double gain = 0.5 * (gl * gl / (hl + m_lambda) +
                                 gr * gr / (hr + m_lambda) - parent) - m_gamma;
            if(gain > best_gain)
              {
               best_gain    = gain;
               best_feature = f;
               best_bin     = b;
              }
           }
        }

      if(best_feature < 0 || best_gain <= 1e-12) return me;

      //--- particion de las muestras del nodo
      int left_idx[], right_idx[];
      ArrayResize(left_idx, n);
      ArrayResize(right_idx, n);
      int nl = 0, nr = 0;
      for(int i = 0; i < n; i++)
        {
         int s = idx[i];
         int b = m_bins[s * m_n_features + best_feature];
         if(b <= best_bin) left_idx[nl++] = s;
         else              right_idx[nr++] = s;
        }
      ArrayResize(left_idx, nl);
      ArrayResize(right_idx, nr);

      if(nl == 0 || nr == 0) return me;

      tree[me].feature   = best_feature;
      tree[me].threshold = m_edges[m_edge_off[best_feature] + best_bin];
      tree[me].gain      = best_gain;
      imp[best_feature] += best_gain;

      int li = BuildRec(left_idx,  nl, g, h, depth + 1, tree, imp);
      int ri = BuildRec(right_idx, nr, g, h, depth + 1, tree, imp);

      tree[me].left  = li;
      tree[me].right = ri;
      return me;
     }

   //+---------------------------------------------------------------+
   //| Volcar arbol local a m_nodes con indices absolutos             |
   //+---------------------------------------------------------------+
   int AppendTree(SGBDTNode &tree[], double &imp[])
     {
      int off = ArraySize(m_nodes);
      int cnt = ArraySize(tree);
      if(cnt <= 0) return -1;

      ArrayResize(m_nodes, off + cnt);
      for(int i = 0; i < cnt; i++)
        {
         SGBDTNode nd = tree[i];
         if(nd.left  >= 0) nd.left  += off;
         if(nd.right >= 0) nd.right += off;
         m_nodes[off + i] = nd;
        }

      int t = ArraySize(m_tree_offset);
      ArrayResize(m_tree_offset, t + 1);
      ArrayResize(m_tree_count,  t + 1);
      m_tree_offset[t] = off;
      m_tree_count[t]  = cnt;

      for(int f = 0; f < ArraySize(imp); f++)
        {
         m_importance[f] += imp[f];
         m_importance_total += imp[f];
        }
      return t;
     }

   //+---------------------------------------------------------------+
   //| Prediccion de un arbol absoluto                                |
   //+---------------------------------------------------------------+
   double TreePredictAbs(const int t, const double &x[]) const
     {
      int node = m_tree_offset[t];
      int guard = 0;
      while(node >= 0 && node < ArraySize(m_nodes) && m_nodes[node].feature >= 0)
        {
         int f = m_nodes[node].feature;
         double v = (f < ArraySize(x) ? x[f] : 0.0);
         if(MathIsValidNumber(v) && v <= m_nodes[node].threshold) node = m_nodes[node].left;
         else                                                     node = m_nodes[node].right;
         if(++guard > 4 * FGBDT_MAX_DEPTH_LIMIT + 8) break;
        }
      if(node < 0 || node >= ArraySize(m_nodes)) return 0.0;
      return m_nodes[node].value;
     }

   //+---------------------------------------------------------------+
   //| Hoja alcanzada (indice absoluto) o -1 si el arbol esta roto   |
   //+---------------------------------------------------------------+
   int TreeLeafAbs(const int t, const double &x[]) const
     {
      if(t < 0 || t >= ArraySize(m_tree_offset)) return -1;
      int node  = m_tree_offset[t];
      int guard = 0;
      while(node >= 0 && node < ArraySize(m_nodes) && m_nodes[node].feature >= 0)
        {
         int    f = m_nodes[node].feature;
         double v = (f < ArraySize(x) ? x[f] : 0.0);
         if(MathIsValidNumber(v) && v <= m_nodes[node].threshold) node = m_nodes[node].left;
         else                                                     node = m_nodes[node].right;
         if(++guard > 4 * FGBDT_MAX_DEPTH_LIMIT + 8) return -1;
        }
      if(node < 0 || node >= ArraySize(m_nodes)) return -1;
      return node;
     }

   //+---------------------------------------------------------------+
   //| Margen de cada clase (solo multiclase)                        |
   //+---------------------------------------------------------------+
   void ComputeMargins(const double &x[], double &z[]) const
     {
      int K = MathMax(1, m_n_classes);
      ArrayResize(z, K);
      for(int k = 0; k < K; k++)
        {
         double s = m_base_score;
         for(int r = 0; r < m_n_rounds; r++)
            s += m_learning_rate * TreePredictAbs(r * K + k, x);
         z[k] = s;
        }
     }

   //+---------------------------------------------------------------+
   //| Gradientes (g, h) del objetivo para la muestra i, clase k      |
   //| `raw` esta aplanado row-major con K columnas.                  |
   //+---------------------------------------------------------------+
   void GradientsAt(const double &raw[], const int i, const int k,
                    const double label, double &g, double &h) const
     {
      int K = MathMax(1, m_n_classes);
      if(m_objective == GBDT_MULTICLASS)
        {
         double zmax = -DBL_MAX;
         for(int c = 0; c < K; c++)
            if(raw[i * K + c] > zmax) zmax = raw[i * K + c];
         double sum = 0.0;
         for(int c = 0; c < K; c++) sum += MathExp(raw[i * K + c] - zmax);
         if(sum <= 0.0) sum = 1.0;
         double p   = MathExp(raw[i * K + k] - zmax) / sum;
         int    lbl = (int)MathRound(label);
         g = p - (lbl == k ? 1.0 : 0.0);
         h = 2.0 * p * (1.0 - p);
        }
      else if(m_objective == GBDT_BINARY)
        {
         double p = Sigmoid(raw[i * K]);
         g = p - label;
         h = p * (1.0 - p);
        }
      else
        {
         g = raw[i * K] - label;
         h = 1.0;
        }
      if(!MathIsValidNumber(g)) g = 0.0;
      if(!MathIsValidNumber(h) || h < 1e-6) h = 1e-6;
     }

   //+---------------------------------------------------------------+
   //| Copia vector -> double[] (la API de prediccion usa arrays)     |
   //+---------------------------------------------------------------+
   static void ToRowArray(const vector &x, double &out[])
     {
      int n = (int)x.Size();
      ArrayResize(out, (n > 0 ? n : 1));
      for(int i = 0; i < n; i++) out[i] = x[i];
     }

   //+---------------------------------------------------------------+
   //| Entrenamiento sobre buffer plano row-major                     |
   //+---------------------------------------------------------------+
   bool FitInternal(const double &X[], const double &y[], const int n, const int nf)
     {
      Clear();

      if(n < 2 || nf < 1)
        { m_last_error = "Fit: se necesitan al menos 2 filas y 1 feature"; return false; }
      if((long)n * (long)nf > (long)FGBDT_MAX_BIN_CELLS)
        { m_last_error = "Fit: dataset demasiado grande para el cache de bins"; return false; }
      if(m_max_depth < 1 || m_max_depth > FGBDT_MAX_DEPTH_LIMIT)
        { m_last_error = "Fit: max_depth fuera de rango"; return false; }
      if(m_learning_rate <= 0.0)
        { m_last_error = "Fit: learning_rate debe ser > 0"; return false; }
      if(m_min_samples_leaf < 1) m_min_samples_leaf = 1;
      if(m_lambda < 0.0) m_lambda = 0.0;

      m_n_features = nf;

      //--- numero de clases segun objetivo
      if(m_objective == GBDT_MULTICLASS)
        {
         int maxlbl = 0;
         for(int i = 0; i < n; i++)
           {
            int lbl = (int)MathRound(y[i]);
            if(lbl > maxlbl) maxlbl = lbl;
           }
         m_n_classes = maxlbl + 1;
         if(m_n_classes < 2 || m_n_classes > FGBDT_MAX_CLASSES)
           { m_last_error = "Fit: multiclase requiere 2..16 clases"; return false; }
        }
      else m_n_classes = 1;

      if(m_n_rounds < 1) m_n_rounds = 1;
      m_n_trees = m_n_rounds * m_n_classes;

      //--- bins
      if(!BuildBins(X, n, nf))
        { m_last_error = "Fit: no se pudieron construir los bins"; return false; }

      ArrayResize(m_bins, n * nf);
      for(int i = 0; i < n; i++)
         for(int f = 0; f < nf; f++)
            m_bins[i * nf + f] = BinIndex(f, X[i * nf + f]);

      //--- base score
      if(m_objective == GBDT_REGRESSION)
        {
         double sum = 0.0;
         for(int i = 0; i < n; i++) sum += y[i];
         m_base_score = sum / (double)n;
        }
      else if(m_objective == GBDT_BINARY)
        {
         double sum = 0.0;
         for(int i = 0; i < n; i++) sum += (y[i] > 0.5 ? 1.0 : 0.0);
         double p = sum / (double)n;
         if(p < 1e-6) p = 1e-6;
         if(p > 1.0 - 1e-6) p = 1.0 - 1e-6;
         m_base_score = MathLog(p / (1.0 - p));
        }
      else m_base_score = 0.0;

      //--- margen acumulado
      int K = m_n_classes;
      double raw[];
      ArrayResize(raw, n * K);
      for(int i = 0; i < n * K; i++) raw[i] = m_base_score;

      ArrayResize(m_importance, nf);
      ArrayInitialize(m_importance, 0.0);
      m_importance_total = 0.0;

      //--- boosting
      int row_idx[];
      double g[], h[];
      double row[];

      for(int r = 0; r < m_n_rounds; r++)
        {
         int n_use = BuildRowSample(n, row_idx);

         for(int k = 0; k < K; k++)
           {
            ComputeGradients(raw, y, n, k, g, h);

            SGBDTNode tree[];
            double imp[];
            ArrayResize(imp, nf);
            ArrayInitialize(imp, 0.0);

            int idx[];
            ArrayResize(idx, n_use);
            for(int i = 0; i < n_use; i++) idx[i] = row_idx[i];

            BuildRec(idx, n_use, g, h, 0, tree, imp);
            int t = AppendTree(tree, imp);
            if(t < 0) { m_last_error = "Fit: arbol vacio"; return false; }

            //--- actualizar margen con el arbol recien anadido
            ArrayResize(row, nf);
            for(int i = 0; i < n; i++)
              {
               for(int f = 0; f < nf; f++) row[f] = X[i * nf + f];
               raw[i * K + k] += m_learning_rate * TreePredictAbs(t, row);
              }
           }
        }

      m_trained = true;
      m_last_error = "";
      return true;
     }

public:
                     CGBDTModel()
     {
      m_objective        = GBDT_REGRESSION;
      m_n_features       = 0;
      m_n_classes        = 1;
      m_n_rounds         = 100;
      m_n_trees          = 0;
      m_max_depth        = 4;
      m_max_bins         = 64;
      m_min_samples_leaf = 5;
      m_learning_rate    = 0.1;
      m_lambda           = 1.0;
      m_gamma            = 0.0;
      m_subsample        = 1.0;
      m_base_score       = 0.0;
      m_seed             = 42;
      m_trained          = false;
      m_last_error       = "";
      m_importance_total = 0.0;
     }

                    ~CGBDTModel() {}

   //+---------------------------------------------------------------+
   //| Configuracion del booster                                      |
   //+---------------------------------------------------------------+
   void Configure(const ENUM_GBDT_OBJECTIVE objective,
                  const int    n_estimators,
                  const double learning_rate,
                  const int    max_depth,
                  const int    min_samples_leaf = 5,
                  const double lambda_ = 1.0,
                  const double gamma_ = 0.0,
                  const double subsample = 1.0,
                  const int    max_bins = 64,
                  const uint   seed = 42)
     {
      m_objective        = objective;
      m_n_rounds         = (n_estimators > 0 ? n_estimators : 1);
      m_learning_rate    = (learning_rate > 0.0 ? learning_rate : 0.1);
      m_max_depth        = MathMax(1, MathMin(max_depth, FGBDT_MAX_DEPTH_LIMIT));
      m_min_samples_leaf = MathMax(1, min_samples_leaf);
      m_lambda           = MathMax(0.0, lambda_);
      m_gamma            = MathMax(0.0, gamma_);
      m_subsample        = (subsample > 0.0 && subsample <= 1.0 ? subsample : 1.0);
      m_max_bins         = MathMax(2, MathMin(max_bins, FGBDT_MAX_BINS_LIMIT));
      m_seed             = (seed == 0 ? 42 : seed);
      m_trained          = false;
     }

   //+---------------------------------------------------------------+
   //| Entrenamiento                                                 |
   //+---------------------------------------------------------------+
   bool Fit(const matrix &X, const vector &y)
     {
      int n  = (int)X.Rows();
      int nf = (int)X.Cols();
      if(n <= 0 || nf <= 0 || (int)y.Size() != n)
        { m_last_error = "Fit: dimensiones invalidas"; return false; }

      double flat[];
      ArrayResize(flat, n * nf);
      for(int i = 0; i < n; i++)
         for(int f = 0; f < nf; f++)
            flat[i * nf + f] = X[i][f];

      double yv[];
      ArrayResize(yv, n);
      for(int i = 0; i < n; i++) yv[i] = y[i];

      return FitInternal(flat, yv, n, nf);
     }

   bool Fit(const double &X[], const double &y[], const int n_samples, const int n_features)
     {
      if(n_samples <= 0 || n_features <= 0) { m_last_error = "Fit: dimensiones invalidas"; return false; }
      if(ArraySize(X) < n_samples * n_features || ArraySize(y) < n_samples)
        { m_last_error = "Fit: buffers menores que n_samples*n_features"; return false; }
      return FitInternal(X, y, n_samples, n_features);
     }

   //+---------------------------------------------------------------+
   //| Inferencia                                                    |
   //+---------------------------------------------------------------+
   double PredictRaw(const double &x[]) const
     {
      if(!m_trained) return 0.0;
      double s = m_base_score;
      if(m_objective == GBDT_MULTICLASS)
        {
         //--- margen de la clase 0: base + lr * suma de TreePredictAbs(r*K, x)
         //--- sobre TODAS las rondas r. Solo se usan los indices r*K < m_n_trees.
         //--- PredictProba(x, out[]) devuelve las K clases.
         int K = MathMax(1, m_n_classes);
         for(int r = 0; r < m_n_rounds && r * K < m_n_trees; r++)
            s += m_learning_rate * TreePredictAbs(r * K, x);
         return s;
        }
      for(int t = 0; t < m_n_trees; t++)
         s += m_learning_rate * TreePredictAbs(t, x);
      return s;
     }

   double PredictProba(const double &x[]) const
     {
      if(!m_trained) return 0.0;

      if(m_objective == GBDT_BINARY)   return Sigmoid(PredictRaw(x));
      if(m_objective == GBDT_REGRESSION) return PredictRaw(x);

      double out[];
      if(!PredictProba(x, out) || ArraySize(out) == 0) return 0.0;
      double best = out[0];
      for(int i = 1; i < ArraySize(out); i++) if(out[i] > best) best = out[i];
      return best;
     }

   bool PredictProba(const double &x[], double &out[]) const
     {
      if(!m_trained) { ArrayResize(out, 0); return false; }

      if(m_objective != GBDT_MULTICLASS)
        {
         ArrayResize(out, 1);
         out[0] = PredictProba(x);
         return true;
        }

      int K = m_n_classes;
      double z[];
      ArrayResize(z, K);
      double zmax = -DBL_MAX;
      for(int k = 0; k < K; k++)
        {
         double s = m_base_score;
         for(int r = 0; r < m_n_rounds; r++)
            s += m_learning_rate * TreePredictAbs(r * K + k, x);
         z[k] = s;
         if(s > zmax) zmax = s;
        }

      double sum = 0.0;
      for(int k = 0; k < K; k++)
        {
         z[k] = MathExp(z[k] - zmax);
         sum += z[k];
        }
      if(sum <= 0.0) sum = 1.0;

      ArrayResize(out, K);
      for(int k = 0; k < K; k++) out[k] = z[k] / sum;
      return true;
     }

   int PredictClass(const double &x[]) const
     {
      if(!m_trained) return -1;

      if(m_objective == GBDT_REGRESSION) return (int)MathRound(PredictRaw(x));

      if(m_objective == GBDT_BINARY) return (PredictProba(x) >= 0.5 ? 1 : 0);

      double out[];
      if(!PredictProba(x, out) || ArraySize(out) == 0) return -1;
      int best = 0;
      for(int i = 1; i < ArraySize(out); i++) if(out[i] > out[best]) best = i;
      return best;
     }

   bool PredictBatch(const matrix &X, vector &out) const
     {
      int n = (int)X.Rows();
      int nf = (int)X.Cols();
      if(!m_trained || n <= 0 || nf != m_n_features) { out.Init(0); return false; }

      double row[];
      ArrayResize(row, nf);
      out.Init(n);

      for(int i = 0; i < n; i++)
        {
         for(int f = 0; f < nf; f++) row[f] = X[i][f];
         if(m_objective == GBDT_MULTICLASS) out[i] = (double)PredictClass(row);
         else                               out[i] = PredictRaw(row);
        }
      return true;
     }

   //+---------------------------------------------------------------+
   //| Inferencia desde vector (comodidad para EAs)                  |
   //+---------------------------------------------------------------+
   double PredictRaw(const vector &x) const
     {
      double buf[];
      ToRowArray(x, buf);
      return PredictRaw(buf);
     }

   double PredictProba(const vector &x) const
     {
      double buf[];
      ToRowArray(x, buf);
      return PredictProba(buf);
     }

   int PredictClass(const vector &x) const
     {
      double buf[];
      ToRowArray(x, buf);
      return PredictClass(buf);
     }

   //+---------------------------------------------------------------+
   //| AJUSTE OFFLINE DE HOJAS (refit de LightGBM / XGBoost)         |
   //|                                                               |
   //| Mantiene la ESTRUCTURA de los arboles (splits intactos) y      |
   //| reestima SOLO el valor de cada hoja con un paso de Newton      |
   //| sobre datos nuevos:   hoja = -G / (H + lambda)                 |
   //|                                                               |
   //| Se procesa arbol a arbol en el orden del boosting y, antes de  |
   //| calcular el gradiente, se DESCUENTA la contribucion actual de  |
   //| ese arbol (leave-one-tree-out): asi el residuo que ve la hoja  |
   //| es el que le corresponde y no se realimenta a si misma.        |
   //|                                                               |
   //| `decay` mezcla con el valor previo, como refit_decay_rate:     |
   //|   1.0 -> no cambia nada     0.0 -> reemplaza por completo      |
   //| Valores intermedios (0.5-0.9) recalibran sin olvidar el modelo. |
   //|                                                               |
   //| Uso: recalibrar un modelo congelado con la ventana mas reciente |
   //| sin reentrenar splits (no hay busqueda de estructura, luego no  |
   //| hay nueva fuga de informacion). Solo datos, no estado online.   |
   //+---------------------------------------------------------------+
   bool RefitLeaves(const double &X[], const double &y[], const int n,
                    const int nf, const double decay = 1.0)
     {
      if(!m_trained) { m_last_error = "RefitLeaves: modelo sin entrenar"; return false; }
      if(n < 1 || nf != m_n_features) { m_last_error = "RefitLeaves: dimensiones invalidas"; return false; }
      if(ArraySize(X) < n * nf || ArraySize(y) < n) { m_last_error = "RefitLeaves: buffers menores que n*nf"; return false; }
      if(m_n_trees != m_n_classes * m_n_rounds) { m_last_error = "RefitLeaves: estructura inconsistente"; return false; }
      long cost = (long)n * (long)m_n_trees * (long)MathMax(1, m_max_depth);
      if(cost > 8L * (long)FGBDT_MAX_BIN_CELLS) { m_last_error = "RefitLeaves: coste excesivo"; return false; }

      double dcy = (decay < 0.0 ? 0.0 : (decay > 1.0 ? 1.0 : decay));
      int    K   = MathMax(1, m_n_classes);

      double row[];
      ArrayResize(row, nf);

      //--- margen actual de cada muestra (K columnas si es multiclase)
      double raw[];
      ArrayResize(raw, n * K);
      for(int i = 0; i < n; i++)
        {
         for(int f = 0; f < nf; f++) row[f] = X[i * nf + f];
         if(m_objective == GBDT_MULTICLASS)
           {
            double z[];
            ComputeMargins(row, z);
            for(int k = 0; k < K; k++) raw[i * K + k] = z[k];
           }
         else
            raw[i * K] = PredictRaw(row);
        }

      int    leafIdx[];
      ArrayResize(leafIdx, n);
      int    leafNode[];
      double leafG[], leafH[];
      int    leafCnt[];

      int updated = 0;

      for(int r = 0; r < m_n_rounds; r++)
        {
         for(int k = 0; k < K; k++)
           {
            int t = r * K + k;

            //--- 1) quitar la contribucion actual del arbol t y localizar hojas
            for(int i = 0; i < n; i++)
              {
               for(int f = 0; f < nf; f++) row[f] = X[i * nf + f];
               int nd = TreeLeafAbs(t, row);
               leafIdx[i] = nd;
               if(nd >= 0) raw[i * K + k] -= m_learning_rate * m_nodes[nd].value;
              }

            //--- 2) acumular G/H por hoja
            ArrayResize(leafNode, 0);
            ArrayResize(leafG, 0);
            ArrayResize(leafH, 0);
            ArrayResize(leafCnt, 0);

            for(int i = 0; i < n; i++)
              {
               if(leafIdx[i] < 0) continue;
               double g, h;
               GradientsAt(raw, i, k, y[i], g, h);

               int pos = -1;
               int cnt = ArraySize(leafNode);
               for(int j = 0; j < cnt; j++)
                  if(leafNode[j] == leafIdx[i]) { pos = j; break; }
               if(pos < 0)
                 {
                  pos = cnt;
                  ArrayResize(leafNode, pos + 1);
                  ArrayResize(leafG,    pos + 1);
                  ArrayResize(leafH,    pos + 1);
                  ArrayResize(leafCnt,  pos + 1);
                  leafNode[pos] = leafIdx[i];
                  leafG[pos]    = 0.0;
                  leafH[pos]    = 0.0;
                  leafCnt[pos]  = 0;
                 }
               leafG[pos] += g;
               leafH[pos] += h;
               leafCnt[pos]++;
              }

            //--- 3) reestimar la hoja (Newton + mezcla con el valor previo)
            int nleaf = ArraySize(leafNode);
            for(int j = 0; j < nleaf; j++)
              {
               if(leafCnt[j] < 1) continue;
               double old = m_nodes[leafNode[j]].value;
               double fit = -leafG[j] / (leafH[j] + m_lambda);
               if(!MathIsValidNumber(fit)) continue;
               m_nodes[leafNode[j]].value = (1.0 - dcy) * fit + dcy * old;
               updated++;
              }

            //--- 4) reinyectar la nueva contribucion en el margen
            for(int i = 0; i < n; i++)
              {
               if(leafIdx[i] < 0) continue;
               raw[i * K + k] += m_learning_rate * m_nodes[leafIdx[i]].value;
              }
           }
        }

      if(updated <= 0) { m_last_error = "RefitLeaves: ninguna hoja actualizada"; return false; }
      m_last_error = "";
      return true;
     }

   bool RefitLeaves(const matrix &X, const vector &y, const double decay = 1.0)
     {
      int n  = (int)X.Rows();
      int nf = (int)X.Cols();
      if(n < 1 || nf < 1 || (int)y.Size() < n)
        { m_last_error = "RefitLeaves: dimensiones invalidas"; return false; }

      double xf[], yf[];
      ArrayResize(xf, n * nf);
      ArrayResize(yf, n);
      for(int i = 0; i < n; i++)
        {
         for(int f = 0; f < nf; f++) xf[i * nf + f] = X[i][f];
         yf[i] = y[i];
        }
      return RefitLeaves(xf, yf, n, nf, decay);
     }

   //| Ventana [first_row, first_row+count) del dataset: recalibra con
   //| la parte mas reciente sin tocar el resto de la historia.
   bool RefitLeavesWindow(const matrix &X, const vector &y, const int first_row,
                          const int count, const double decay = 1.0)
     {
      int n  = (int)X.Rows();
      int nf = (int)X.Cols();
      if(first_row < 0 || count < 1 || first_row + count > n || (int)y.Size() < first_row + count)
        { m_last_error = "RefitLeavesWindow: ventana fuera de rango"; return false; }

      double xf[], yf[];
      ArrayResize(xf, count * nf);
      ArrayResize(yf, count);
      for(int i = 0; i < count; i++)
        {
         for(int f = 0; f < nf; f++) xf[i * nf + f] = X[first_row + i][f];
         yf[i] = y[first_row + i];
        }
      return RefitLeaves(xf, yf, count, nf, decay);
     }

   //+---------------------------------------------------------------+
   //| Consulta                                                      |
   //+---------------------------------------------------------------+
   bool   IsTrained()  const { return m_trained; }
   int    NFeatures()  const { return m_n_features; }
   int    NClasses()   const { return m_n_classes; }
   int    NRounds()    const { return m_n_rounds; }
   int    NTrees()     const { return m_n_trees; }
   int    NNodes()     const { return ArraySize(m_nodes); }
   double BaseScore()  const { return m_base_score; }
   double LearningRate() const { return m_learning_rate; }
   ENUM_GBDT_OBJECTIVE Objective() const { return m_objective; }
   string LastError()  const { return m_last_error; }

   string ObjectiveName() const
     {
      switch(m_objective)
        {
         case GBDT_BINARY:     return "binary";
         case GBDT_MULTICLASS: return "multiclass";
         default:              return "regression";
        }
     }

   double FeatureImportance(const int idx) const
     {
      if(idx < 0 || idx >= ArraySize(m_importance)) return 0.0;
      if(m_importance_total <= 0.0) return 0.0;
      return m_importance[idx] / m_importance_total;
     }

   string Describe() const
     {
      return StringFormat("CGBDTModel(obj=%s trees=%d nodes=%d features=%d classes=%d depth=%d lr=%.4f base=%.5f trained=%s)",
                          ObjectiveName(), m_n_trees, ArraySize(m_nodes), m_n_features,
                          m_n_classes, m_max_depth, m_learning_rate, m_base_score,
                          (m_trained ? "yes" : "no"));
     }

   void Clear()
     {
      ArrayResize(m_nodes, 0);
      ArrayResize(m_tree_offset, 0);
      ArrayResize(m_tree_count, 0);
      ArrayResize(m_edges, 0);
      ArrayResize(m_edge_off, 0);
      ArrayResize(m_edge_cnt, 0);
      ArrayResize(m_bins, 0);
      ArrayResize(m_importance, 0);
      m_importance_total = 0.0;
      m_n_trees  = 0;
      m_trained  = false;
      m_last_error = "";
     }

   //+---------------------------------------------------------------+
   //| Persistencia binaria (.fgb)                                   |
   //+---------------------------------------------------------------+
   bool Save(const string filename) const
     {
      int h = FileOpen(filename, FILE_WRITE | FILE_BIN);
      if(h == INVALID_HANDLE) return false;

      FileWriteInteger(h, FGBDT_MAGIC, INT_VALUE);
      FileWriteInteger(h, FGBDT_FORMAT_VERSION, INT_VALUE);
      FileWriteInteger(h, (int)m_objective, INT_VALUE);
      FileWriteInteger(h, m_n_features, INT_VALUE);
      FileWriteInteger(h, m_n_classes, INT_VALUE);
      FileWriteInteger(h, m_n_rounds, INT_VALUE);
      FileWriteInteger(h, m_n_trees, INT_VALUE);
      FileWriteInteger(h, m_max_depth, INT_VALUE);
      FileWriteInteger(h, m_max_bins, INT_VALUE);
      FileWriteInteger(h, m_min_samples_leaf, INT_VALUE);
      FileWriteDouble(h, m_learning_rate);
      FileWriteDouble(h, m_lambda);
      FileWriteDouble(h, m_gamma);
      FileWriteDouble(h, m_subsample);
      FileWriteDouble(h, m_base_score);
      FileWriteInteger(h, m_trained ? 1 : 0, INT_VALUE);

      int nt = ArraySize(m_tree_offset);
      FileWriteInteger(h, nt, INT_VALUE);
      for(int t = 0; t < nt; t++)
        {
         FileWriteInteger(h, m_tree_offset[t], INT_VALUE);
         FileWriteInteger(h, m_tree_count[t], INT_VALUE);
        }

      int nn = ArraySize(m_nodes);
      FileWriteInteger(h, nn, INT_VALUE);
      for(int i = 0; i < nn; i++)
        {
         FileWriteInteger(h, m_nodes[i].feature, INT_VALUE);
         FileWriteDouble(h, m_nodes[i].threshold);
         FileWriteInteger(h, m_nodes[i].left, INT_VALUE);
         FileWriteInteger(h, m_nodes[i].right, INT_VALUE);
         FileWriteDouble(h, m_nodes[i].value);
         FileWriteDouble(h, m_nodes[i].gain);
         FileWriteInteger(h, m_nodes[i].n_samples, INT_VALUE);
        }

      int ni = ArraySize(m_importance);
      FileWriteInteger(h, ni, INT_VALUE);
      for(int i = 0; i < ni; i++) FileWriteDouble(h, m_importance[i]);
      FileWriteDouble(h, m_importance_total);

      FileClose(h);
      return true;
     }

   bool Load(const string filename)
     {
      Clear();

      int h = FileOpen(filename, FILE_READ | FILE_BIN);
      if(h == INVALID_HANDLE) { m_last_error = "Load: no se pudo abrir " + filename; return false; }

      bool ok = true;
      int magic = FileReadInteger(h, INT_VALUE);
      int ver   = FileReadInteger(h, INT_VALUE);
      if(magic != FGBDT_MAGIC || ver != FGBDT_FORMAT_VERSION) ok = false;

      if(ok)
        {
         m_objective        = (ENUM_GBDT_OBJECTIVE)FileReadInteger(h, INT_VALUE);
         m_n_features       = FileReadInteger(h, INT_VALUE);
         m_n_classes        = FileReadInteger(h, INT_VALUE);
         m_n_rounds         = FileReadInteger(h, INT_VALUE);
         m_n_trees          = FileReadInteger(h, INT_VALUE);
         m_max_depth        = FileReadInteger(h, INT_VALUE);
         m_max_bins         = FileReadInteger(h, INT_VALUE);
         m_min_samples_leaf = FileReadInteger(h, INT_VALUE);
         m_learning_rate    = FileReadDouble(h);
         m_lambda           = FileReadDouble(h);
         m_gamma            = FileReadDouble(h);
         m_subsample        = FileReadDouble(h);
         m_base_score       = FileReadDouble(h);
         m_trained          = (FileReadInteger(h, INT_VALUE) != 0);

         int nt = FileReadInteger(h, INT_VALUE);
         if(nt < 0 || nt > 100000) ok = false;
         else
           {
            ArrayResize(m_tree_offset, nt);
            ArrayResize(m_tree_count, nt);
            for(int t = 0; t < nt; t++)
              {
               m_tree_offset[t] = FileReadInteger(h, INT_VALUE);
               m_tree_count[t]  = FileReadInteger(h, INT_VALUE);
              }
           }
        }

      if(ok)
        {
         int nn = FileReadInteger(h, INT_VALUE);
         if(nn < 0 || nn > 20000000) ok = false;
         else
           {
            ArrayResize(m_nodes, nn);
            for(int i = 0; i < nn; i++)
              {
               m_nodes[i].feature   = FileReadInteger(h, INT_VALUE);
               m_nodes[i].threshold = FileReadDouble(h);
               m_nodes[i].left      = FileReadInteger(h, INT_VALUE);
               m_nodes[i].right     = FileReadInteger(h, INT_VALUE);
               m_nodes[i].value     = FileReadDouble(h);
               m_nodes[i].gain      = FileReadDouble(h);
               m_nodes[i].n_samples = FileReadInteger(h, INT_VALUE);
              }
           }
        }

      if(ok)
        {
         int ni = FileReadInteger(h, INT_VALUE);
         if(ni < 0 || ni > 4096) ok = false;
         else
           {
            ArrayResize(m_importance, ni);
            for(int i = 0; i < ni; i++) m_importance[i] = FileReadDouble(h);
            m_importance_total = FileReadDouble(h);
           }
        }

      FileClose(h);

      if(!ok)
        {
         Clear();
         m_last_error = "Load: archivo corrupto o formato desconocido";
         return false;
        }

      if(ArraySize(m_importance) != m_n_features)
        {
         ArrayResize(m_importance, m_n_features);
         m_importance_total = 0.0;
        }
      return true;
     }

   //+---------------------------------------------------------------+
   //| Serializacion numerica exacta para el formato de texto.        |
   //| Los umbrales de split coinciden con valores del dataset, asi   |
   //| que redondear el umbral invierte ramas en la frontera exacta.  |
   //| %.17g garantiza ida y vuelta exacta del double (IEEE-754).     |
   //+---------------------------------------------------------------+
   static string NumToText(const double v)
     {
      if(!MathIsValidNumber(v)) return "0.0000000000000000";
      //--- %.17g (17 digitos significativos) reproduce el double exacto
      string s = StringFormat("%.17g", v);
      if(StringToDouble(s) == v) return s;
      //--- respaldo sin notacion cientifica (por si el parser no la admite)
      return StringFormat("%.40f", v);
     }

   //+---------------------------------------------------------------+
   //| Persistencia en texto (.fgb.txt)                              |
   //| Formato estable para el puente Python (XGBoost / LightGBM).    |
   //| Los indices left/right son LOCALES al bloque de cada arbol.    |
   //+---------------------------------------------------------------+
   bool SaveText(const string filename) const
     {
      int h = FileOpen(filename, FILE_WRITE | FILE_TXT | FILE_ANSI);
      if(h == INVALID_HANDLE) return false;

      FileWrite(h, "# ForgeAI-BoostedTrees " + IntegerToString(FGBDT_FORMAT_VERSION));
      FileWrite(h, "objective " + IntegerToString((int)m_objective));
      FileWrite(h, "n_features " + IntegerToString(m_n_features));
      FileWrite(h, "n_classes " + IntegerToString(m_n_classes));
      FileWrite(h, "n_rounds " + IntegerToString(m_n_rounds));
      FileWrite(h, "n_trees " + IntegerToString(ArraySize(m_tree_offset)));
      FileWrite(h, "base_score " + NumToText(m_base_score));
      FileWrite(h, "learning_rate " + NumToText(m_learning_rate));
      FileWrite(h, "max_depth " + IntegerToString(m_max_depth));
      FileWrite(h, "max_bins " + IntegerToString(m_max_bins));

      int nt = ArraySize(m_tree_offset);
      for(int t = 0; t < nt; t++)
        {
         int off = m_tree_offset[t];
         int cnt = m_tree_count[t];
         FileWrite(h, "tree " + IntegerToString(t) + " " + IntegerToString(cnt));
         for(int i = 0; i < cnt; i++)
           {
            int a = off + i;
            int l = (m_nodes[a].left  >= 0 ? m_nodes[a].left  - off : -1);
            int r = (m_nodes[a].right >= 0 ? m_nodes[a].right - off : -1);
            FileWrite(h, StringFormat("node %d %s %d %d %s",
                                      m_nodes[a].feature,
                                      NumToText(m_nodes[a].threshold),
                                      l, r,
                                      NumToText(m_nodes[a].value)));
           }
        }

      FileClose(h);
      return true;
     }

   bool LoadText(const string filename)
     {
      Clear();

      int h = FileOpen(filename, FILE_READ | FILE_TXT | FILE_ANSI);
      if(h == INVALID_HANDLE) { m_last_error = "LoadText: no se pudo abrir " + filename; return false; }

      //--- cabecera con valores por defecto
      int    objective = 0;
      int    nf = 0, K = 1, rounds = 0, depth = 4, bins = 64;
      double base = 0.0, lr = 1.0;
      int    declared_trees = -1;

      string parts[];
      SGBDTNode tree[];
      bool ok = true;
      int  cur_expect = 0;
      int  cur_read = 0;

      while(!FileIsEnding(h) && ok)
        {
         string line = FileReadString(h);
         if(StringLen(line) == 0) continue;
         if(StringGetCharacter(line, 0) == '#') continue;

         int np = StringSplit(line, ' ', parts);
         if(np <= 0) continue;

         if(parts[0] == "objective"   && np >= 2) { objective = (int)StringToInteger(parts[1]); continue; }
         if(parts[0] == "n_features"  && np >= 2) { nf = (int)StringToInteger(parts[1]); continue; }
         if(parts[0] == "n_classes"   && np >= 2) { K = (int)StringToInteger(parts[1]); continue; }
         if(parts[0] == "n_rounds"    && np >= 2) { rounds = (int)StringToInteger(parts[1]); continue; }
         if(parts[0] == "n_trees"     && np >= 2) { declared_trees = (int)StringToInteger(parts[1]); continue; }
         if(parts[0] == "base_score"  && np >= 2) { base = StringToDouble(parts[1]); continue; }
         if(parts[0] == "learning_rate" && np >= 2) { lr = StringToDouble(parts[1]); continue; }
         if(parts[0] == "max_depth"   && np >= 2) { depth = (int)StringToInteger(parts[1]); continue; }
         if(parts[0] == "max_bins"    && np >= 2) { bins = (int)StringToInteger(parts[1]); continue; }

         if(parts[0] == "tree" && np >= 3)
           {
            //--- cerrar bloque anterior
            if(ArraySize(tree) > 0 && cur_read != cur_expect) { ok = false; break; }

            ArrayResize(tree, 0);
            cur_expect = (int)StringToInteger(parts[2]);
            cur_read = 0;
            if(cur_expect <= 0) { ok = false; break; }
            ArrayResize(tree, cur_expect);
            continue;
           }

         if(parts[0] == "node" && np >= 6)
           {
            if(cur_read >= cur_expect) { ok = false; break; }
            SGBDTNode nd;
            nd.feature   = (int)StringToInteger(parts[1]);
            nd.threshold = StringToDouble(parts[2]);
            nd.left      = (int)StringToInteger(parts[3]);
            nd.right     = (int)StringToInteger(parts[4]);
            nd.value     = StringToDouble(parts[5]);
            nd.gain      = 0.0;
            nd.n_samples = 0;
            tree[cur_read++] = nd;

            //--- al completar el bloque, volcarlo con indices absolutos
            if(cur_read == cur_expect)
              {
               int off = ArraySize(m_nodes);
               ArrayResize(m_nodes, off + cur_expect);
               for(int i = 0; i < cur_expect; i++)
                 {
                  SGBDTNode a = tree[i];
                  if(a.left  >= 0) { if(a.left  >= cur_expect) { ok = false; break; } a.left  += off; }
                  if(a.right >= 0) { if(a.right >= cur_expect) { ok = false; break; } a.right += off; }
                  m_nodes[off + i] = a;
                 }
               if(!ok) break;

               int t = ArraySize(m_tree_offset);
               ArrayResize(m_tree_offset, t + 1);
               ArrayResize(m_tree_count,  t + 1);
               m_tree_offset[t] = off;
               m_tree_count[t]  = cur_expect;
              }
            continue;
           }
        }

      FileClose(h);

      if(ok && ArraySize(tree) > 0 && cur_read != cur_expect) ok = false;

      int nt = ArraySize(m_tree_offset);
      if(ok && (nf <= 0 || nt <= 0)) ok = false;
      if(ok && declared_trees >= 0 && declared_trees != nt) ok = false;
      if(ok && (objective < 0 || objective > 2)) ok = false;

      if(!ok)
        {
         Clear();
         m_last_error = "LoadText: formato invalido o incompleto";
         return false;
        }

      m_objective     = (ENUM_GBDT_OBJECTIVE)objective;
      m_n_features    = nf;
      m_n_classes     = (objective == GBDT_MULTICLASS ? MathMax(1, K) : 1);
      m_n_trees       = nt;
      m_n_rounds      = (rounds > 0 ? rounds : (m_n_classes > 0 ? nt / m_n_classes : nt));
      if(m_n_rounds < 1) m_n_rounds = 1;
      m_base_score    = base;
      m_learning_rate = lr;
      m_max_depth     = MathMax(1, MathMin(depth, FGBDT_MAX_DEPTH_LIMIT));
      m_max_bins      = MathMax(2, MathMin(bins, FGBDT_MAX_BINS_LIMIT));

      ArrayResize(m_importance, nf);
      ArrayInitialize(m_importance, 0.0);
      m_importance_total = 0.0;

      //--- importancia reconstruida desde las ganancias guardadas en nodos
      for(int i = 0; i < ArraySize(m_nodes); i++)
        {
         int f = m_nodes[i].feature;
         if(f >= 0 && f < nf)
           {
            m_importance[f] += m_nodes[i].gain;
            m_importance_total += m_nodes[i].gain;
           }
        }

      m_trained = true;
      m_last_error = "";
      return true;
     }
  };

#endif // FORGEAI_GRADIENTBOOSTING_MQH
//+------------------------------------------------------------------+
