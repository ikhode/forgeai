//+------------------------------------------------------------------+
//|                                            FeatureEvolution.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
//  CFeatureEvolution: busqueda evolutiva de subconjuntos de features.
//
//  Idea: no se puede enumerar 2^49 combinaciones, pero si cultivar unas
//  pocas generaciones. El motor calcula UNA sola vez la matriz completa de
//  las 49 features y despues cada genoma solo selecciona columnas: el coste
//  dominante pasa a ser el entrenamiento, no el calculo de features.
//
//  Genoma  = mascara de 49 bits (que features entran)
//  Etiqueta = evento: |close[t+H] - close[t]| > k * ATR[t]
//             (clase 1 = sube, clase 0 = baja, ambiguas DESCARTADAS)
//             Con k<=0 se usa la direccion a horizonte H (modo clasico).
//  Fitness = accuracy BALANCEADA (TPR+TNR)/2 fuera de muestra, medida en
//            una validacion walk-forward PURGADA (ventanas OOS estrictamente
//            cronologicas, purge >= horizonte de etiqueta, embargo entre
//            ventanas).
//  Ciclo   = elite -> torneo -> cruce uniforme -> mutacion -> re-evaluacion
//
//  Por que accuracy balanceada: con etiquetas de evento la proporcion de
//  subidas se aleja de 0.5 y la accuracy bruta premia adivinar la clase
//  mayoritaria. (TPR+TNR)/2 tiene 0.5 como referencia neutral siempre.
//
//  Aviso: el fitness se usa para ORDENAR genomas. Elegir el maximo de N
//  candidatos sobreajusta el proceso de seleccion, no solo el modelo. Por
//  eso el umbral de promocion debe crecer con el numero de evaluaciones
//  (ver RecommendedMargin). No es una garantia de rentabilidad.
//+------------------------------------------------------------------+
#ifndef FORGEAI_FEATUREEVOLUTION_MQH
#define FORGEAI_FEATUREEVOLUTION_MQH

#include "../features/FeatureFactory.mqh"
#include "../models/Sequential.mqh"
#include "../layers/DenseLayer.mqh"
#include "../optimizers/Adam.mqh"
#include "../losses/BinaryCrossEntropy.mqh"
#include "../metrics/Accuracy.mqh"

#define FEVO_MAX_FEATURES 64
#define FEVO_ATR_PERIOD   14

//+------------------------------------------------------------------+
//| Genoma: subconjunto de features y su puntuacion                   |
//+------------------------------------------------------------------+
struct SFeatGenome
{
   ulong             mask;         // bit i = feature i habilitada
   int               nfeat;
   double            fitness;      // accuracy balanceada OOS media (-1 = no evaluado)
   double            accRaw;       // accuracy bruta OOS media (solo diagnostico)
   double            accMin;       // peor ventana OOS (balanceada)
   int               foldsBeat;    // ventanas que superan el azar
   int               foldsOk;
   bool              evaluated;
};

//+------------------------------------------------------------------+
//| Motor evolutivo                                                   |
//+------------------------------------------------------------------+
class CFeatureEvolution
{
private:
   CFeatureFactory   m_ff;
   MqlRates          m_rates[];
   matrix            m_full;        // filas utiles x N features, calculada una vez
   int               m_idx[];       // fila de m_full de cada muestra conservada
   vector            m_y;           // etiqueta por muestra conservada (1 = sube)
   double            m_atr[];       // ATR por vela (etiqueta de evento)
   int               m_rows;        // muestras conservadas (no ambiguas)
   int               m_fullRows;    // filas utiles de m_full
   int               m_firstBar;
   int               m_barsTotal;
   int               m_featTotal;
   bool              m_ready;

   //--- Configuracion de la etiqueta
   double            m_labelATR;    // k * ATR como umbral de evento (0 = direccion pura)
   int               m_labelHorizon;// velas hacia delante que define la etiqueta

   //--- Configuracion de la validacion
   int               m_folds;
   int               m_purge;
   int               m_embargo;
   int               m_epochs;
   int               m_minTrain;
   int               m_batch;
   int               m_units;

   //--- Configuracion de la evolucion
   int               m_popSize;
   int               m_minFeat;
   int               m_maxFeat;
   int               m_maxEvals;
   int               m_evals;
   uint              m_seedBase;

   ulong             m_rng;
   SFeatGenome       m_pop[];
   SFeatGenome       m_best;

   //--- Cache de evaluaciones (misma mascara no se reentrena)
   ulong             m_cacheMask[];
   double            m_cacheFit[];
   double            m_cacheAccRaw[];

   //+---------------------------------------------------------------+
   //| RNG xorshift64 propio: no altera ni depende de MathRand, que   |
   //| CSequential usa para barajar (asi el experimento es repetible).|
   //+---------------------------------------------------------------+
   ulong  Rnd64()
   {
      m_rng ^= (m_rng << 13);
      m_rng ^= (m_rng >> 7);
      m_rng ^= (m_rng << 17);
      return m_rng;
   }
   int    RndInt(const int n) { return (n <= 0) ? 0 : (int)(Rnd64() % (ulong)n); }
   double RndUnit()           { return (double)(Rnd64() >> 11) / 9007199254740992.0; }

   static int PopCount(ulong v)
   {
      int c = 0;
      while(v != 0) { v &= (v - 1); c++; }
      return c;
   }

   //--- Purga efectiva: la etiqueta mira H velas al futuro, asi que el
   //--- ultimo tramo de entrenamiento debe quedar a >= H del test.
   int PurgeEff() const { return MathMax(m_purge, m_labelHorizon); }

   //--- Deja la mascara dentro de [m_minFeat, m_maxFeat].
   ulong FixMask(ulong mask)
   {
      mask &= FullMask();
      int n = PopCount(mask);
      int guard = 0;
      while(n > m_maxFeat && guard++ < 4 * FEVO_MAX_FEATURES)
      {
         int target = RndInt(n);
         int seen = 0;
         for(int b = 0; b < m_featTotal; b++)
         {
            if((mask & ((ulong)1 << b)) == 0) continue;
            if(seen == target) { mask &= ~((ulong)1 << b); break; }
            seen++;
         }
         n = PopCount(mask);
      }
      guard = 0;
      while(n < m_minFeat && guard++ < 4 * FEVO_MAX_FEATURES)
      {
         int b = RndInt(m_featTotal);
         if((mask & ((ulong)1 << b)) != 0) continue;
         mask |= ((ulong)1 << b);
         n = PopCount(mask);
      }
      return mask;
   }

   ulong FullMask() const
   {
      ulong m = 0;
      for(int i = 0; i < m_featTotal; i++) m |= ((ulong)1 << i);
      return m;
   }

   ulong RandomMask()
   {
      ulong m = 0;
      int target = m_minFeat + RndInt(MathMax(1, m_maxFeat - m_minFeat + 1));
      int guard = 0;
      while(PopCount(m) < target && guard++ < 8 * FEVO_MAX_FEATURES)
         m |= ((ulong)1 << RndInt(m_featTotal));
      return FixMask(m);
   }

   //--- Modelo de evaluacion: MLP pequena. Se usa para ORDENAR genomas
   //--- (miles de evaluaciones); el ganador se re-valida despues con la
   //--- arquitectura de produccion antes de promocionar.
   CSequential *CreateEvalModel(const int inDim)
   {
      CSequential *m = new CSequential();
      if(m == NULL) return NULL;
      int h1 = (m_units > 0) ? m_units : 32;
      m.Add(new CDenseLayer(h1,     AF_RELU,    INIT_GLOROT_UNIFORM, "evo_h1"));
      m.Add(new CDenseLayer(h1 / 2, AF_RELU,    INIT_GLOROT_UNIFORM, "evo_h2"));
      m.Add(new CDenseLayer(1,      AF_SIGMOID, INIT_GLOROT_UNIFORM, "evo_out"));
      m.Compile(new CAdam(0.001), new CBinaryCrossEntropy(), new CAccuracy());
      m.Build(inDim);
      m.SetVerbose(false);
      m.SetTemporalSplit(true);
      return m;
   }

   //--- Etiqueta de la vela 'bar'. Devuelve 1 sube, 0 baja, -1 ambigua
   //--- o sin futuro suficiente.
   int LabelAt(const int bar) const
   {
      int fut = bar + m_labelHorizon;
      if(bar < 0 || fut >= m_barsTotal) return -1;

      double c0 = m_rates[bar].close;
      double c1 = m_rates[fut].close;
      if(!MathIsValidNumber(c0) || !MathIsValidNumber(c1)) return -1;

      if(m_labelATR <= 0.0)
         return (c1 > c0) ? 1 : 0;         // direccion pura a horizonte H

      double atr = m_atr[bar];
      if(!MathIsValidNumber(atr) || atr <= 0.0) return -1;

      double thr  = m_labelATR * atr;
      double diff = c1 - c0;
      if(diff >  thr) return 1;            // evento alcista
      if(diff < -thr) return 0;            // evento bajista
      return -1;                           // movimiento dentro del ruido
   }

   //--- Submatriz con las columnas de la mascara, en orden cronologico.
   bool BuildSubset(const ulong mask, matrix &X)
   {
      int k = PopCount(mask);
      if(k < 2 || m_rows < 100) return false;
      X.Init((ulong)m_rows, (ulong)k);
      int col = 0;
      for(int c = 0; c < m_featTotal; c++)
      {
         if((mask & ((ulong)1 << c)) == 0) continue;
         for(int r = 0; r < m_rows; r++) X[r][col] = m_full[m_idx[r]][c];
         col++;
      }
      return (col == k);
   }

   //--- Accuracy bruta y balanceada sobre un bloque OOS.
   bool ScoreBlock(CSequential *mdl, const matrix &Xte, const matrix &yte, const int n,
                   double &balAcc, double &rawAcc)
   {
      balAcc = -1.0;
      rawAcc = -1.0;
      if(mdl == NULL || n <= 0) return false;

      double tp = 0.0, tn = 0.0, fp = 0.0, fn = 0.0;
      for(int r = 0; r < n; r++)
      {
         double p = mdl.Predict(Xte.Row((ulong)r));
         if(!MathIsValidNumber(p)) return false;
         int yhat  = (p >= 0.5) ? 1 : 0;
         int ytrue = (yte[r][0] >= 0.5) ? 1 : 0;
         if(ytrue == 1) { if(yhat == 1) tp += 1.0; else fn += 1.0; }
         else           { if(yhat == 0) tn += 1.0; else fp += 1.0; }
      }

      double posN = tp + fn;
      double negN = tn + fp;
      if(posN <= 0.0 || negN <= 0.0) return false;   // una clase ausente: no comparable

      double tpr = tp / posN;
      double tnr = tn / negN;
      balAcc = 0.5 * (tpr + tnr);
      rawAcc = (tp + tn) / (posN + negN);
      return MathIsValidNumber(balAcc);
   }

   int FindCached(const ulong mask) const
   {
      for(int i = 0; i < ArraySize(m_cacheMask); i++)
         if(m_cacheMask[i] == mask) return i;
      return -1;
   }

   void StoreCached(const ulong mask, const double fit, const double raw)
   {
      int n = ArraySize(m_cacheMask);
      ArrayResize(m_cacheMask,   n + 1);
      ArrayResize(m_cacheFit,    n + 1);
      ArrayResize(m_cacheAccRaw, n + 1);
      m_cacheMask[n]   = mask;
      m_cacheFit[n]    = fit;
      m_cacheAccRaw[n] = raw;
   }

public:
                     CFeatureEvolution()
   {
      m_ready        = false;
      m_rows         = 0;
      m_fullRows     = 0;
      m_firstBar     = 0;
      m_barsTotal    = 0;
      m_featTotal    = 0;
      m_labelATR     = 0.5;
      m_labelHorizon = 3;
      m_folds        = 4;
      m_purge        = 3;
      m_embargo      = 5;
      m_epochs       = 12;
      m_minTrain     = 200;
      m_batch        = 32;
      m_units        = 32;
      m_popSize      = 12;
      m_minFeat      = 8;
      m_maxFeat      = 24;
      m_maxEvals     = 60;
      m_evals        = 0;
      m_seedBase     = 20261206;
      m_rng          = 88172645463325252;
      m_best.mask = 0; m_best.nfeat = 0; m_best.fitness = -1.0;
      m_best.accRaw = -1.0; m_best.accMin = 0.0;
      m_best.foldsBeat = 0; m_best.foldsOk = 0; m_best.evaluated = false;
   }
                    ~CFeatureEvolution() {}

   //--- Configuracion completa en una llamada (devuelve false si algo no cuadra)
   bool Configure(const int folds, const int purge, const int embargo,
                  const int epochs, const int minTrain, const int popSize,
                  const int minFeat, const int maxFeat, const int maxEvals,
                  const int units, const uint seed)
   {
      if(folds < 2 || folds > 20) return false;
      if(purge < 0 || embargo < 0) return false;
      if(epochs < 1) return false;
      if(minTrain < 50) return false;
      if(popSize < 4) return false;
      if(minFeat < 2 || maxFeat < minFeat) return false;
      if(maxEvals < popSize) return false;
      m_folds    = folds;
      m_purge    = purge;
      m_embargo  = embargo;
      m_epochs   = epochs;
      m_minTrain = minTrain;
      m_popSize  = popSize;
      m_minFeat  = minFeat;
      m_maxFeat  = maxFeat;
      m_maxEvals = maxEvals;
      m_units    = (units > 0) ? units : 32;
      m_seedBase = seed;
      m_rng      = 88172645463325252 ^ ((ulong)seed * 2654435761);
      if(m_rng == 0) m_rng = 88172645463325252;
      return true;
   }

   //--- Define la etiqueta. kATR <= 0 => direccion pura a horizonte
   //--- (close[t+H] > close[t]). kATR > 0 => solo cuentan los movimientos
   //--- mayores que kATR veces el ATR del momento; el resto se descarta.
   bool SetLabel(const double kATR, const int horizon)
   {
      if(horizon < 1 || horizon > 100) return false;
      if(kATR < 0.0 || kATR > 20.0) return false;
      m_labelATR     = kATR;
      m_labelHorizon = horizon;
      if(kATR <= 0.0 && m_purge < 1) m_purge = 1;
      return true;
   }

   double LabelATR()     const { return m_labelATR; }
   int    LabelHorizon() const { return m_labelHorizon; }
   int    PurgeUsed()    const { return PurgeEff(); }
   string LabelDescription() const
   {
      if(m_labelATR <= 0.0)
         return StringFormat("direccion a %d velas (sin filtro de ruido)", m_labelHorizon);
      return StringFormat("evento |dP| > %.2f*ATR(%d) a %d velas",
                          m_labelATR, FEVO_ATR_PERIOD, m_labelHorizon);
   }

   //--- Calcula la matriz completa de features y las etiquetas.
   //--- rates debe venir en orden NO serie (0 = vela mas antigua).
   bool Prepare(const MqlRates &rates[], const int total)
   {
      m_ready    = false;
      m_rows     = 0;
      m_fullRows = 0;
      if(total < 400) return false;

      ArrayResize(m_rates, total);
      ArrayCopy(m_rates, rates);
      m_barsTotal = total;
      m_firstBar  = 0;

      //--- ATR (media simple de True Range) para la etiqueta de evento.
      double tr[];
      ArrayResize(tr, total);
      tr[0] = m_rates[0].high - m_rates[0].low;
      for(int i = 1; i < total; i++)
      {
         double hl = m_rates[i].high - m_rates[i].low;
         double hc = MathAbs(m_rates[i].high - m_rates[i - 1].close);
         double lc = MathAbs(m_rates[i].low  - m_rates[i - 1].close);
         tr[i] = MathMax(hl, MathMax(hc, lc));
      }
      ArrayResize(m_atr, total);
      double acc = 0.0;
      for(int i = 0; i < total; i++)
      {
         acc += tr[i];
         if(i >= FEVO_ATR_PERIOD) acc -= tr[i - FEVO_ATR_PERIOD];
         m_atr[i] = (i >= FEVO_ATR_PERIOD - 1) ? acc / (double)FEVO_ATR_PERIOD : 0.0;
      }

      //--- Features sobre todas las velas cerradas.
      m_ff.SetPointSize(SymbolInfoDouble(_Symbol, SYMBOL_POINT));
      if(!m_ff.Configure("all")) return false;
      m_featTotal = m_ff.Count();
      if(m_featTotal < 2 || m_featTotal > FEVO_MAX_FEATURES) return false;

      matrix X;
      int firstBar = 0;
      if(!m_ff.BuildMatrix(m_rates, X, firstBar)) return false;
      m_firstBar = firstBar;

      int built = (int)X.Rows();
      if(built < 200) return false;

      //--- Solo filas con futuro suficiente para evaluar la etiqueta.
      int usable = built - MathMax(1, m_labelHorizon);
      if(usable < 200) return false;

      m_full.Init((ulong)usable, (ulong)m_featTotal);
      for(int r = 0; r < usable; r++)
         for(int c = 0; c < m_featTotal; c++)
            m_full[r][c] = X[r][c];
      m_fullRows = usable;

      //--- Etiquetas sobre las filas no ambiguas.
      int keep[];
      ArrayResize(keep, usable);
      int nk = 0;
      for(int r = 0; r < usable; r++)
      {
         int lab = LabelAt(firstBar + r);
         if(lab < 0) continue;         // ambigua o sin datos: fuera del experimento
         keep[nk] = r;
         nk++;
      }
      if(nk < 200) return false;

      ArrayResize(m_idx, nk);
      m_y.Init((ulong)nk);
      for(int k = 0; k < nk; k++)
      {
         m_idx[k] = keep[k];
         m_y[k]   = (double)LabelAt(firstBar + keep[k]);
      }

      m_rows  = nk;
      m_ready = true;
      return true;
   }

   bool              IsReady()       const { return m_ready; }
   int               Rows()          const { return m_rows; }
   int               Bars()          const { return m_barsTotal; }
   int               FirstBar()      const { return m_firstBar; }
   int               FeatureTotal()  const { return m_featTotal; }
   int               Evaluations()   const { return m_evals; }
   string            Recipe()        const { return m_ff.Recipe(); }
   SFeatGenome       Best()          const { return m_best; }
   void              ResetBudget()         { m_evals = 0; }

   //--- Proporcion de subidas en las muestras conservadas. Con etiqueta de
   //--- evento suele quedar cerca de 0.5; si no, la accuracy bruta enganya.
   double            UpRate() const
   {
      if(m_rows <= 0) return 0.0;
      double s = 0.0;
      for(int r = 0; r < m_rows; r++) s += m_y[r];
      return s / (double)m_rows;
   }

   //--- Cuanto del historico sobrevive al filtro de ambiguedad.
   double KeptRate() const
   {
      if(m_fullRows <= 0) return 0.0;
      return (double)m_rows / (double)m_fullRows;
   }

   //--- Mascara con las features cuyo nombre coincide (separadas por coma).
   ulong MaskFromNames(const string csv)
   {
      ulong m = 0;
      string parts[];
      string work = csv;
      StringReplace(work, " ", ",");
      StringReplace(work, ";", ",");
      StringReplace(work, "|", ",");
      int np = StringSplit(work, ',', parts);
      for(int p = 0; p < np; p++)
      {
         string tok = parts[p];
         StringTrimLeft(tok);
         StringTrimRight(tok);
         if(StringLen(tok) == 0) continue;
         for(int i = 0; i < m_featTotal; i++)
            { string nm = m_ff.Name(i); StringToLower(nm); string tk = tok; StringToLower(tk); if(nm == tk) { m |= ((ulong)1 << i); break; } }
      }
      return m;
   }

   //--- Referencia: las 10 features del EA actual, aproximadas por las mas
   //--- parecidas de la fabrica (no son identicas: sirve de vara de medir).
   ulong LegacyLikeMask()
   {
      return MaskFromNames("ret1,rsi14,emaDist,emaSlope,atrPct,rangeAtr,bodyRatio,spreadAtr,hourSin,hourCos");
   }

   ulong FullFeatureMask() { return FullMask(); }

   //--- Nombres de las features activas en una mascara.
   string RecipeFromMask(const ulong mask)
   {
      string s = "";
      for(int i = 0; i < m_featTotal; i++)
      {
         if((mask & ((ulong)1 << i)) == 0) continue;
         if(StringLen(s) > 0) s += ",";
         s += m_ff.Name(i);
      }
      return s;
   }

   //--- Hash FNV-1a de la mascara: identifica el artefacto de forma estable.
   string SchemaHashFromMask(const ulong mask)
   {
      uint h = 2166136261;
      for(int i = 0; i < m_featTotal; i++)
      {
         if((mask & ((ulong)1 << i)) == 0) continue;
         string nm = m_ff.Name(i);
         for(int k = 0; k < StringLen(nm); k++)
         {
            h ^= (uint)StringGetCharacter(nm, k);
            h *= 16777619;
         }
         h ^= 44;              // separador ','
         h *= 16777619;
      }
      return StringFormat("%08X", h);
   }

   //--- Margen de mejora recomendado dado el numero de genomas evaluados.
   //--- Crece con log(N): con muchas pruebas, ganar por azar es barato.
   double RecommendedMargin(const int trials) const
   {
      double n = (double)MathMax(1, trials);
      double sigma = 0.5 / MathSqrt((double)MathMax(50, m_rows / MathMax(1, m_folds)));
      return 1.5 * sigma * MathSqrt(2.0 * MathLog(n));
   }

   //+---------------------------------------------------------------+
   //| Evalua una mascara: accuracy balanceada OOS en walk-forward     |
   //| purgado. El orden cronologico se respeta en todo momento.       |
   //+---------------------------------------------------------------+
   double EvaluateMask(const ulong mask, double &accMinOut, int &foldsBeatOut, int &foldsOkOut)
   {
      double rawOut = -1.0;
      return EvaluateMaskRaw(mask, accMinOut, foldsBeatOut, foldsOkOut, rawOut);
   }

   double EvaluateMaskRaw(const ulong mask, double &accMinOut, int &foldsBeatOut,
                          int &foldsOkOut, double &accRawOut)
   {
      accMinOut    = 0.0;
      foldsBeatOut = 0;
      foldsOkOut   = 0;
      accRawOut    = -1.0;

      int k = PopCount(mask);
      if(k < 2 || !m_ready) return -1.0;

      int cached = FindCached(mask);
      if(cached >= 0) { accRawOut = m_cacheAccRaw[cached]; return m_cacheFit[cached]; }

      if(m_evals >= m_maxEvals) return -1.0;

      matrix X;
      if(!BuildSubset(mask, X)) return -1.0;

      int purgeEff = PurgeEff();
      // Reserva inicial de entrenamiento: sin ella la primera ventana OOS
      // empezaria en la fila 0 y no tendria pasado con el que aprender.
      int reserve = m_minTrain + purgeEff;
      if(m_rows <= reserve + 100) return -1.0;
      int avail    = m_rows - reserve;
      int testSize = (avail - (m_folds - 1) * m_embargo) / m_folds;
      if(testSize < 10) return -1.0;
      int firstTest = m_rows - (m_folds * testSize + (m_folds - 1) * m_embargo);
      if(firstTest < reserve) return -1.0;

      double sumBal = 0.0;
      double sumRaw = 0.0;
      int    cnt    = 0;
      double worst  = 1.0;
      int    beat   = 0;

      for(int f = 0; f < m_folds; f++)
      {
         int testStart = firstTest + f * (testSize + m_embargo);
         int testEnd   = testStart + testSize - 1;
         if(testEnd >= m_rows) break;

         int trainEnd = testStart - 1 - purgeEff;
         if(trainEnd < m_minTrain) continue;

         int trN = trainEnd + 1;
         int teN = testSize;

         matrix Xtr, ytr, Xte, yte;
         Xtr.Init((ulong)trN, (ulong)k);
         ytr.Init((ulong)trN, 1);
         Xte.Init((ulong)teN, (ulong)k);
         yte.Init((ulong)teN, 1);

         for(int r = 0; r < trN; r++)
         {
            for(int c = 0; c < k; c++) Xtr[r][c] = X[r][c];
            ytr[r][0] = m_y[r];
         }
         for(int r = 0; r < teN; r++)
         {
            int src = testStart + r;
            for(int c = 0; c < k; c++) Xte[r][c] = X[src][c];
            yte[r][0] = m_y[src];
         }

         CSequential *mdl = CreateEvalModel(k);
         if(mdl == NULL) continue;

         // Semilla por pliegue y mascara: mismo genoma -> misma cifra.
         MathSrand((uint)(m_seedBase + 7919 * f + (uint)(mask & 0xFFFFFF)));
         mdl.Fit(Xtr, ytr, m_batch, m_epochs, 0.0);

         double bal = -1.0, raw = -1.0;
         bool scored = ScoreBlock(mdl, Xte, yte, teN, bal, raw);
         delete mdl;

         if(!scored) continue;
         sumBal += bal;
         sumRaw += raw;
         if(bal < worst) worst = bal;
         if(bal > 0.5) beat++;
         cnt++;
      }

      m_evals++;
      if(cnt <= 0) { StoreCached(mask, -1.0, -1.0); return -1.0; }

      double meanBal = sumBal / (double)cnt;
      double meanRaw = sumRaw / (double)cnt;
      accMinOut    = worst;
      foldsBeatOut = beat;
      foldsOkOut   = cnt;
      accRawOut    = meanRaw;
      StoreCached(mask, meanBal, meanRaw);
      return meanBal;
   }

   //--- Evalua una receta textual ("ret1,rsi14,..."): comodo para el EA.
   double ScoreRecipe(const string recipe, double &accMinOut, int &beatOut, int &okOut)
   {
      ulong m = MaskFromNames(recipe);
      if(m == 0) { accMinOut = 0.0; beatOut = 0; okOut = 0; return -1.0; }
      return EvaluateMask(m, accMinOut, beatOut, okOut);
   }

   //+---------------------------------------------------------------+
   //| Evalua (si hace falta) y guarda el resultado en el genoma       |
   //+---------------------------------------------------------------+
   void EvaluateGenome(SFeatGenome &g)
   {
      if(g.evaluated) return;
      double accMin = 0.0, accRaw = -1.0;
      int beat = 0, ok = 0;
      double fit = EvaluateMaskRaw(g.mask, accMin, beat, ok, accRaw);
      g.fitness   = fit;
      g.accRaw    = accRaw;
      g.accMin    = accMin;
      g.foldsBeat = beat;
      g.foldsOk   = ok;
      g.evaluated = true;
   }

   void SortPopulation()
   {
      int n = ArraySize(m_pop);
      for(int i = 1; i < n; i++)
      {
         SFeatGenome key = m_pop[i];
         int j = i - 1;
         while(j >= 0 && m_pop[j].fitness < key.fitness)
         {
            m_pop[j + 1] = m_pop[j];
            j--;
         }
         m_pop[j + 1] = key;
      }
   }

   ulong TournamentMask()
   {
      int n = ArraySize(m_pop);
      if(n <= 0) return RandomMask();
      ulong best = 0;
      double bestFit = -2.0;
      for(int t = 0; t < 3; t++)
      {
         int i = RndInt(n);
         if(m_pop[i].fitness > bestFit) { bestFit = m_pop[i].fitness; best = m_pop[i].mask; }
      }
      return (best != 0) ? best : RandomMask();
   }

   ulong Crossover(const ulong a, const ulong b)
   {
      ulong child = 0;
      for(int i = 0; i < m_featTotal; i++)
      {
         bool bit = ((Rnd64() & 1) != 0) ? (((a >> i) & 1) != 0) : (((b >> i) & 1) != 0);
         if(bit) child |= ((ulong)1 << i);
      }
      return child;
   }

   ulong Mutate(const ulong mask)
   {
      ulong m = mask;
      double p = 2.0 / (double)MathMax(2, m_featTotal);
      for(int i = 0; i < m_featTotal; i++)
         if(RndUnit() < p) m ^= ((ulong)1 << i);
      return m;
   }

   //+---------------------------------------------------------------+
   //| Ciclo evolutivo. Devuelve false solo si no hay datos utiles.    |
   //+---------------------------------------------------------------+
   bool Run(const int generations, const bool verbose = true)
   {
      if(!m_ready) return false;
      m_evals = 0;

      ArrayResize(m_pop, m_popSize);
      for(int i = 0; i < m_popSize; i++)
      {
         m_pop[i].mask      = RandomMask();
         m_pop[i].nfeat     = PopCount(m_pop[i].mask);
         m_pop[i].fitness   = -1.0;
         m_pop[i].accRaw    = -1.0;
         m_pop[i].accMin    = 0.0;
         m_pop[i].foldsBeat = 0;
         m_pop[i].foldsOk   = 0;
         m_pop[i].evaluated = false;
      }

      //--- Referencias fijas: todas las features y el proxy del EA actual.
      ulong fullMask = FullMask();
      ulong legacy   = LegacyLikeMask();
      double amin = 0.0, araw = -1.0; int beat = 0, ok = 0;
      double fitFull = EvaluateMaskRaw(fullMask, amin, beat, ok, araw);
      if(verbose)
         PrintFormat("[FeatureEvo] Ref TODAS (%d feats): bal=%.4f raw=%.4f min=%.4f beat=%d/%d",
                     PopCount(fullMask), fitFull, araw, amin, beat, ok);
      double fitLegacy = -1.0;
      double aminL = 0.0, arawL = -1.0; int beatL = 0, okL = 0;
      if(legacy != 0 && legacy != fullMask)
         fitLegacy = EvaluateMaskRaw(legacy, aminL, beatL, okL, arawL);
      if(verbose && legacy != 0)
         PrintFormat("[FeatureEvo] Ref estilo-EA (%d feats): bal=%.4f raw=%.4f min=%.4f beat=%d/%d",
                     PopCount(legacy), fitLegacy, arawL, aminL, beatL, okL);

      for(int g = 0; g < generations; g++)
      {
         for(int i = 0; i < m_popSize; i++) EvaluateGenome(m_pop[i]);
         SortPopulation();

         if(m_pop[0].fitness > m_best.fitness) m_best = m_pop[0];
         if(verbose)
            PrintFormat("[FeatureEvo] Gen %d/%d | mejor bal=%.4f (%d feats) | evals=%d",
                        g + 1, generations, m_pop[0].fitness, m_pop[0].nfeat, m_evals);

         if(m_evals >= m_maxEvals) break;
         if(g + 1 >= generations) break;

         int elite = MathMax(1, m_popSize / 4);
         SFeatGenome next[];
         ArrayResize(next, m_popSize);
         for(int i = 0; i < elite; i++) next[i] = m_pop[i];
         for(int i = elite; i < m_popSize; i++)
         {
            ulong child = FixMask(Mutate(Crossover(TournamentMask(), TournamentMask())));
            next[i].mask      = child;
            next[i].nfeat     = PopCount(child);
            next[i].fitness   = -1.0;
            next[i].accRaw    = -1.0;
            next[i].accMin    = 0.0;
            next[i].foldsBeat = 0;
            next[i].foldsOk   = 0;
            next[i].evaluated = false;
         }
         ArrayCopy(m_pop, next);
      }

      for(int i = 0; i < m_popSize; i++) EvaluateGenome(m_pop[i]);
      SortPopulation();
      if(m_pop[0].fitness > m_best.fitness) m_best = m_pop[0];
      return true;
   }

   //--- Informe de la poblacion final ordenada (para HUD / log).
   string Report(const int topN)
   {
      SortPopulation();
      string s = "";
      int n = MathMin(topN, ArraySize(m_pop));
      for(int i = 0; i < n; i++)
      {
         s += StringFormat("\n  #%d bal=%.4f raw=%.4f min=%.4f beat=%d/%d feats=%d [%s]",
                           i + 1, m_pop[i].fitness, m_pop[i].accRaw, m_pop[i].accMin,
                           m_pop[i].foldsBeat, m_pop[i].foldsOk, m_pop[i].nfeat,
                           RecipeFromMask(m_pop[i].mask));
      }
      return s;
   }
};

#endif // FORGEAI_FEATUREEVOLUTION_MQH
//+------------------------------------------------------------------+
