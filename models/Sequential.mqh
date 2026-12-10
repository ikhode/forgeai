//+------------------------------------------------------------------+
//|  Sequential.mqh — linear stack of layers (Keras Sequential-like) |
//|  v0.2: ver CHANGELOG al final del archivo.                       |
//+------------------------------------------------------------------+
#ifndef FORGEAI_SEQUENTIAL_MQH
#define FORGEAI_SEQUENTIAL_MQH
#include "../layers/BaseLayer.mqh"
#include "../optimizers/BaseOptimizer.mqh"
#include "../losses/BaseLoss.mqh"
#include "../metrics/BaseMetric.mqh"
#include "../callbacks/BaseCallback.mqh"
#include "../core/Serialization.mqh"

#define FORGEAI_MAX_LAYERS    64
#define FORGEAI_FILE_MAGIC    0x46414932   // "FAI2"
#define FORGEAI_FILE_VERSION  2
#define FORGEAI_FILE_MAGIC3   0x46414933
#define FORGEAI_FILE_VERSION3 3

class CSequential {
private:
   CBaseLayer    *m_layers[FORGEAI_MAX_LAYERS];
   int            m_numLayers;
   int            m_inputSize;
   bool           m_built;
   CBaseOptimizer *m_optimizer;
   CBaseLoss      *m_loss;
   CBaseMetric    *m_metric;
   CBaseCallback  *m_callbacks[16];
   int             m_numCallbacks;
   bool            m_stopTraining;
   bool            m_verbose;
   bool            m_warnedInput;
   bool            m_common;        // true = carpeta comun de terminales (FILE_COMMON)
   bool            m_temporalSplit; // true = particion train/val cronologica (series temporales)
   ENUM_CLIP_MODE  m_clipMode;      // v0.6.0 gradient clipping mode
   double          m_clipVal;       // max norm or max value bound

   string Signature() const {
      string s = IntegerToString(m_inputSize);
      for(int i = 0; i < m_numLayers; i++) s += "|" + m_layers[i].Signature();
      return s;
   }

public:
   CSequential() : m_numLayers(0), m_inputSize(0), m_built(false),
                   m_optimizer(NULL), m_loss(NULL), m_metric(NULL),
                   m_numCallbacks(0), m_stopTraining(false),
                   m_verbose(true), m_warnedInput(false), m_common(false), m_temporalSplit(false),
                   m_clipMode(CLIP_NONE), m_clipVal(0.0) {}

   void Clear() {
      for(int i=0; i<m_numLayers; i++) {
         if(CheckPointer(m_layers[i]) == POINTER_DYNAMIC) {
            delete m_layers[i];
            m_layers[i] = NULL;
         }
      }
      m_numLayers = 0;
      m_built = false;
   }

   ~CSequential() {
      Clear();
      if(CheckPointer(m_optimizer) == POINTER_DYNAMIC) { delete m_optimizer; m_optimizer = NULL; }
      if(CheckPointer(m_loss) == POINTER_DYNAMIC) { delete m_loss; m_loss = NULL; }
      if(CheckPointer(m_metric) == POINTER_DYNAMIC) { delete m_metric; m_metric = NULL; }
      for(int i=0; i<m_numCallbacks; i++) {
         if(CheckPointer(m_callbacks[i]) == POINTER_DYNAMIC) { delete m_callbacks[i]; m_callbacks[i] = NULL; }
      }
      m_numCallbacks = 0;
   }

   void Add(CBaseLayer *layer) {
      if(layer == NULL) return;
      if(m_numLayers >= FORGEAI_MAX_LAYERS) {
         if(m_verbose) Print("[ForgeAI] Max layers reached.");
         if(CheckPointer(layer) == POINTER_DYNAMIC) delete layer;
         return;
      }
      m_layers[m_numLayers++] = layer;
   }

   void Compile(CBaseOptimizer *opt, CBaseLoss *loss, CBaseMetric *metric=NULL) {
      m_optimizer = opt; m_loss = loss; m_metric = metric;
   }

   void AddCallback(CBaseCallback *cb) {
      if(m_numCallbacks < 16) m_callbacks[m_numCallbacks++] = cb;
   }

   // Silencia las lineas "Epoch n/N" (util en aprendizaje online)
   void SetVerbose(bool v) { m_verbose = v; }
   bool Verbose() const    { return m_verbose; }

   // Guardar/cargar en la carpeta comun (sobrevive a reinstalar un terminal y se comparte entre terminales)
   void SetCommonFolder(bool c) { m_common = c; }
   int  Flags() const { return m_common ? FILE_COMMON : 0; }
   // Particion train/validacion. false (por defecto) = aleatoria;
   // true = cronologica (las ultimas muestras son validacion), obligatorio
   // en series temporales para no filtrar el futuro al entrenamiento.
   void SetTemporalSplit(bool t) { m_temporalSplit = t; }
   bool TemporalSplit() const { return m_temporalSplit; }

   // Cambia la tasa de aprendizaje sin reconstruir ni perder pesos/estado
   void   SetLearningRate(double lr) { if(m_optimizer != NULL) m_optimizer.SetLR(lr); }
   double LearningRate() const       { return (m_optimizer != NULL) ? m_optimizer.GetLR() : 0.0; }

   void Build(int inputSize) {
      if(inputSize < 1) { if(m_verbose) Print("[ForgeAI] Build: inputSize invalido."); return; }
      m_inputSize = inputSize;
      int prev = inputSize;
      for(int i=0; i<m_numLayers; i++) {
         m_layers[i].Build(prev);
         prev = m_layers[i].OutputSize();
      }
      if(m_optimizer != NULL) m_optimizer.ResetState();
      m_built = true;
      if(m_verbose) Print("[ForgeAI] Model built — input=", inputSize, " output=", prev);
   }

   //---------------------------------------------------------------
   // Inferencia (siempre training=false: dropout desactivado)
   //---------------------------------------------------------------
   void Predict(const vector &x, vector &out) {
      if(!m_built || (int)x.Size() != m_inputSize) {
         if(!m_warnedInput) {
            if(m_verbose) PrintFormat("[ForgeAI] Predict: tamano de entrada invalido (%d, esperado %d).", (int)x.Size(), m_inputSize);
            m_warnedInput = true;
         }
         out.Resize(0);
         return;
      }
      vector cur = x;
      for(int i=0; i<m_numLayers; i++) {
         vector next;
         m_layers[i].Forward(cur, next, false);
         cur = next;
      }
      out = cur;
      m_warnedInput = false;
   }

   double Predict(const vector &x) {
      vector out;
      Predict(x, out);
      return (out.Size() > 0) ? out[0] : 0.0;
   }

   void PredictVector(const vector &x, vector &out) {
      Predict(x, out);
   }

   vector PredictVector(const vector &x) {
      vector out;
      Predict(x, out);
      return out;
   }

   //---------------------------------------------------------------
   // Entrenamiento
   //---------------------------------------------------------------
   void Fit(const matrix &X, const matrix &y,
            int batchSize=32, int epochs=100, double valFraction=0.2) {
      if(!m_built) { if(m_verbose) Print("[ForgeAI] Call Build() before Fit()."); return; }
      if(m_optimizer == NULL || m_loss == NULL) { if(m_verbose) Print("[ForgeAI] Call Compile() first."); return; }
      if(X.Rows() != y.Rows() || X.Cols() != (ulong)m_inputSize) {
         if(m_verbose) PrintFormat("[ForgeAI] Fit: dimensiones invalidas X[%d x %d], y[%d x %d], input esperado %d.",
                     (int)X.Rows(), (int)X.Cols(), (int)y.Rows(), (int)y.Cols(), m_inputSize);
         return;
      }
      int nSamples = (int)X.Rows();
      if(nSamples < 1) return;
      if(epochs < 1) { if(m_verbose) Print("[ForgeAI] Fit: epochs invalido, se usa 1."); epochs = 1; }
      if(batchSize < 1) batchSize = 1;
      valFraction = MathMax(0.0, MathMin(0.9, valFraction));

      int trainN = (int)MathRound(nSamples * (1.0 - valFraction));
      trainN = MathMax(1, MathMin(nSamples, trainN));
      int valN = nSamples - trainN;

      // Fix: el flag de parada y los callbacks se reinician en cada Fit
      m_stopTraining = false;
      for(int c=0; c<m_numCallbacks; c++) m_callbacks[c].OnTrainBegin();

      // Particion train/val: se baraja una vez; solo la parte de train se rebaraja cada epoca
      int idx[];
      ArrayResize(idx, nSamples);
      for(int i=0; i<nSamples; i++) idx[i] = i;
      // Particion cronologica: idx queda en el orden original y la validacion
      // toma siempre las ultimas muestras (sin fuga del futuro). Con particion
      // aleatoria se baraja una vez y solo la parte de train se rebaraja.
      if(!m_temporalSplit)
         for(int i=nSamples-1; i>0; i--) { int j = MathRand() % (i+1); int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }

      vector layerIn[];
      ArrayResize(layerIn, m_numLayers);

      for(int ep=1; ep<=epochs && !m_stopTraining; ep++) {
         // Fix: nuevo orden de muestras en cada epoca
         for(int i=trainN-1; i>0; i--) { int j = MathRand() % (i+1); int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }

         double epochLoss = 0;
         int batches = 0;
         bool diverged = false;

         for(int b=0; b<trainN; b+=batchSize) {
            int bEnd = MathMin(b+batchSize, trainN);
            int bn = bEnd - b;
            double batchLoss = 0;

            for(int l=0; l<m_numLayers; l++) m_layers[l].ZeroGrad();

            for(int s=b; s<bEnd; s++) {
               vector cur = X.Row((ulong)idx[s]);
               vector yi  = y.Row((ulong)idx[s]);

               for(int l=0; l<m_numLayers; l++) {
                  layerIn[l] = cur;
                  vector next;
                  m_layers[l].Forward(cur, next, true);
                  cur = next;
               }
               batchLoss += m_loss.Compute(cur, yi);

               vector gLoss;
               m_loss.Gradient(cur, yi, gLoss);
               gLoss = gLoss / (double)bn;     // Fix: gradiente = MEDIA del lote (antes era la suma)

               vector gIn = gLoss;
               for(int l=m_numLayers-1; l>=0; l--) {
                  vector gOut;
                  m_layers[l].Backward(layerIn[l], gIn, gOut);
                  gIn = gOut;
               }
            }
            batchLoss /= (double)bn;

            // Proteccion: no aplicar el paso si la perdida es NaN/Inf
            if(!MathIsValidNumber(batchLoss)) {
               if(m_verbose) Print("[ForgeAI] Perdida no finita: entrenamiento abortado (pesos sin modificar en este lote).");
               diverged = true;
               break;
            }

            m_optimizer.StepStart();            // Fix: un paso de optimizador por LOTE
            for(int l=0; l<m_numLayers; l++) m_layers[l].UpdateWeights(m_optimizer);

            epochLoss += batchLoss;
            batches++;
         }
         if(diverged) { m_stopTraining = true; break; }
         epochLoss /= (double)(batches > 0 ? batches : 1);

         // Validacion; sin conjunto de validacion se usa la perdida de train
         double valLoss = epochLoss;
         double valMetric = 0.0;
         if(valN > 0) {
            valLoss = 0;
            for(int s=trainN; s<nSamples; s++) {
               vector pred;
               Predict(X.Row((ulong)idx[s]), pred);
               valLoss += m_loss.Compute(pred, y.Row((ulong)idx[s]));
               if(m_metric != NULL) valMetric += m_metric.Compute(pred, y.Row((ulong)idx[s]));
            }
            valLoss /= (double)valN;
            valMetric /= (double)valN;
         }

         if(m_verbose)
            PrintFormat("[ForgeAI] Epoch %d/%d — loss: %.6f — val_loss: %.6f%s", ep, epochs, epochLoss, valLoss,
                        (m_metric != NULL && valN > 0) ? StringFormat(" — %s: %.4f", m_metric.Name(), valMetric) : "");

         for(int c=0; c<m_numCallbacks; c++) {
            m_callbacks[c].OnEpochEnd(ep, epochLoss, valLoss);
            if(m_callbacks[c].ShouldCheckpoint()) SaveWeights(m_callbacks[c].CheckpointPath());
            if(m_callbacks[c].ShouldStop()) m_stopTraining = true;
         }
      }
   }

   //---------------------------------------------------------------
   // Evaluacion de Perdida sobre un dataset de matrices
   //---------------------------------------------------------------
   double EvaluateLoss(const matrix &X, const matrix &y) {
      if(!m_built || m_loss == NULL || X.Rows() == 0 || X.Rows() != y.Rows()) return 0.0;
      double totalLoss = 0.0;
      for(ulong i = 0; i < X.Rows(); i++) {
         vector pred;
         Predict(X.Row(i), pred);
         totalLoss += m_loss.Compute(pred, y.Row(i));
      }
      return totalLoss / (double)X.Rows();
   }

   //---------------------------------------------------------------
   // Metrica compilada (Accuracy, R2, ...) sobre un dataset
   //---------------------------------------------------------------
   double EvaluateMetric(const matrix &X, const matrix &y) {
      if(!m_built || m_metric == NULL || X.Rows() == 0 || X.Rows() != y.Rows()) return 0.0;
      double total = 0.0;
      for(ulong i = 0; i < X.Rows(); i++) {
         vector pred;
         Predict(X.Row(i), pred);
         total += m_metric.Compute(pred, y.Row(i));
      }
      return total / (double)X.Rows();
   }

   string MetricName() const { return (m_metric != NULL) ? m_metric.Name() : ""; }

   //---------------------------------------------------------------
   // Importancia de Caracteristicas por Permutacion (Permutation Feature Importance)
   // Retorna en importanceScores la degradacion de Loss por permutar la entrada i.
   // Permutaciones por columna: nRepeats (por defecto 3 para estanqueidad estadistica).
   //---------------------------------------------------------------
   bool ComputeFeatureImportance(const matrix &X, const matrix &y, vector &importanceScores, int nRepeats = 3) {
      if(!m_built || m_loss == NULL || X.Rows() == 0 || X.Rows() != y.Rows() || X.Cols() != (ulong)m_inputSize) {
         if(m_verbose) Print("[ForgeAI] ComputeFeatureImportance: Modelo no construido o matrices invalidas.");
         return false;
      }
      if(nRepeats < 1) nRepeats = 1;

      ulong nSamples  = X.Rows();
      ulong nFeatures = X.Cols();
      importanceScores.Init(nFeatures);
      importanceScores.Fill(0.0);

      double baselineLoss = EvaluateLoss(X, y);

      matrix Xperm = X;

      for(ulong j = 0; j < nFeatures; j++) {
         double totalPermLoss = 0.0;

         for(int rep = 0; rep < nRepeats; rep++) {
            // Permutacion de la columna j (Fisher-Yates)
            for(ulong i = nSamples - 1; i > 0; i--) {
               ulong r = (ulong)(MathRand() % (int)(i + 1));
               double temp = Xperm[i][j];
               Xperm[i][j] = Xperm[r][j];
               Xperm[r][j] = temp;
            }

            totalPermLoss += EvaluateLoss(Xperm, y);

            // Restaurar columna j original
            for(ulong i = 0; i < nSamples; i++) Xperm[i][j] = X[i][j];
         }

         double avgPermLoss = totalPermLoss / (double)nRepeats;
         double diff = avgPermLoss - baselineLoss;
         importanceScores[j] = MathMax(0.0, diff);
      }
      return true;
   }
   // (fin del bloque de metricas)

   //---------------------------------------------------------------
   // Paso de entrenamiento para un unico par (vector x, vector y)
   //---------------------------------------------------------------
   bool TrainStep(const vector &x, const vector &y, double lr = -1.0) {
      if(!m_built || m_optimizer == NULL || m_loss == NULL) return false;
      if((int)x.Size() != m_inputSize) return false;
      double origLR = LearningRate();
      if(lr > 0.0) SetLearningRate(lr);

      for(int l = 0; l < m_numLayers; l++) m_layers[l].ZeroGrad();

      vector layerIn[];
      ArrayResize(layerIn, m_numLayers);
      vector cur = x;

      for(int l = 0; l < m_numLayers; l++) {
         layerIn[l] = cur;
         vector next;
         m_layers[l].Forward(cur, next, true);
         cur = next;
      }

      double sampleLoss = m_loss.Compute(cur, y);
      if(!MathIsValidNumber(sampleLoss)) {
         if(lr > 0.0) SetLearningRate(origLR);
         return false;
      }

      vector gLoss;
      m_loss.Gradient(cur, y, gLoss);

      vector gIn = gLoss;
      for(int l = m_numLayers - 1; l >= 0; l--) {
         vector gOut;
         m_layers[l].Backward(layerIn[l], gIn, gOut);
         gIn = gOut;
      }

      m_optimizer.StepStart();
      for(int l = 0; l < m_numLayers; l++) m_layers[l].UpdateWeights(m_optimizer);

      if(lr > 0.0) SetLearningRate(origLR);
      return true;
   }

   //---------------------------------------------------------------
   // Sobrecargas con arrays planos
   //---------------------------------------------------------------
   void Predict(const double &x[], double &out[]) {
      if(ArraySize(x) < m_inputSize) { ArrayResize(out, 0); return; }
      vector vecX; vecX.Init((ulong)m_inputSize);
      for(ulong i=0; i<(ulong)m_inputSize; i++) vecX[i] = x[i];
      vector vecOut;
      Predict(vecX, vecOut);
      int outSize = (int)vecOut.Size();
      ArrayResize(out, outSize);
      for(int i=0; i<outSize; i++) out[i] = vecOut[i];
   }

   double Predict(const double &x[]) {
      if(ArraySize(x) < m_inputSize) return 0.0;
      vector vecX; vecX.Init((ulong)m_inputSize);
      for(ulong i=0; i<(ulong)m_inputSize; i++) vecX[i] = x[i];
      return Predict(vecX);
   }

   void Fit(const double &X[], const double &y[],
            int nSamples, int outputSize,
            int batchSize=32, int epochs=100, double valFraction=0.2) {
      if(nSamples < 1 || outputSize < 1 || ArraySize(X) < nSamples * m_inputSize || ArraySize(y) < nSamples * outputSize) {
         if(m_verbose) Print("[ForgeAI] Fit(array): tamanos inconsistentes, no se entrena.");
         return;
      }
      matrix matX; matX.Init((ulong)nSamples, (ulong)m_inputSize);
      for(ulong i=0; i<(ulong)nSamples; i++)
         for(ulong j=0; j<(ulong)m_inputSize; j++) matX[i][j] = X[i * m_inputSize + j];
      matrix matY; matY.Init((ulong)nSamples, (ulong)outputSize);
      for(ulong i=0; i<(ulong)nSamples; i++)
         for(ulong j=0; j<(ulong)outputSize; j++) matY[i][j] = y[i * outputSize + j];
      Fit(matX, matY, batchSize, epochs, valFraction);
   }

   //---------------------------------------------------------------
   // Persistencia
   // Formato v2: magic | version | firma de arquitectura | pesos |
   //             flag optimizador | nombre | estado optimizador | momentos
   //---------------------------------------------------------------
   bool Save(string filename, bool withOptimizerState=true) { return SaveWeights(filename, withOptimizerState); }
   bool Load(string filename) { return LoadWeights(filename); }

   bool SaveWeights(string filename, bool withOptimizerState=true) {
      if(!m_built) return false;
      string tmp = filename + ".tmp";
      int fh = FileOpen(tmp, FILE_WRITE | FILE_BIN | FILE_ANSI | Flags());
      if(fh == INVALID_HANDLE) { if(m_verbose) Print("[ForgeAI] Cannot save to ", filename); return false; }

      FileWriteInteger(fh, FORGEAI_FILE_MAGIC);
      FileWriteInteger(fh, FORGEAI_FILE_VERSION);
      string sig = Signature();
      FileWriteInteger(fh, StringLen(sig));
      FileWriteString(fh, sig);
      for(int l=0; l<m_numLayers; l++) m_layers[l].SaveWeights(fh);

      bool withOpt = withOptimizerState && (m_optimizer != NULL);
      FileWriteInteger(fh, withOpt ? 1 : 0);
      if(withOpt) {
         string on = m_optimizer.Name();
         FileWriteInteger(fh, StringLen(on));
         FileWriteString(fh, on);
         m_optimizer.SaveState(fh);
         for(int l=0; l<m_numLayers; l++) m_layers[l].SaveState(fh);
      }
      FileClose(fh);

      // Escritura atomica: un cierre durante el guardado no corrompe el archivo previo
      if(!FileMove(tmp, Flags(), filename, FILE_REWRITE | Flags())) {
         if(m_verbose) Print("[ForgeAI] No se pudo reemplazar ", filename, " (error ", GetLastError(), ")");
         FileDelete(tmp, Flags());
         return false;
      }
      if(m_verbose) Print("[ForgeAI] Saved: ", filename);
      return true;
   }

   // false si falta el archivo, si la arquitectura/version no coincide o si esta corrupto.
   // Arquitectura distinta: no se toca el modelo. Corrupcion a mitad: el modelo se reinicializa.
   bool LoadWeights(string filename) {
      if(!m_built) return false;
      int fh = FileOpen(filename, FILE_READ | FILE_BIN | FILE_ANSI | Flags());
      if(fh == INVALID_HANDLE) { if(m_verbose) Print("[ForgeAI] Cannot load ", filename); return false; }

      if(FileReadInteger(fh) != FORGEAI_FILE_MAGIC) {
         FileClose(fh); if(m_verbose) Print("[ForgeAI] ", filename, ": formato desconocido o version antigua."); return false;
      }
      if(FileReadInteger(fh) != FORGEAI_FILE_VERSION) {
         FileClose(fh); if(m_verbose) Print("[ForgeAI] ", filename, ": version de archivo incompatible."); return false;
      }
      int sl = FileReadInteger(fh);
      if(sl <= 0 || sl > 4096) { FileClose(fh); if(m_verbose) Print("[ForgeAI] ", filename, ": cabecera corrupta."); return false; }
      string sig = FileReadString(fh, sl);
      if(sig != Signature()) {
         FileClose(fh);
         if(m_verbose) Print("[ForgeAI] ", filename, ": arquitectura distinta.");
         return false;
      }

      bool ok = true;
      for(int l=0; l<m_numLayers && ok; l++) ok = m_layers[l].LoadWeights(fh);

      if(ok && !FileIsEnding(fh) && FileReadInteger(fh) == 1 && m_optimizer != NULL && !FileIsEnding(fh)) {
         int nl = FileReadInteger(fh);
         string on = (nl > 0 && nl < 64) ? FileReadString(fh, nl) : "";
         if(on == m_optimizer.Name()) {
            ok = m_optimizer.LoadState(fh);
            for(int l=0; l<m_numLayers && ok; l++) ok = m_layers[l].LoadState(fh);
         }
         // otro optimizador: se conservan los pesos y el optimizador arranca limpio
      }
      FileClose(fh);

      if(!ok) {
         if(m_verbose) Print("[ForgeAI] ", filename, ": archivo corrupto/incompleto. Modelo reinicializado.");
         Build(m_inputSize);
         return false;
      }
      if(m_verbose) Print("[ForgeAI] Loaded: ", filename);
      return true;
   }

   //---------------------------------------------------------------
   // Persistencia CIFRADA (formato v3, en memoria -> cifrado -> disco)
   // El archivo no contiene cabecera reconocible ni la arquitectura en claro.
   //---------------------------------------------------------------
   bool SaveWeightsSecure(const string filename, const string secret, const string label,
                          const bool withOptimizerState=true) {
      if(!m_built) return false;
      g_fai.BeginWrite();
      FAI_WriteInt(0, FORGEAI_FILE_MAGIC3);
      FAI_WriteInt(0, FORGEAI_FILE_VERSION3);
      FAI_WriteStr(0, Signature());
      for(int l=0; l<m_numLayers; l++) m_layers[l].SaveWeights(0);
      bool withOpt = withOptimizerState && (m_optimizer != NULL);
      FAI_WriteInt(0, withOpt ? 1 : 0);
      if(withOpt) {
         FAI_WriteStr(0, m_optimizer.Name());
         m_optimizer.SaveState(0);
         for(int l=0; l<m_numLayers; l++) m_layers[l].SaveState(0);
      }
      uchar plain[];
      int n = g_fai.Take(plain);
      return FAI_WriteSecure(filename, Flags(), secret, label, plain, n);
   }

   // false: no existe / clave incorrecta / manipulado / otra arquitectura (modelo intacto)
   //        o corrupto a mitad (modelo reinicializado)
   bool LoadWeightsSecure(const string filename, const string secret, const string label) {
      if(!m_built) return false;
      uchar plain[];
      int n = 0;
      if(!FAI_ReadSecure(filename, Flags(), secret, label, plain, n)) return false;

      g_fai.BeginRead(plain, n);
      int magic = 0, ver = 0;
      string sig = "";
      bool ok = FAI_ReadInt(0, magic) && magic == FORGEAI_FILE_MAGIC3 &&
                FAI_ReadInt(0, ver)   && ver == FORGEAI_FILE_VERSION3 &&
                FAI_ReadStr(0, sig);
      if(!ok || sig != Signature()) { g_fai.End(); return false; }

      for(int l=0; l<m_numLayers && ok; l++) ok = m_layers[l].LoadWeights(0);

      int hasOpt = 0;
      if(ok && FAI_ReadInt(0, hasOpt) && hasOpt == 1 && m_optimizer != NULL) {
         string on = "";
         if(FAI_ReadStr(0, on) && on == m_optimizer.Name()) {
            ok = m_optimizer.LoadState(0);
            for(int l=0; l<m_numLayers && ok; l++) ok = m_layers[l].LoadState(0);
         }
      }
      g_fai.End();
      if(!ok) { Build(m_inputSize); return false; }
      return true;
   }

   int  InputSize() const { return m_inputSize; }
   int  OutputSize() const { return (m_numLayers > 0) ? m_layers[m_numLayers-1].OutputSize() : 0; }
   int  NumLayers() const { return m_numLayers; }
   bool IsBuilt()   const { return m_built; }
};

/*
CHANGELOG v0.2 (revision)
 - Adam: el contador t avanzaba por epoca y m/v por lote -> correccion de sesgo erronea.
   Ahora StepStart() se llama por lote.
 - Gradiente del lote = media (antes suma: la tasa efectiva escalaba con batchSize;
   afecta a SGD/RMSProp, Adam es casi invariante).
 - m_stopTraining y callbacks se reinician en cada Fit (antes un EarlyStopping disparado
   bloqueaba todos los Fit posteriores del mismo objeto).
 - Orden de muestras rebarajado en cada epoca (antes una sola permutacion).
 - Sin validacion (valFraction=0) los callbacks reciben la perdida de train (antes 0.0).
 - Validacion de dimensiones en Fit/Predict; batchSize<1 ya no cuelga el bucle.
 - Perdida NaN/Inf: se aborta sin aplicar el paso.
 - Guardado atomico (.tmp + FileMove) con cabecera, firma de arquitectura y estado de Adam.
   LoadWeights valida arquitectura, tamano y valores finitos.
 - ModelCheckpoint ahora guarda de verdad. Dropout sin division por cero (rate<1).
 - Inicializadores usan MathRand (reproducibles con MathSrand).
 - SetVerbose(), SetLearningRate() nuevos.
 - SetCommonFolder(): guardado en la carpeta comun (FILE_COMMON).
 - v0.3: SaveWeightsSecure/LoadWeightsSecure (cifrado + autenticacion), mensajes siempre bajo m_verbose.
*/

#endif
