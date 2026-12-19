//+------------------------------------------------------------------+
//|                                                 DataPipeline.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_DATAPIPELINE_MQH
#define FORGEAI_DATAPIPELINE_MQH

#include "../core/MathOps.mqh"
#include "../models/Sequential.mqh"

//+------------------------------------------------------------------+
//| COutOfSampleScaler: Normalización Estricta sin Fuga de Información|
//+------------------------------------------------------------------+
class COutOfSampleScaler {
private:
   vector m_mean;
   vector m_std;
   bool   m_isFitted;

public:
   COutOfSampleScaler() : m_isFitted(false) {}

   bool Fit(const matrix &X_train) {
      ulong rows = X_train.Rows();
      ulong cols = X_train.Cols();
      if(rows == 0 || cols == 0) return false;

      m_mean.Init(cols);
      m_std.Init(cols);

      for(ulong c = 0; c < cols; c++) {
         double sum = 0.0;
         for(ulong r = 0; r < rows; r++) {
            sum += X_train[r][c];
         }
         double mean = sum / (double)rows;
         m_mean[c] = mean;

         double sumSq = 0.0;
         for(ulong r = 0; r < rows; r++) {
            double diff = X_train[r][c] - mean;
            sumSq += diff * diff;
         }
         double stdVal = MathSqrt(sumSq / MathMax(1.0, (double)(rows - 1)));
         m_std[c] = MathMax(stdVal, FORGEAI_EPSILON);
      }

      m_isFitted = true;
      return true;
   }

   bool Transform(matrix &X) const {
      if(!m_isFitted) return false;
      ulong rows = X.Rows();
      ulong cols = X.Cols();
      if(cols != m_mean.Size()) return false;

      for(ulong r = 0; r < rows; r++) {
         for(ulong c = 0; c < cols; c++) {
            X[r][c] = (X[r][c] - m_mean[c]) / m_std[c];
         }
      }
      SanitizeMatrix(X, 0.0);
      return true;
   }

   bool TransformVector(vector &x) const {
      if(!m_isFitted || x.Size() != m_mean.Size()) return false;
      for(ulong c = 0; c < x.Size(); c++) {
         x[c] = (x[c] - m_mean[c]) / m_std[c];
      }
      SanitizeVector(x, 0.0);
      return true;
   }

   bool IsFitted() const { return m_isFitted; }

   //--- Accessors so the fitted statistics can be persisted next to the model.
   //--- Without them an EA cannot reload a trained model and keep predicting
   //--- consistently: the same mean/std must be applied to live features.
   vector Mean() const { return m_mean; }
   vector Std()  const { return m_std; }

   bool SetMeanStd(const vector &mean, const vector &std) {
      if(mean.Size() == 0 || mean.Size() != std.Size()) return false;
      // std <= 0 provocaba division por cero en Transform(): el Inf resultante
      // lo convertia Sanitize() en 0 sin avisar. Se rechaza el estado.
      for(ulong i = 0; i < std.Size(); i++)
         if(!MathIsValidNumber(std[i]) || std[i] <= 0.0) return false;
      m_mean = mean;
      m_std  = std;
      m_isFitted = true;
      return true;
   }
};

//+------------------------------------------------------------------+
//| CDataPipelineUtils: Diagnóstico Anti-Look-Ahead & Overfit Batch   |
//+------------------------------------------------------------------+
class CDataPipelineUtils {
public:
   // Verifica que la secuencia de timestamps sea estrictamente monotónica creciente
   static bool AssertNoLookAheadTime(const datetime &timestamps[]) {
      int n = ArraySize(timestamps);
      for(int i = 1; i < n; i++) {
         if(timestamps[i] <= timestamps[i - 1]) {
            PrintFormat("[DataPipeline] Fuga temporal detectada en indice %d: %s <= %s",
                        i, TimeToString(timestamps[i]), TimeToString(timestamps[i - 1]));
            return false;
         }
      }
      return true;
   }

   // Test de Capacidad del Modelo: Memorización de un Lote Pequeno (Overfit-One-Batch)
   static bool TestOverfitOneBatch(CSequential *model, const matrix &X_batch, const matrix &y_batch,
                                   int maxEpochs = 500, double targetLoss = 0.001) {
      if(model == NULL || X_batch.Rows() == 0 || X_batch.Rows() != y_batch.Rows()) return false;

      PrintFormat("[DataPipeline] Iniciando Overfit-One-Batch Test (%d muestras, max %d epocas)...",
                  (int)X_batch.Rows(), maxEpochs);

      bool origVerbose = model.Verbose(); // se restaura el estado real del modelo
      model.SetVerbose(false);

      double initialLoss = model.EvaluateLoss(X_batch, y_batch);

      for(int ep = 0; ep < maxEpochs; ep++) {
         model.Fit(X_batch, y_batch, (int)X_batch.Rows(), 1, 0.0);
         double currentLoss = model.EvaluateLoss(X_batch, y_batch);

         if(currentLoss <= targetLoss) {
            PrintFormat("[DataPipeline] Overfit-One-Batch EXITOSO en epoca %d: Loss %.6f <= %.6f",
                        ep + 1, currentLoss, targetLoss);
            model.SetVerbose(origVerbose);
            return true;
         }
      }

      double finalLoss = model.EvaluateLoss(X_batch, y_batch);
      PrintFormat("[DataPipeline] Overfit-One-Batch NO ALCANZO EL TARGET: Loss inicial %.6f -> final %.6f (Target: %.6f)",
                  initialLoss, finalLoss, targetLoss);
      model.SetVerbose(origVerbose);
      return (finalLoss < initialLoss * 0.1); // Retorna true si disminuyo al menos un 90%
   }
};

#endif
