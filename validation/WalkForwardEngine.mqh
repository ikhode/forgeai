//+------------------------------------------------------------------+
//|                                           WalkForwardEngine.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_WALKFORWARDENGINE_MQH
#define FORGEAI_WALKFORWARDENGINE_MQH

#include "../models/Sequential.mqh"
#include "../core/MathOps.mqh"

struct SWalkForwardSplit {
   int trainStart;
   int trainEnd;
   int testStart;
   int testEnd;
};

//+------------------------------------------------------------------+
//| CWalkForwardEngine — Time-Series Out-of-Sample Walk-Forward      |
//| Genera particiones temporales estrictamente cronologicas para    |
//| prevencion total de data leakage y sobreajuste fuera de muestra. |
//+------------------------------------------------------------------+
class CWalkForwardEngine {
private:
   int                m_trainSize;
   int                m_testSize;
   int                m_stepSize;
   bool               m_expanding;
   SWalkForwardSplit  m_splits[];
   int                m_numSplits;

public:
   CWalkForwardEngine(int trainSize = 500, int testSize = 100, int stepSize = 100, bool expanding = false)
      : m_trainSize(trainSize), m_testSize(testSize), m_stepSize(stepSize), m_expanding(expanding), m_numSplits(0) {
      if(m_trainSize < 10) m_trainSize = 10;
      if(m_testSize < 1) m_testSize = 1;
      if(m_stepSize < 1) m_stepSize = 1;
   }

   ~CWalkForwardEngine() {}

   void Configure(int trainSize, int testSize, int stepSize, bool expanding = false) {
      m_trainSize = (trainSize >= 10) ? trainSize : 10;
      m_testSize = (testSize >= 1) ? testSize : 1;
      m_stepSize = (stepSize >= 1) ? stepSize : 1;
      m_expanding = expanding;
   }

   int GenerateSplits(int totalSamples) {
      m_numSplits = 0;
      ArrayResize(m_splits, 0);

      if(totalSamples < m_trainSize + m_testSize) return 0;

      int cursor = 0;
      while(cursor + m_trainSize + m_testSize <= totalSamples) {
         ArrayResize(m_splits, m_numSplits + 1);

         if(m_expanding) {
            m_splits[m_numSplits].trainStart = 0;
         } else {
            m_splits[m_numSplits].trainStart = cursor;
         }

         m_splits[m_numSplits].trainEnd = cursor + m_trainSize - 1;
         m_splits[m_numSplits].testStart = cursor + m_trainSize;
         m_splits[m_numSplits].testEnd = cursor + m_trainSize + m_testSize - 1;

         m_numSplits++;
         cursor += m_stepSize;
      }

      return m_numSplits;
   }

   int NumSplits() const { return m_numSplits; }

   bool GetSplitInfo(int splitIdx, SWalkForwardSplit &outSplit) const {
      if(splitIdx < 0 || splitIdx >= m_numSplits) return false;
      outSplit = m_splits[splitIdx];
      return true;
   }

   bool ExtractSplitData(int splitIdx, const matrix &X_full, const matrix &y_full,
                        matrix &X_train, matrix &y_train,
                        matrix &X_test, matrix &y_test) const {
      if(splitIdx < 0 || splitIdx >= m_numSplits) return false;
      if(X_full.Rows() != y_full.Rows() || X_full.Rows() == 0) return false;

      SWalkForwardSplit sp = m_splits[splitIdx];
      ulong numColsX = X_full.Cols();
      ulong numColsY = y_full.Cols();

      ulong nTrain = (ulong)(sp.trainEnd - sp.trainStart + 1);
      ulong nTest = (ulong)(sp.testEnd - sp.testStart + 1);

      X_train.Init(nTrain, numColsX);
      y_train.Init(nTrain, numColsY);
      X_test.Init(nTest, numColsX);
      y_test.Init(nTest, numColsY);

      // Copiar entrenamiento
      for(ulong i = 0; i < nTrain; i++) {
         ulong srcRow = (ulong)sp.trainStart + i;
         for(ulong c = 0; c < numColsX; c++) X_train[i][c] = X_full[srcRow][c];
         for(ulong c = 0; c < numColsY; c++) y_train[i][c] = y_full[srcRow][c];
      }

      // Copiar prueba fuera de muestra (OOS)
      for(ulong i = 0; i < nTest; i++) {
         ulong srcRow = (ulong)sp.testStart + i;
         for(ulong c = 0; c < numColsX; c++) X_test[i][c] = X_full[srcRow][c];
         for(ulong c = 0; c < numColsY; c++) y_test[i][c] = y_full[srcRow][c];
      }

      return true;
   }

   bool EvaluateWalkForward(CSequential *model, const matrix &X_full, const matrix &y_full,
                            int epochsPerSplit, int batchSize,
                            matrix &outOOSPredictions, vector &outSegmentLosses) {
      if(CheckPointer(model) == POINTER_INVALID) return false;
      int nSplits = GenerateSplits((int)X_full.Rows());
      if(nSplits == 0) return false;

      outSegmentLosses.Resize((ulong)nSplits);

      ulong totalOOS = 0;
      for(int s = 0; s < nSplits; s++) {
         totalOOS += (ulong)(m_splits[s].testEnd - m_splits[s].testStart + 1);
      }
      outOOSPredictions.Init(totalOOS, y_full.Cols());

      ulong oosCursor = 0;

      for(int s = 0; s < nSplits; s++) {
         matrix X_tr, y_tr, X_te, y_te;
         if(!ExtractSplitData(s, X_full, y_full, X_tr, y_tr, X_te, y_te)) continue;

         // Entrenar modelo en la ventana de entrenamiento de este segmento
         model.Fit(X_tr, y_tr, batchSize, epochsPerSplit, 0.0);

         // Evaluar en ventana Fuera de Muestra (OOS)
         double segLoss = model.EvaluateLoss(X_te, y_te);
         outSegmentLosses[s] = segLoss;

         // Predecir OOS
         ulong nTe = X_te.Rows();
         for(ulong i = 0; i < nTe; i++) {
            vector sampleIn = X_te.Row(i);
            vector samplePred;
            model.Predict(sampleIn, samplePred);
            for(ulong c = 0; c < samplePred.Size(); c++) {
               outOOSPredictions[oosCursor + i][c] = samplePred[c];
            }
         }
         oosCursor += nTe;
      }

      return true;
   }
};

#endif
