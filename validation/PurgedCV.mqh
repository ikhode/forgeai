//+------------------------------------------------------------------+
//|                                                     PurgedCV.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_PURGEDCV_MQH
#define FORGEAI_PURGEDCV_MQH

#include "../core/MathOps.mqh"

//+------------------------------------------------------------------+
//| Estructura para definir el intervalo temporal de una muestra    |
//+------------------------------------------------------------------+
struct STimeInterval {
   datetime startTime;
   datetime endTime;
};

//+------------------------------------------------------------------+
//| Estructura de Fold para Validación Purgada                      |
//+------------------------------------------------------------------+
struct SCVFold {
   int trainIndices[];
   int testIndices[];
   int trainCount;
   int testCount;
};

//+------------------------------------------------------------------+
//| CPurgedKFold: Purged & Embargoed Cross-Validation (López de Prado)|
//+------------------------------------------------------------------+
class CPurgedKFold {
private:
   int m_nSplits;
   int m_purgeWindow;    // Número de muestras a purgar antes y después del fold de test
   int m_embargoWindow;  // Número de muestras a purgar después del test (embargo post-test)

public:
   CPurgedKFold(int nSplits = 5, int purgeWindow = 5, int embargoWindow = 5)
      : m_nSplits(nSplits), m_purgeWindow(purgeWindow), m_embargoWindow(embargoWindow) {
      if(m_nSplits < 2) m_nSplits = 2;
      if(m_purgeWindow < 0) m_purgeWindow = 0;
      if(m_embargoWindow < 0) m_embargoWindow = 0;
   }

   // Genera los folds garantizando CERO fuga temporal
   bool Split(const int nSamples, SCVFold &folds[]) {
      if(nSamples < m_nSplits * 2) return false;
      ArrayResize(folds, m_nSplits);

      int testSize = nSamples / m_nSplits;
      if(testSize < 1) return false;

      for(int k = 0; k < m_nSplits; k++) {
         int testStart = k * testSize;
         int testEnd = (k == m_nSplits - 1) ? nSamples - 1 : (testStart + testSize - 1);

         // Calcular límites de Purga y Embargo
         int purgeStart = MathMax(0, testStart - m_purgeWindow);
         int embargoEnd = MathMin(nSamples - 1, testEnd + m_purgeWindow + m_embargoWindow);

         // Asignar índices de Test
         folds[k].testCount = testEnd - testStart + 1;
         ArrayResize(folds[k].testIndices, folds[k].testCount);
         for(int i = 0; i < folds[k].testCount; i++) {
            folds[k].testIndices[i] = testStart + i;
         }

         // Asignar índices de Train excluyendo la ventana de Purga y Embargo
         folds[k].trainCount = 0;
         ArrayResize(folds[k].trainIndices, nSamples);

         for(int i = 0; i < nSamples; i++) {
            // Si cae dentro de la zona prohibida (purgeStart a embargoEnd), se descarta
            if(i >= purgeStart && i <= embargoEnd) continue;

            folds[k].trainIndices[folds[k].trainCount++] = i;
         }

         ArrayResize(folds[k].trainIndices, folds[k].trainCount);
      }

      return true;
   }

   // Cálculo de Unicidad de Muestras (Uniqueness Weighting) para ponderar la pérdida
   static bool CalculateSampleUniqueness(const STimeInterval &intervals[], vector &weights) {
      int n = ArraySize(intervals);
      if(n == 0) return false;
      weights.Init((ulong)n);

      // Calcular solapamiento en cada punto temporal
      for(int i = 0; i < n; i++) {
         double concurrency = 0.0;
         for(int j = 0; j < n; j++) {
            // Verificar si el intervalo i y el j se solapan
            if(intervals[i].startTime <= intervals[j].endTime && intervals[i].endTime >= intervals[j].startTime) {
               concurrency += 1.0;
            }
         }
         weights[i] = SafeDiv(1.0, MathMax(1.0, concurrency));
      }

      // Normalizar pesos para que sumen N
      double sumW = weights.Sum();
      if(sumW > FORGEAI_EPSILON) {
         weights = weights * ((double)n / sumW);
      }
      return true;
   }
};

#endif
