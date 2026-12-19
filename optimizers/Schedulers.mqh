//+------------------------------------------------------------------+
//|                                                   Schedulers.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_SCHEDULERS_MQH
#define FORGEAI_SCHEDULERS_MQH

#include "BaseOptimizer.mqh"

//+------------------------------------------------------------------+
//| CBaseLRScheduler: Clase base para planificadores de tasa de      |
//| aprendizaje en ForgeAI (v0.6.0).                                 |
//+------------------------------------------------------------------+
class CBaseLRScheduler {
protected:
   CBaseOptimizer *m_optimizer;
   double          m_initialLR;

public:
   CBaseLRScheduler(CBaseOptimizer *opt) : m_optimizer(opt), m_initialLR(0.001) {
      if(m_optimizer != NULL) m_initialLR = m_optimizer.GetLR();
   }

   virtual ~CBaseLRScheduler() {}

   virtual void Step(int epoch, double loss=0.0) = 0;

   virtual void Reset() {
      if(m_optimizer != NULL) m_optimizer.SetLR(m_initialLR);
   }

   double GetLR() const {
      return (m_optimizer != NULL) ? m_optimizer.GetLR() : m_initialLR;
   }
};

//+------------------------------------------------------------------+
//| CCosineAnnealingLR: Recocido cosenoidal de la tasa de aprendizaje|
//+------------------------------------------------------------------+
class CCosineAnnealingLR : public CBaseLRScheduler {
private:
   int    m_Tmax;
   double m_etaMin;

public:
   CCosineAnnealingLR(CBaseOptimizer *opt, int Tmax, double etaMin=1e-6)
      : CBaseLRScheduler(opt), m_Tmax((Tmax > 0) ? Tmax : 10), m_etaMin(etaMin) {}

   void Step(int epoch, double loss=0.0) {
      if(m_optimizer == NULL) return;
      int cur = epoch % m_Tmax;
      double lr = m_etaMin + 0.5 * (m_initialLR - m_etaMin) * (1.0 + MathCos(M_PI * (double)cur / (double)m_Tmax));
      m_optimizer.SetLR(lr);
   }
};

//+------------------------------------------------------------------+
//| CReduceLROnPlateau: Reduce la tasa al estancarse la perdida     |
//+------------------------------------------------------------------+
class CReduceLROnPlateau : public CBaseLRScheduler {
private:
   double m_factor;
   int    m_patience;
   double m_minLR;
   double m_bestLoss;
   int    m_badEpochs;

public:
   CReduceLROnPlateau(CBaseOptimizer *opt, double factor=0.5, int patience=5, double minLR=1e-6)
      : CBaseLRScheduler(opt),
        m_factor((factor > 0.0 && factor < 1.0) ? factor : 0.5),
        m_patience((patience > 0) ? patience : 5),
        m_minLR(minLR),
        m_bestLoss(DBL_MAX),
        m_badEpochs(0) {}

   void Step(int epoch, double loss=0.0) {
      if(m_optimizer == NULL) return;

      if(loss < m_bestLoss - 1e-7) {
         m_bestLoss = loss;
         m_badEpochs = 0;
      } else {
         m_badEpochs++;
         if(m_badEpochs >= m_patience) {
            double currentLR = m_optimizer.GetLR();
            double newLR = MathMax(m_minLR, currentLR * m_factor);
            m_optimizer.SetLR(newLR);
            m_badEpochs = 0;
         }
      }
   }

   void Reset() {
      CBaseLRScheduler::Reset();
      m_bestLoss = DBL_MAX;
      m_badEpochs = 0;
   }
};

//+------------------------------------------------------------------+
//| CStepLR: Reduce la tasa a intervalos fijos de epocas            |
//+------------------------------------------------------------------+
class CStepLR : public CBaseLRScheduler {
private:
   int    m_stepSize;
   double m_gamma;

public:
   CStepLR(CBaseOptimizer *opt, int stepSize=10, double gamma=0.5)
      : CBaseLRScheduler(opt),
        m_stepSize((stepSize > 0) ? stepSize : 10),
        m_gamma((gamma > 0.0 && gamma < 1.0) ? gamma : 0.5) {}

   void Step(int epoch, double loss=0.0) {
      if(m_optimizer == NULL) return;
      if(epoch > 0 && (epoch % m_stepSize == 0)) {
         double currentLR = m_optimizer.GetLR();
         m_optimizer.SetLR(currentLR * m_gamma);
      }
   }
};

#endif
