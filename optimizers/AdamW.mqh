//+------------------------------------------------------------------+
//|                                                        AdamW.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_ADAMW_MQH
#define FORGEAI_ADAMW_MQH

#include "BaseOptimizer.mqh"
#include "../core/MathOps.mqh"
#include "../core/Serialization.mqh"

//+------------------------------------------------------------------+
//| CAdamW: Optimizador Adam con Weight Decay Desacoplado y Clipping |
//+------------------------------------------------------------------+
class CAdamW : public CBaseOptimizer {
private:
   double m_beta1;
   double m_beta2;
   double m_eps;
   double m_weightDecay;
   double m_maxGradNorm;
   double m_maxGradValue;
   int    m_t;

   void ClipMatrix(matrix &dW) const {
      ulong rows = dW.Rows();
      ulong cols = dW.Cols();

      // 1. Clipping por Valor Absoluto
      if(m_maxGradValue > 0.0) {
         for(ulong r = 0; r < rows; r++) {
            for(ulong c = 0; c < cols; c++) {
               dW[r][c] = SafeClamp(dW[r][c], -m_maxGradValue, m_maxGradValue);
            }
         }
      }

      // 2. Clipping por Norma L2 Global
      if(m_maxGradNorm > 0.0) {
         double sumSq = 0.0;
         for(ulong r = 0; r < rows; r++) {
            for(ulong c = 0; c < cols; c++) {
               sumSq += dW[r][c] * dW[r][c];
            }
         }
         double norm = MathSqrt(sumSq);
         if(norm > m_maxGradNorm && norm > FORGEAI_EPSILON) {
            double scale = m_maxGradNorm / norm;
            dW = dW * scale;
         }
      }

      SanitizeMatrix(dW, 0.0);
   }

   void ClipVector(vector &db) const {
      ulong size = db.Size();

      // 1. Clipping por Valor Absoluto
      if(m_maxGradValue > 0.0) {
         for(ulong i = 0; i < size; i++) {
            db[i] = SafeClamp(db[i], -m_maxGradValue, m_maxGradValue);
         }
      }

      // 2. Clipping por Norma L2 Global
      if(m_maxGradNorm > 0.0) {
         double sumSq = 0.0;
         for(ulong i = 0; i < size; i++) {
            sumSq += db[i] * db[i];
         }
         double norm = MathSqrt(sumSq);
         if(norm > m_maxGradNorm && norm > FORGEAI_EPSILON) {
            double scale = m_maxGradNorm / norm;
            db = db * scale;
         }
      }

      SanitizeVector(db, 0.0);
   }

public:
   CAdamW(double lr = 0.001, double b1 = 0.9, double b2 = 0.999, double eps = 1e-8,
          double weightDecay = 0.01, double maxGradNorm = 1.0, double maxGradValue = 0.0)
      : CBaseOptimizer(lr), m_beta1(b1), m_beta2(b2), m_eps(eps),
        m_weightDecay(weightDecay), m_maxGradNorm(maxGradNorm),
        m_maxGradValue(maxGradValue), m_t(0) {}

   virtual string Name() const { return "adamw"; }
   virtual void   ResetState() { m_t = 0; }
   virtual void   StepStart()  { m_t++; }

   void SetWeightDecay(double wd)    { m_weightDecay = wd; }
   void SetMaxGradNorm(double norm)  { m_maxGradNorm = norm; }
   void SetMaxGradValue(double val)  { m_maxGradValue = val; }

   double GetWeightDecay()  const { return m_weightDecay; }
   double GetMaxGradNorm()   const { return m_maxGradNorm; }
   double GetMaxGradValue()  const { return m_maxGradValue; }

   virtual void SaveState(const int fh) const { FAI_WriteInt(fh, m_t); }
   virtual bool LoadState(const int fh) {
      int t = 0;
      if(!FAI_ReadInt(fh, t) || t < 0) return false;
      m_t = t;
      return true;
   }

   virtual void Update(matrix &W, const matrix &dW, matrix &mW, matrix &vW) {
      int t = (m_t < 1) ? 1 : m_t;
      if(mW.Rows() != W.Rows() || mW.Cols() != W.Cols()) {
         mW.Init(W.Rows(), W.Cols()); mW.Fill(0.0);
         vW.Init(W.Rows(), W.Cols()); vW.Fill(0.0);
      }

      matrix dW_clipped = dW;
      ClipMatrix(dW_clipped);

      // Decoupled Weight Decay (AdamW): W = W * (1 - lr * weightDecay)
      if(m_weightDecay > 0.0) {
         W = W * (1.0 - m_lr * m_weightDecay);
      }

      double bc1 = 1.0 - MathPow(m_beta1, t);
      double bc2 = 1.0 - MathPow(m_beta2, t);

      // Descarta el paso si el gradiente recortado no es finito (ver Adam.mqh).
      for(ulong r0 = 0; r0 < dW_clipped.Rows(); r0++)
         for(ulong c0 = 0; c0 < dW_clipped.Cols(); c0++)
            if(!MathIsValidNumber(dW_clipped[r0][c0])) return;
      mW = m_beta1 * mW + (1.0 - m_beta1) * dW_clipped;
      vW = m_beta2 * vW + (1.0 - m_beta2) * (dW_clipped * dW_clipped);

      ulong rows = W.Rows();
      ulong cols = W.Cols();
      for(ulong r = 0; r < rows; r++) {
         for(ulong c = 0; c < cols; c++) {
            double m_hat = mW[r][c] / bc1;
            double v_hat = vW[r][c] / bc2;
            double cand = W[r][c] - m_lr * m_hat / (MathSqrt(v_hat) + m_eps);
            if(MathIsValidNumber(cand)) W[r][c] = cand;   // no se pone a cero el peso si el paso no es finito
         }
      }

      // Los pesos ya se actualizan con guarda de finitud: no se sobrescriben con 0.
   }

   virtual void Update(vector &b, const vector &db, vector &mb, vector &vb) {
      int t = (m_t < 1) ? 1 : m_t;
      if(mb.Size() != b.Size()) {
         mb.Init(b.Size()); mb.Fill(0.0);
         vb.Init(b.Size()); vb.Fill(0.0);
      }

      vector db_clipped = db;
      ClipVector(db_clipped);

      // Decoupled Weight Decay para sesgo
      if(m_weightDecay > 0.0) {
         b = b * (1.0 - m_lr * m_weightDecay);
      }

      double bc1 = 1.0 - MathPow(m_beta1, t);
      double bc2 = 1.0 - MathPow(m_beta2, t);

      mb = m_beta1 * mb + (1.0 - m_beta1) * db_clipped;
      vb = m_beta2 * vb + (1.0 - m_beta2) * (db_clipped * db_clipped);

      ulong size = b.Size();
      for(ulong i = 0; i < size; i++) {
         double m_hat = mb[i] / bc1;
         double v_hat = vb[i] / bc2;
         double cand = b[i] - m_lr * m_hat / (MathSqrt(v_hat) + m_eps);
         if(MathIsValidNumber(cand)) b[i] = cand;   // no se pone a cero el sesgo si el paso no es finito
      }

      // El sesgo ya se actualiza con guarda de finitud: no se sobrescribe con 0.
   }
};

#endif
