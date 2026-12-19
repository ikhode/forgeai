//+------------------------------------------------------------------+
//|  Adam.mqh — Adam optimizer                                       |
//|  Fix: el contador t avanza por LOTE (antes por epoca), asi la    |
//|  correccion de sesgo coincide con las veces que se actualizan    |
//|  m y v. Su estado (t) ahora es persistible.                      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_ADAM_MQH
#define FORGEAI_ADAM_MQH
#include "BaseOptimizer.mqh"
#include "../core/Serialization.mqh"

class CAdam : public CBaseOptimizer {
private:
   double m_beta1, m_beta2, m_eps;
   int m_t;
public:
   CAdam(double lr=0.001, double b1=0.9, double b2=0.999, double eps=1e-8)
      : CBaseOptimizer(lr), m_beta1(b1), m_beta2(b2), m_eps(eps), m_t(0) {}

   string Name() const override { return "adam"; }
   void   ResetState() override { m_t = 0; }
   void   StepStart() override  { m_t++; }

   void SaveState(const int fh) const override { FAI_WriteInt(fh, m_t); }
   bool LoadState(const int fh) override {
      int t = 0;
      if(!FAI_ReadInt(fh, t) || t < 0) return false;
      m_t = t;
      return true;
   }

   void Update(matrix &W, const matrix &dW, matrix &mW, matrix &vW) override {
      int t = (m_t < 1) ? 1 : m_t;
      if(mW.Rows() != W.Rows() || mW.Cols() != W.Cols()) {
         mW.Init(W.Rows(), W.Cols()); mW.Fill(0.0);
         vW.Init(W.Rows(), W.Cols()); vW.Fill(0.0);
      }
      double bc1 = 1.0 - MathPow(m_beta1, t);
      double bc2 = 1.0 - MathPow(m_beta2, t);

      // Un gradiente no finito envenenaria m_hat/v_hat (y por tanto todos los
      // pasos siguientes) de forma permanente: se descarta el lote entero.
      for(ulong r0 = 0; r0 < dW.Rows(); r0++)
         for(ulong c0 = 0; c0 < dW.Cols(); c0++)
            if(!MathIsValidNumber(dW[r0][c0])) return;
      mW = m_beta1 * mW + (1.0 - m_beta1) * dW;
      vW = m_beta2 * vW + (1.0 - m_beta2) * (dW * dW);

      for(ulong r = 0; r < W.Rows(); r++)
         for(ulong c = 0; c < W.Cols(); c++) {
            double m_hat = mW[r][c] / bc1;
            double v_hat = vW[r][c] / bc2;
            double cand = W[r][c] - m_lr * m_hat / (MathSqrt(v_hat) + m_eps);
            if(MathIsValidNumber(cand)) W[r][c] = cand;   // un paso no finito no destruye el peso
         }
   }

   void Update(vector &b, const vector &db, vector &mb, vector &vb) override {
      int t = (m_t < 1) ? 1 : m_t;
      if(mb.Size() != b.Size()) {
         mb.Init(b.Size()); mb.Fill(0.0);
         vb.Init(b.Size()); vb.Fill(0.0);
      }
      double bc1 = 1.0 - MathPow(m_beta1, t);
      double bc2 = 1.0 - MathPow(m_beta2, t);

      for(ulong i0 = 0; i0 < db.Size(); i0++) if(!MathIsValidNumber(db[i0])) return;
      mb = m_beta1 * mb + (1.0 - m_beta1) * db;
      vb = m_beta2 * vb + (1.0 - m_beta2) * (db * db);

      for(ulong i = 0; i < b.Size(); i++) {
         double m_hat = mb[i] / bc1;
         double v_hat = vb[i] / bc2;
         double cand = b[i] - m_lr * m_hat / (MathSqrt(v_hat) + m_eps);
         if(MathIsValidNumber(cand)) b[i] = cand;   // un paso no finito no destruye el sesgo
      }
   }
};

#endif
