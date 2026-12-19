//+------------------------------------------------------------------+
//|                                                    LayerNorm.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_LAYERNORM_MQH
#define FORGEAI_LAYERNORM_MQH

#include "BaseLayer.mqh"
#include "../core/Serialization.mqh"
#include "../core/MathOps.mqh"

//+------------------------------------------------------------------+
//| CLayerNorm: Layer Normalization (v0.6.0)                         |
//| Normaliza a traves de las caracteristicas de la capa:            |
//|    y_i = gamma_i * ((x_i - mean) / sqrt(var + eps)) + beta_i     |
//| Estabiliza el entrenamiento en redes profundas y recurrentes.     |
//+------------------------------------------------------------------+
class CLayerNorm : public CBaseLayer {
private:
   int    m_size;
   double m_eps;

   // Cache de activacion y varianza para backward
   vector m_xHat;
   double m_stdEps;

   bool   m_warnedShape;

public:
   // Pesos aprendibles: gamma (escala) y beta (desplazamiento)
   vector m_gamma;
   vector m_beta;

   // Gradientes
   vector m_dgamma;
   vector m_dbeta;

   // Estado del optimizador
   vector m_mGamma, m_vGamma;
   vector m_mBeta,  m_vBeta;

   CLayerNorm(double eps=1e-5, string name="layernorm")
      : CBaseLayer(name), m_size(0), m_eps((eps > 0) ? eps : 1e-5), m_stdEps(1.0), m_warnedShape(false) {}

   void Build(int inputSize) {
      m_size = (inputSize > 0) ? inputSize : 1;

      m_gamma.Init((ulong)m_size); m_gamma.Fill(1.0);
      m_beta.Init((ulong)m_size);  m_beta.Fill(0.0);

      m_dgamma.Init((ulong)m_size); m_dgamma.Fill(0.0);
      m_dbeta.Init((ulong)m_size);  m_dbeta.Fill(0.0);

      m_mGamma.Init((ulong)m_size); m_mGamma.Fill(0.0);
      m_vGamma.Init((ulong)m_size); m_vGamma.Fill(0.0);
      m_mBeta.Init((ulong)m_size);  m_mBeta.Fill(0.0);
      m_vBeta.Init((ulong)m_size);  m_vBeta.Fill(0.0);

      m_xHat.Init((ulong)m_size);   m_xHat.Fill(0.0);
      m_warnedShape = false;
      m_built = true;
   }

   string Signature() const {
      return StringFormat("layernorm:%d:%g", m_size, m_eps);
   }

   void Forward(const vector &in_data, vector &out_data, bool training=false) {
      if(!m_built || (int)in_data.Size() != m_size) {
         if(!m_warnedShape) {
            PrintFormat("[ForgeAI] %s: tamano de entrada no valido (%d vs %d). Salida a cero.",
                        m_name, (int)in_data.Size(), m_size);
            m_warnedShape = true;
         }
         out_data.Init((ulong)m_size);
         out_data.Fill(0.0);
         return;
      }

      // 1. Media
      double mean = 0.0;
      for(int i = 0; i < m_size; i++) mean += in_data[i];
      mean /= (double)m_size;

      // 2. Varianza
      double var = 0.0;
      for(int i = 0; i < m_size; i++) {
         double diff = in_data[i] - mean;
         var += diff * diff;
      }
      var /= (double)m_size;

      m_stdEps = MathSqrt(var + m_eps);
      double invStd = 1.0 / m_stdEps;

      // 3. Normalizacion + Transformacion afin
      out_data.Init((ulong)m_size);
      for(int i = 0; i < m_size; i++) {
         m_xHat[i] = (in_data[i] - mean) * invStd;
         out_data[i] = m_gamma[i] * m_xHat[i] + m_beta[i];
      }
   }

   void Backward(const vector &in_data, const vector &grad_out, vector &grad_in) {
      if(!m_built || (int)grad_out.Size() != m_size) {
         grad_in.Init((ulong)m_size);
         grad_in.Fill(0.0);
         return;
      }

      vector dxhat;
      dxhat.Init((ulong)m_size);

      double sum_dxhat = 0.0;
      double sum_dxhat_xhat = 0.0;

      for(int i = 0; i < m_size; i++) {
         m_dgamma[i] += grad_out[i] * m_xHat[i];
         m_dbeta[i]  += grad_out[i];

         dxhat[i] = grad_out[i] * m_gamma[i];
         sum_dxhat += dxhat[i];
         sum_dxhat_xhat += dxhat[i] * m_xHat[i];
      }

      double invStd = 1.0 / m_stdEps;
      double invN   = 1.0 / (double)m_size;

      grad_in.Init((ulong)m_size);
      for(int i = 0; i < m_size; i++) {
         grad_in[i] = invStd * (dxhat[i] - (sum_dxhat * invN) - (m_xHat[i] * sum_dxhat_xhat * invN));
      }
   }

   void UpdateWeights(CBaseOptimizer *opt) {
      if(m_trainable && opt != NULL) {
         opt.Update(m_gamma, m_dgamma, m_mGamma, m_vGamma);
         opt.Update(m_beta,  m_dbeta,  m_mBeta,  m_vBeta);
      }
   }

   void ZeroGrad() {
      m_dgamma.Fill(0.0);
      m_dbeta.Fill(0.0);
   }

   int OutputSize() const { return m_size; }
   int InputSize()  const { return m_size; }

   void SaveWeights(int fh) const {
      FAI_WriteVector(fh, m_gamma);
      FAI_WriteVector(fh, m_beta);
   }

   bool LoadWeights(int fh) {
      if(!m_built) return false;
      vector gamma, beta;
      if(!FAI_ReadVector(fh, gamma, (ulong)m_size)) return false;
      if(!FAI_ReadVector(fh, beta,  (ulong)m_size)) return false;
      m_gamma = gamma;
      m_beta  = beta;
      return true;
   }

   void SaveState(int fh) const {
      FAI_WriteVector(fh, m_mGamma); FAI_WriteVector(fh, m_vGamma);
      FAI_WriteVector(fh, m_mBeta);  FAI_WriteVector(fh, m_vBeta);
   }

   bool LoadState(int fh) {
      if(!m_built) return false;
      vector mG, vG, mB, vB;
      if(!FAI_ReadVector(fh, mG, (ulong)m_size)) return false;
      if(!FAI_ReadVector(fh, vG, (ulong)m_size)) return false;
      if(!FAI_ReadVector(fh, mB, (ulong)m_size)) return false;
      if(!FAI_ReadVector(fh, vB, (ulong)m_size)) return false;
      m_mGamma = mG; m_vGamma = vG; m_mBeta = mB; m_vBeta = vB;
      return true;
   }
};

#endif
