//+------------------------------------------------------------------+
//|                                               AttentionLayer.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_ATTENTIONLAYER_MQH
#define FORGEAI_ATTENTIONLAYER_MQH

#include "BaseLayer.mqh"
#include "../core/Initializers.mqh"
#include "../core/Serialization.mqh"
#include "../core/MathOps.mqh"

//+------------------------------------------------------------------+
//| CAttentionLayer: 1D Temporal Self-Attention (v0.6.0)             |
//| Proyecta la entrada en Query, Key, Value y calcula atencion      |
//| ponderada por softmax escalada:                                  |
//|    s_i = (q_i * k_i) / sqrt(N)                                   |
//|    a   = softmax(s)                                              |
//|    c   = a * v                                                   |
//|    out = W_O * c + b_O                                           |
//+------------------------------------------------------------------+
class CAttentionLayer : public CBaseLayer {
private:
   int m_size;

   // Cache de activacion para backward
   vector m_q, m_k, m_v;
   vector m_scores, m_attnWeights, m_context;

   bool m_warnedShape;

public:
   // Pesos proyectores Q, K, V, O
   matrix m_WQ, m_WK, m_WV, m_WO;
   vector m_bQ, m_bK, m_bV, m_bO;

   // Gradientes acumulados
   matrix m_dWQ, m_dWK, m_dWV, m_dWO;
   vector m_dbQ, m_dbK, m_dbV, m_dbO;

   // Estado del optimizador
   matrix m_mWQ, m_vWQ, m_mWK, m_vWK, m_mWV, m_vWV, m_mWO, m_vWO;
   vector m_mbQ, m_vbQ, m_mbK, m_vbK, m_mbV, m_vbV, m_mbO, m_vbO;

   CAttentionLayer(string name="attention")
      : CBaseLayer(name), m_size(0), m_warnedShape(false) {}

   void Build(int inputSize) {
      m_size = (inputSize > 0) ? inputSize : 1;

      // Inicializacion Glorot
      InitWeights(m_WQ, m_size, m_size, INIT_GLOROT_UNIFORM);
      InitWeights(m_WK, m_size, m_size, INIT_GLOROT_UNIFORM);
      InitWeights(m_WV, m_size, m_size, INIT_GLOROT_UNIFORM);
      InitWeights(m_WO, m_size, m_size, INIT_GLOROT_UNIFORM);

      m_bQ.Init((ulong)m_size); m_bQ.Fill(0.0);
      m_bK.Init((ulong)m_size); m_bK.Fill(0.0);
      m_bV.Init((ulong)m_size); m_bV.Fill(0.0);
      m_bO.Init((ulong)m_size); m_bO.Fill(0.0);

      m_dWQ.Init((ulong)m_size, (ulong)m_size); m_dWQ.Fill(0.0);
      m_dWK.Init((ulong)m_size, (ulong)m_size); m_dWK.Fill(0.0);
      m_dWV.Init((ulong)m_size, (ulong)m_size); m_dWV.Fill(0.0);
      m_dWO.Init((ulong)m_size, (ulong)m_size); m_dWO.Fill(0.0);

      m_dbQ.Init((ulong)m_size); m_dbQ.Fill(0.0);
      m_dbK.Init((ulong)m_size); m_dbK.Fill(0.0);
      m_dbV.Init((ulong)m_size); m_dbV.Fill(0.0);
      m_dbO.Init((ulong)m_size); m_dbO.Fill(0.0);

      // Estado del optimizador
      m_mWQ.Init((ulong)m_size, (ulong)m_size); m_mWQ.Fill(0.0);
      m_vWQ.Init((ulong)m_size, (ulong)m_size); m_vWQ.Fill(0.0);
      m_mWK.Init((ulong)m_size, (ulong)m_size); m_mWK.Fill(0.0);
      m_vWK.Init((ulong)m_size, (ulong)m_size); m_vWK.Fill(0.0);
      m_mWV.Init((ulong)m_size, (ulong)m_size); m_mWV.Fill(0.0);
      m_vWV.Init((ulong)m_size, (ulong)m_size); m_vWV.Fill(0.0);
      m_mWO.Init((ulong)m_size, (ulong)m_size); m_mWO.Fill(0.0);
      m_vWO.Init((ulong)m_size, (ulong)m_size); m_vWO.Fill(0.0);

      m_mbQ.Init((ulong)m_size); m_mbQ.Fill(0.0); m_vbQ.Init((ulong)m_size); m_vbQ.Fill(0.0);
      m_mbK.Init((ulong)m_size); m_mbK.Fill(0.0); m_vbK.Init((ulong)m_size); m_vbK.Fill(0.0);
      m_mbV.Init((ulong)m_size); m_mbV.Fill(0.0); m_vbV.Init((ulong)m_size); m_vbV.Fill(0.0);
      m_mbO.Init((ulong)m_size); m_mbO.Fill(0.0); m_vbO.Init((ulong)m_size); m_vbO.Fill(0.0);

      m_q.Init((ulong)m_size);
      m_k.Init((ulong)m_size);
      m_v.Init((ulong)m_size);
      m_scores.Init((ulong)m_size);
      m_attnWeights.Init((ulong)m_size);
      m_context.Init((ulong)m_size);

      m_warnedShape = false;
      m_built = true;
   }

   string Signature() const {
      return StringFormat("attention:%d", m_size);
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

      // Proyecciones Q, K, V
      m_q = m_WQ.MatMul(in_data) + m_bQ;
      m_k = m_WK.MatMul(in_data) + m_bK;
      m_v = m_WV.MatMul(in_data) + m_bV;

      // Puntuaciones escaladas
      double scale = 1.0 / MathSqrt((double)m_size);
      m_scores.Init((ulong)m_size);
      for(int i = 0; i < m_size; i++) {
         m_scores[i] = m_q[i] * m_k[i] * scale;
      }

      // Softmax sobre puntuaciones
      SafeSoftmax(m_scores, m_attnWeights);

      // Contexto
      m_context.Init((ulong)m_size);
      for(int i = 0; i < m_size; i++) {
         m_context[i] = m_attnWeights[i] * m_v[i];
      }

      // Salida proyectada
      out_data = m_WO.MatMul(m_context) + m_bO;
   }

   void Backward(const vector &in_data, const vector &grad_out, vector &grad_in) {
      if(!m_built || (int)grad_out.Size() != m_size) {
         grad_in.Init((ulong)m_size);
         grad_in.Fill(0.0);
         return;
      }

      // 1. Gradientes W_O y b_O
      m_dWO += grad_out.Outer(m_context);
      m_dbO += grad_out;
      vector grad_context = grad_out.MatMul(m_WO);

      // 2. Gradiente hacia m_attnWeights y m_v
      vector grad_v; grad_v.Init((ulong)m_size);
      vector grad_a; grad_a.Init((ulong)m_size);
      for(int i = 0; i < m_size; i++) {
         grad_v[i] = grad_context[i] * m_attnWeights[i];
         grad_a[i] = grad_context[i] * m_v[i];
      }

      // 3. Gradiente softmax hacia m_scores
      double dot = 0.0;
      for(int i = 0; i < m_size; i++) dot += grad_a[i] * m_attnWeights[i];

      vector grad_scores; grad_scores.Init((ulong)m_size);
      for(int i = 0; i < m_size; i++) {
         grad_scores[i] = m_attnWeights[i] * (grad_a[i] - dot);
      }

      // 4. Gradiente hacia m_q y m_k
      double scale = 1.0 / MathSqrt((double)m_size);
      vector grad_q; grad_q.Init((ulong)m_size);
      vector grad_k; grad_k.Init((ulong)m_size);
      for(int i = 0; i < m_size; i++) {
         grad_q[i] = grad_scores[i] * m_k[i] * scale;
         grad_k[i] = grad_scores[i] * m_q[i] * scale;
      }

      // 5. Acumulacion de gradientes W_V, W_K, W_Q
      m_dWV += grad_v.Outer(in_data); m_dbV += grad_v;
      m_dWK += grad_k.Outer(in_data); m_dbK += grad_k;
      m_dWQ += grad_q.Outer(in_data); m_dbQ += grad_q;

      // 6. Gradiente final de entrada
      grad_in = grad_v.MatMul(m_WV) + grad_k.MatMul(m_WK) + grad_q.MatMul(m_WQ);
   }

   void UpdateWeights(CBaseOptimizer *opt) {
      if(m_trainable && opt != NULL) {
         opt.Update(m_WQ, m_dWQ, m_mWQ, m_vWQ); opt.Update(m_bQ, m_dbQ, m_mbQ, m_vbQ);
         opt.Update(m_WK, m_dWK, m_mWK, m_vWK); opt.Update(m_bK, m_dbK, m_mbK, m_vbK);
         opt.Update(m_WV, m_dWV, m_mWV, m_vWV); opt.Update(m_bV, m_dbV, m_mbV, m_vbV);
         opt.Update(m_WO, m_dWO, m_mWO, m_vWO); opt.Update(m_bO, m_dbO, m_mbO, m_vbO);
      }
   }

   void ZeroGrad() {
      m_dWQ.Fill(0.0); m_dbQ.Fill(0.0);
      m_dWK.Fill(0.0); m_dbK.Fill(0.0);
      m_dWV.Fill(0.0); m_dbV.Fill(0.0);
      m_dWO.Fill(0.0); m_dbO.Fill(0.0);
   }

   int OutputSize() const { return m_size; }
   int InputSize()  const { return m_size; }

   void SaveWeights(int fh) const {
      FAI_WriteMatrix(fh, m_WQ); FAI_WriteVector(fh, m_bQ);
      FAI_WriteMatrix(fh, m_WK); FAI_WriteVector(fh, m_bK);
      FAI_WriteMatrix(fh, m_WV); FAI_WriteVector(fh, m_bV);
      FAI_WriteMatrix(fh, m_WO); FAI_WriteVector(fh, m_bO);
   }

   bool LoadWeights(int fh) {
      if(!m_built) return false;
      matrix WQ, WK, WV, WO;
      vector bQ, bK, bV, bO;
      ulong s = (ulong)m_size;
      if(!FAI_ReadMatrix(fh, WQ, s, s) || !FAI_ReadVector(fh, bQ, s)) return false;
      if(!FAI_ReadMatrix(fh, WK, s, s) || !FAI_ReadVector(fh, bK, s)) return false;
      if(!FAI_ReadMatrix(fh, WV, s, s) || !FAI_ReadVector(fh, bV, s)) return false;
      if(!FAI_ReadMatrix(fh, WO, s, s) || !FAI_ReadVector(fh, bO, s)) return false;
      m_WQ = WQ; m_bQ = bQ;
      m_WK = WK; m_bK = bK;
      m_WV = WV; m_bV = bV;
      m_WO = WO; m_bO = bO;
      return true;
   }

   void SaveState(int fh) const {
      FAI_WriteMatrix(fh, m_mWQ); FAI_WriteMatrix(fh, m_vWQ);
      FAI_WriteVector(fh, m_mbQ); FAI_WriteVector(fh, m_vbQ);
      FAI_WriteMatrix(fh, m_mWK); FAI_WriteMatrix(fh, m_vWK);
      FAI_WriteVector(fh, m_mbK); FAI_WriteVector(fh, m_vbK);
      FAI_WriteMatrix(fh, m_mWV); FAI_WriteMatrix(fh, m_vWV);
      FAI_WriteVector(fh, m_mbV); FAI_WriteVector(fh, m_vbV);
      FAI_WriteMatrix(fh, m_mWO); FAI_WriteMatrix(fh, m_vWO);
      FAI_WriteVector(fh, m_mbO); FAI_WriteVector(fh, m_vbO);
   }

   bool LoadState(int fh) {
      if(!m_built) return false;
      matrix mWQ, vWQ, mWK, vWK, mWV, vWV, mWO, vWO;
      vector mbQ, vbQ, mbK, vbK, mbV, vbV, mbO, vbO;
      ulong s = (ulong)m_size;
      if(!FAI_ReadMatrix(fh, mWQ, s, s) || !FAI_ReadMatrix(fh, vWQ, s, s)) return false;
      if(!FAI_ReadVector(fh, mbQ, s)    || !FAI_ReadVector(fh, vbQ, s))    return false;
      if(!FAI_ReadMatrix(fh, mWK, s, s) || !FAI_ReadMatrix(fh, vWK, s, s)) return false;
      if(!FAI_ReadVector(fh, mbK, s)    || !FAI_ReadVector(fh, vbK, s))    return false;
      if(!FAI_ReadMatrix(fh, mWV, s, s) || !FAI_ReadMatrix(fh, vWV, s, s)) return false;
      if(!FAI_ReadVector(fh, mbV, s)    || !FAI_ReadVector(fh, vbV, s))    return false;
      if(!FAI_ReadMatrix(fh, mWO, s, s) || !FAI_ReadMatrix(fh, vWO, s, s)) return false;
      if(!FAI_ReadVector(fh, mbO, s)    || !FAI_ReadVector(fh, vbO, s))    return false;
      m_mWQ = mWQ; m_vWQ = vWQ; m_mbQ = mbQ; m_vbQ = vbQ;
      m_mWK = mWK; m_vWK = vWK; m_mbK = mbK; m_vbK = vbK;
      m_mWV = mWV; m_vWV = vWV; m_mbV = mbV; m_vbV = vbV;
      m_mWO = mWO; m_vWO = vWO; m_mbO = mbO; m_vbO = vbO;
      return true;
   }
};

#endif
