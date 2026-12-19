//+------------------------------------------------------------------+
//|  SoftmaxLayer.mqh — softmax with the full Jacobian backward      |
//|                                                                  |
//|  AF_SOFTMAX inside CDenseLayer applies the elementwise derivative |
//|  y*(1-y), which is only correct for a fused cross-entropy. This   |
//|  layer uses the correct Jacobian-vector product                   |
//|      dL/dz_i = y_i * (g_i - sum_j g_j y_j)                        |
//|  so it composes correctly with ANY loss (MSE, MAE, BCE, CCE).     |
//|  CCategoricalCrossEntropy::Gradient() therefore returns dL/dp =   |
//|  -t/p (not the fused p-t form) and the Jacobian is applied once.  |
//+------------------------------------------------------------------+
#ifndef FORGEAI_SOFTMAXLAYER_MQH
#define FORGEAI_SOFTMAXLAYER_MQH
#include "BaseLayer.mqh"
#include "../core/MathOps.mqh"

class CSoftmaxLayer : public CBaseLayer {
private:
   int    m_size;
   vector m_y;
   bool   m_valid;

public:
   CSoftmaxLayer(string name="softmax")
      : CBaseLayer(name), m_size(0), m_valid(false) {}

   void Build(int inputSize) override {
      m_size = (inputSize>0) ? inputSize : 1;
      m_y.Init((ulong)m_size);
      m_y.Fill(0.0);
      m_valid = false;
      m_built = true;
   }

   string Signature() const override { return StringFormat("softmax:%d", m_size); }

   void Forward(const vector &in_data, vector &out_data, bool training=false) override {
      if(!m_built || (int)in_data.Size() != m_size) {
         out_data.Init((ulong)m_size);
         out_data.Fill(0.0);
         m_valid = false;
         return;
      }
      SafeSoftmax(in_data, out_data);   // max-shifted, overflow safe
      m_y = out_data;
      m_valid = true;
   }

   void Backward(const vector &in_data, const vector &grad_out, vector &grad_in) override {
      if(!m_valid || (int)grad_out.Size() != m_size) {
         grad_in.Init((ulong)m_size);
         grad_in.Fill(0.0);
         return;
      }
      double dot = 0.0;
      for(int i = 0; i < m_size; i++) dot += grad_out[i] * m_y[i];
      grad_in.Init((ulong)m_size);
      for(int i = 0; i < m_size; i++) grad_in[i] = m_y[i] * (grad_out[i] - dot);
   }

   void UpdateWeights(CBaseOptimizer *opt) override {}
   void ZeroGrad() override {}
   int  OutputSize() const override { return m_size; }
   void SaveWeights(int fh) const override {}
   bool LoadWeights(int fh) override { return true; }
};

#endif
