//+------------------------------------------------------------------+
//|  Conv1DLayer.mqh — 1D Convolutional & Max Pooling Layers         |
//|  ForgeAI Deep Learning Framework v0.5.0                           |
//+------------------------------------------------------------------+
#ifndef FORGEAI_CONV1DLAYER_MQH
#define FORGEAI_CONV1DLAYER_MQH
#include "BaseLayer.mqh"
#include "../core/Activations.mqh"
#include "../core/Initializers.mqh"
#include "../core/Serialization.mqh"
#include "../core/MathOps.mqh"

class CConv1DLayer : public CBaseLayer {
private:
   int m_filters;        // Number of output kernels (K)
   int m_kernelSize;     // Kernel size along time axis (S)
   int m_stride;         // Stride (step)
   int m_inSeqLen;       // Input sequence length (L_in)
   int m_inFeatures;     // Features per input timestep (F_in)
   int m_outSeqLen;      // Output sequence length (L_out)
   int m_inputSize;      // Total input vector size (L_in * F_in)
   bool m_samePadding;   // True for SAME padding, False for VALID padding
   ENUM_ACTIVATION  m_activation;
   ENUM_INITIALIZER m_initializer;

   bool m_warnedShape;
   bool m_warnedNonFinite;

public:
   matrix m_W;  // Matrix of shape (K, S * F_in)
   vector m_b;  // Vector of shape (K)
   matrix m_dW;
   vector m_db;

   // Optimizer states
   matrix m_mW, m_vW;
   vector m_mb, m_vb;

   // Cache for Backward pass
   vector m_z;  // Raw linear activations of length (L_out * K)

   CConv1DLayer(int filters, int kernelSize, int stride=1, bool samePadding=false,
                ENUM_ACTIVATION act=ACTIVATION_RELU, int inSeqLen=0, int inFeatures=0,
                ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="conv1d")
      : CBaseLayer(name), m_filters((filters>0)?filters:1), m_kernelSize((kernelSize>0)?kernelSize:1),
        m_stride((stride>0)?stride:1), m_inSeqLen(inSeqLen), m_inFeatures(inFeatures),
        m_inputSize(0), m_samePadding(samePadding), m_activation(act), m_initializer(init),
        m_warnedShape(false), m_warnedNonFinite(false) {}

   virtual void Build(int inputSize) {
      m_inputSize = (inputSize>0)?inputSize:1;
      if(m_inFeatures <= 0) m_inFeatures = 1;
      if(m_inSeqLen <= 0) m_inSeqLen = m_inputSize / m_inFeatures;
      if(m_inSeqLen <= 0) m_inSeqLen = 1;

      m_inFeatures = m_inputSize / m_inSeqLen;
      if(m_inFeatures <= 0) m_inFeatures = 1;

      // (sin relleno explicito: el padding SAME se calcula en Forward)
      if(m_samePadding) {
         m_outSeqLen = (int)MathCeil((double)m_inSeqLen / (double)m_stride);
      } else {
         m_outSeqLen = (m_inSeqLen >= m_kernelSize) ? ((m_inSeqLen - m_kernelSize) / m_stride + 1) : 1;
      }

      int fan_in  = m_kernelSize * m_inFeatures;

      InitWeights(m_W, fan_in, m_filters, m_initializer);
      m_b.Init((ulong)m_filters); m_b.Fill(0.0);

      m_dW.Init((ulong)m_filters, (ulong)fan_in); m_dW.Fill(0.0);
      m_db.Init((ulong)m_filters);               m_db.Fill(0.0);

      m_mW.Init((ulong)m_filters, (ulong)fan_in); m_mW.Fill(0.0);
      m_vW.Init((ulong)m_filters, (ulong)fan_in); m_vW.Fill(0.0);
      m_mb.Init((ulong)m_filters);               m_mb.Fill(0.0);
      m_vb.Init((ulong)m_filters);               m_vb.Fill(0.0);

      m_z.Init((ulong)(m_outSeqLen * m_filters));

      m_warnedShape = false;
      m_warnedNonFinite = false;
      m_built = true;
   }

   virtual string Signature() const {
      return StringFormat("conv1d:%d:%d:%d:%d:%d", m_filters, m_kernelSize, m_stride, m_outSeqLen, (int)m_activation);
   }

   virtual void Forward(const vector &in_data, vector &out_data, bool training=false) {
      if(!m_built || (int)in_data.Size() != m_inputSize) {
         if(!m_warnedShape) {
            PrintFormat("[ForgeAI] %s: entrada de %d valores, se esperaban %d. Salida a cero.",
                        m_name, (int)in_data.Size(), m_inputSize);
            m_warnedShape = true;
         }
         out_data.Init((ulong)OutputSize());
         out_data.Fill(0.0);
         return;
      }

      int K = m_filters;
      int S = m_kernelSize;
      int Fin = m_inFeatures;
      int Lin = m_inSeqLen;
      int Lout = m_outSeqLen;
      int fan_in = S * Fin;
      int pad = 0;

      if(m_samePadding) {
         pad = ((Lout - 1) * m_stride + S - Lin) / 2;
         if(pad < 0) pad = 0;
      }

      out_data.Init((ulong)(Lout * K));

      for(int l = 0; l < Lout; l++) {
         int start_t = l * m_stride - pad;
         for(int k = 0; k < K; k++) {
            double sum = m_b[k];
            for(int s = 0; s < S; s++) {
               int t = start_t + s;
               if(t >= 0 && t < Lin) {
                  for(int f = 0; f < Fin; f++) {
                     sum += m_W[k][s * Fin + f] * in_data[t * Fin + f];
                  }
               }
            }
            int idx = l * K + k;
            m_z[idx] = sum;
         }
      }

      if(SanitizeVector(m_z, 0.0) && !m_warnedNonFinite) {
         PrintFormat("[ForgeAI] %s: valor no finito detectado; sanitizado a 0.0.", m_name);
         m_warnedNonFinite = true;
      }

      m_z.Activation(out_data, m_activation);
   }

   virtual void Backward(const vector &in_data, const vector &grad_out, vector &grad_in) {
      if(!m_built) {
         grad_in.Init((ulong)m_inputSize); grad_in.Fill(0.0);
         return;
      }

      int K = m_filters;
      int S = m_kernelSize;
      int Fin = m_inFeatures;
      int Lin = m_inSeqLen;
      int Lout = m_outSeqLen;
      int pad = 0;

      if(m_samePadding) {
         pad = ((Lout - 1) * m_stride + S - Lin) / 2;
         if(pad < 0) pad = 0;
      }

      vector derivative;
      m_z.Derivative(derivative, m_activation);
      vector delta = grad_out * derivative;

      grad_in.Init((ulong)m_inputSize); grad_in.Fill(0.0);

      for(int l = 0; l < Lout; l++) {
         int start_t = l * m_stride - pad;
         for(int k = 0; k < K; k++) {
            double d_lk = delta[l * K + k];
            m_db[k] += d_lk;

            for(int s = 0; s < S; s++) {
               int t = start_t + s;
               if(t >= 0 && t < Lin) {
                  for(int f = 0; f < Fin; f++) {
                     int w_idx = s * Fin + f;
                     m_dW[k][w_idx] += d_lk * in_data[t * Fin + f];
                     grad_in[t * Fin + f] += d_lk * m_W[k][w_idx];
                  }
               }
            }
         }
      }
   }

   virtual void UpdateWeights(CBaseOptimizer *opt) {
      if(m_trainable && opt != NULL) {
         opt.Update(m_W, m_dW, m_mW, m_vW);
         opt.Update(m_b, m_db, m_mb, m_vb);
      }
   }

   virtual void ZeroGrad() {
      m_dW.Fill(0.0);
      m_db.Fill(0.0);
   }

   virtual int OutputSize() const { return m_outSeqLen * m_filters; }
   int OutputSequenceLength() const { return m_outSeqLen; }
   int Filters() const { return m_filters; }

   virtual void SaveWeights(int fh) const {
      FAI_WriteMatrix(fh, m_W);
      FAI_WriteVector(fh, m_b);
   }

   virtual bool LoadWeights(int fh) {
      if(!m_built) return false;
      matrix W; vector b;
      ulong rows = (ulong)m_filters;
      ulong cols = (ulong)(m_kernelSize * m_inFeatures);
      if(!FAI_ReadMatrix(fh, W, rows, cols)) return false;
      if(!FAI_ReadVector(fh, b, rows)) return false;
      m_W = W; m_b = b;
      return true;
   }

   virtual void SaveState(int fh) const {
      FAI_WriteMatrix(fh, m_mW); FAI_WriteMatrix(fh, m_vW);
      FAI_WriteVector(fh, m_mb); FAI_WriteVector(fh, m_vb);
   }

   virtual bool LoadState(int fh) {
      if(!m_built) return false;
      matrix mW, vW; vector mb, vb;
      ulong rows = (ulong)m_filters;
      ulong cols = (ulong)(m_kernelSize * m_inFeatures);
      if(!FAI_ReadMatrix(fh, mW, rows, cols)) return false;
      if(!FAI_ReadMatrix(fh, vW, rows, cols)) return false;
      if(!FAI_ReadVector(fh, mb, rows)) return false;
      if(!FAI_ReadVector(fh, vb, rows)) return false;
      m_mW = mW; m_vW = vW; m_mb = mb; m_vb = vb;
      return true;
   }
};

//+------------------------------------------------------------------+
//| CMaxPool1DLayer — 1D Max Pooling Layer                          |
//+------------------------------------------------------------------+
class CMaxPool1DLayer : public CBaseLayer {
private:
   int m_poolSize;
   int m_stride;
   int m_inSeqLen;
   int m_channels;
   int m_outSeqLen;
   int m_inputSize;
   matrix m_maxIndices; // Cache max index per pooled step and channel

public:
   CMaxPool1DLayer(int poolSize=2, int stride=0, int inSeqLen=0, int channels=0, string name="maxpool1d")
      : CBaseLayer(name), m_poolSize((poolSize>0)?poolSize:2), m_stride((stride>0)?stride:poolSize),
        m_inSeqLen(inSeqLen), m_channels(channels), m_inputSize(0) {
      m_trainable = false;
   }

   virtual void Build(int inputSize) {
      m_inputSize = (inputSize>0)?inputSize:1;
      if(m_channels <= 0) m_channels = 1;
      if(m_inSeqLen <= 0) m_inSeqLen = m_inputSize / m_channels;
      if(m_inSeqLen <= 0) m_inSeqLen = 1;

      m_channels = m_inputSize / m_inSeqLen;
      if(m_channels <= 0) m_channels = 1;

      m_outSeqLen = (m_inSeqLen >= m_poolSize) ? ((m_inSeqLen - m_poolSize) / m_stride + 1) : 1;
      m_maxIndices.Init((ulong)m_outSeqLen, (ulong)m_channels);
      m_built = true;
   }

   virtual void Forward(const vector &in_data, vector &out_data, bool training=false) {
      if(!m_built || (int)in_data.Size() != m_inputSize) {
         out_data.Init((ulong)OutputSize()); out_data.Fill(0.0);
         return;
      }

      int Lout = m_outSeqLen;
      int C = m_channels;
      out_data.Init((ulong)(Lout * C));

      for(int l = 0; l < Lout; l++) {
         int start_t = l * m_stride;
         for(int c = 0; c < C; c++) {
            double max_val = -1e308;
            int max_idx = start_t;
            for(int p = 0; p < m_poolSize; p++) {
               int t = start_t + p;
               if(t < m_inSeqLen) {
                  double val = in_data[t * C + c];
                  if(val > max_val) {
                     max_val = val;
                     max_idx = t;
                  }
               }
            }
            out_data[l * C + c] = max_val;
            m_maxIndices[l][c] = (double)max_idx;
         }
      }
   }

   virtual void Backward(const vector &in_data, const vector &grad_out, vector &grad_in) {
      if(!m_built) { grad_in.Init((ulong)m_inputSize); grad_in.Fill(0.0); return; }

      int Lout = m_outSeqLen;
      int C = m_channels;
      grad_in.Init((ulong)m_inputSize); grad_in.Fill(0.0);

      for(int l = 0; l < Lout; l++) {
         for(int c = 0; c < C; c++) {
            int max_t = (int)m_maxIndices[l][c];
            if(max_t >= 0 && max_t < m_inSeqLen) {
               grad_in[max_t * C + c] += grad_out[l * C + c];
            }
         }
      }
   }

   virtual void UpdateWeights(CBaseOptimizer *opt) {}
   virtual void ZeroGrad() {}
   virtual int OutputSize() const { return m_outSeqLen * m_channels; }

   virtual void SaveWeights(int fh) const {}
   virtual bool LoadWeights(int fh) { return true; }
};

#endif
