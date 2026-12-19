//+------------------------------------------------------------------+
//|  Model.mqh — Functional API for Multi-Input/Multi-Output Models   |
//|  ForgeAI Deep Learning Framework v0.5.0                           |
//+------------------------------------------------------------------+
#ifndef FORGEAI_MODEL_MQH
#define FORGEAI_MODEL_MQH
#include "../layers/BaseLayer.mqh"
#include "../optimizers/BaseOptimizer.mqh"
#include "../losses/BaseLoss.mqh"
#include "../metrics/BaseMetric.mqh"
#include "../core/Serialization.mqh"

// Structural node connecting layers in a Directed Acyclic Graph (DAG)
struct CModelNode {
   int layerIdx;
   int parentIndices[]; // Array of parent layer indices feeding into this node
};

class CModel {
private:
   CBaseLayer     *m_layers[];
   CModelNode      m_nodes[];
   int             m_layerCount;
   int             m_inputNodeIndices[];
   int             m_outputNodeIndices[];

   CBaseOptimizer *m_optimizer;
   CBaseLoss      *m_loss;
   CBaseMetric    *m_metric;
   bool            m_built;

   // Intermediate cache during forward pass
   vector          m_nodeOutputs[];
   vector          m_nodeGradients[];

public:
   CModel() : m_layerCount(0), m_optimizer(NULL), m_loss(NULL), m_metric(NULL), m_built(false) {}

   ~CModel() {
      // Clean up owned layers if dynamically allocated
      for(int i = 0; i < m_layerCount; i++) {
         if(CheckPointer(m_layers[i]) == POINTER_DYNAMIC) {
            delete m_layers[i];
         }
      }
      ArrayFree(m_layers);
      ArrayFree(m_nodes);
      ArrayFree(m_nodeOutputs);
      ArrayFree(m_nodeGradients);
   }

   // Add a layer to the model DAG
   int AddLayer(CBaseLayer *layer, const int &parentIndices[]) {
      if(layer == NULL) return -1;
      int idx = m_layerCount;
      m_layerCount++;

      ArrayResize(m_layers, m_layerCount);
      ArrayResize(m_nodes, m_layerCount);
      ArrayResize(m_nodeOutputs, m_layerCount);
      ArrayResize(m_nodeGradients, m_layerCount);

      m_layers[idx] = layer;
      m_nodes[idx].layerIdx = idx;

      int nParents = ArraySize(parentIndices);
      ArrayResize(m_nodes[idx].parentIndices, nParents);
      for(int p = 0; p < nParents; p++) {
         m_nodes[idx].parentIndices[p] = parentIndices[p];
      }

      return idx;
   }

   // Specify input nodes
   void SetInputNodes(const int &inputIndices[]) {
      int n = ArraySize(inputIndices);
      ArrayResize(m_inputNodeIndices, n);
      for(int i = 0; i < n; i++) m_inputNodeIndices[i] = inputIndices[i];
   }

   // Specify output nodes
   void SetOutputNodes(const int &outputIndices[]) {
      int n = ArraySize(outputIndices);
      ArrayResize(m_outputNodeIndices, n);
      for(int i = 0; i < n; i++) m_outputNodeIndices[i] = outputIndices[i];
   }

   void Compile(CBaseOptimizer *opt, CBaseLoss *loss, CBaseMetric *metric=NULL) {
      m_optimizer = opt;
      m_loss      = loss;
      m_metric    = metric;
   }

   // Build all layers in topological order
   void Build(const int &inputSizes[]) {
      if(m_layerCount == 0) return;

      int nInputs = ArraySize(m_inputNodeIndices);
      for(int i = 0; i < nInputs; i++) {
         int nodeIdx = m_inputNodeIndices[i];
         if(nodeIdx >= 0 && nodeIdx < m_layerCount) {
            m_layers[nodeIdx].Build(inputSizes[i]);
         }
      }

      // Propagate output sizes down the DAG
      for(int i = 0; i < m_layerCount; i++) {
         int nParents = ArraySize(m_nodes[i].parentIndices);
         if(nParents > 0) {
            int parentInSize = 0;
            for(int p = 0; p < nParents; p++) {
               int pIdx = m_nodes[i].parentIndices[p];
               parentInSize += m_layers[pIdx].OutputSize();
            }
            m_layers[i].Build(parentInSize);
         }
      }

      m_built = true;
   }

   // Forward pass over DAG
   void Forward(const matrix &inputs, matrix &outputs, bool training=false) {
      if(!m_built) return;

      int nInputs = ArraySize(m_inputNodeIndices);
      int nOutputs = ArraySize(m_outputNodeIndices);

      // 1. Feed inputs into input nodes
      for(int i = 0; i < nInputs; i++) {
         int nodeIdx = m_inputNodeIndices[i];
         vector inVec = inputs.Row((ulong)i);
         m_layers[nodeIdx].Forward(inVec, m_nodeOutputs[nodeIdx], training);
      }

      // 2. Propagate through internal nodes
      for(int i = 0; i < m_layerCount; i++) {
         int nParents = ArraySize(m_nodes[i].parentIndices);
         if(nParents > 0) {
            // Concatenate output vectors from all parent nodes
            int totalIn = 0;
            for(int p = 0; p < nParents; p++) {
               int pIdx = m_nodes[i].parentIndices[p];
               totalIn += (int)m_nodeOutputs[pIdx].Size();
            }

            vector combinedInput; combinedInput.Init((ulong)totalIn);
            int offset = 0;
            for(int p = 0; p < nParents; p++) {
               int pIdx = m_nodes[i].parentIndices[p];
               int pLen = (int)m_nodeOutputs[pIdx].Size();
               for(int k = 0; k < pLen; k++) {
                  combinedInput[offset + k] = m_nodeOutputs[pIdx][k];
               }
               offset += pLen;
            }

            m_layers[i].Forward(combinedInput, m_nodeOutputs[i], training);
         }
      }

      // 3. Format output matrix
      outputs.Init((ulong)nOutputs, 0);
      for(int i = 0; i < nOutputs; i++) {
         int outNode = m_outputNodeIndices[i];
         int outLen = (int)m_nodeOutputs[outNode].Size();
         if(outputs.Cols() == 0) outputs.Init((ulong)nOutputs, (ulong)outLen);
         for(int k = 0; k < outLen; k++) {
            outputs[i][k] = m_nodeOutputs[outNode][k];
         }
      }
   }

   // Backward pass over DAG
   void Backward(const matrix &inputs, const matrix &grad_outputs, matrix &grad_inputs) {
      if(!m_built) return;

      int nInputs = ArraySize(m_inputNodeIndices);
      int nOutputs = ArraySize(m_outputNodeIndices);

      // Gradiente de cada entrada del modelo, recogido durante el recorrido.
      vector inGrads[];
      ArrayResize(inGrads, nInputs);

      for(int i = 0; i < m_layerCount; i++) {
         m_nodeGradients[i].Init((ulong)m_layers[i].OutputSize());
         m_nodeGradients[i].Fill(0.0);
      }

      // Set output gradients
      for(int i = 0; i < nOutputs; i++) {
         int outNode = m_outputNodeIndices[i];
         vector gVec = grad_outputs.Row((ulong)i);
         m_nodeGradients[outNode] = gVec;
      }

      // Reverse topological backward traversal
      for(int i = m_layerCount - 1; i >= 0; i--) {
         int nParents = ArraySize(m_nodes[i].parentIndices);
         vector layerInput;
         layerInput.Init((ulong)m_layers[i].InputSize());
         layerInput.Fill(0.0);
         if(nParents == 0) {
            // Input node: input comes from `inputs` matrix
            for(int inIdx = 0; inIdx < nInputs; inIdx++) {
               if(m_inputNodeIndices[inIdx] == i) {
                  layerInput = inputs.Row((ulong)inIdx);
                  break;
               }
            }
         } else {
            // Internal node: input is concatenated parent outputs
            int totalIn = 0;
            for(int p = 0; p < nParents; p++) totalIn += (int)m_nodeOutputs[m_nodes[i].parentIndices[p]].Size();
            layerInput.Init((ulong)totalIn);
            int offset = 0;
            for(int p = 0; p < nParents; p++) {
               int pIdx = m_nodes[i].parentIndices[p];
               int pLen = (int)m_nodeOutputs[pIdx].Size();
               for(int k = 0; k < pLen; k++) layerInput[offset + k] = m_nodeOutputs[pIdx][k];
               offset += pLen;
            }
         }

         vector gradIn;
         m_layers[i].Backward(layerInput, m_nodeGradients[i], gradIn);

         // Nodo de entrada: gradIn es exactamente dL/dInput de esa entrada.
         if(nParents == 0) {
            int matched = -1;
            for(int inIdx = 0; inIdx < nInputs; inIdx++) {
               if(m_inputNodeIndices[inIdx] == i) { matched = inIdx; break; }
            }
            if(matched >= 0 && gradIn.Size() > 0) inGrads[matched] = gradIn;
         }

         // Distribute gradIn to parent nodes
         if(nParents > 0) {
            int offset = 0;
            for(int p = 0; p < nParents; p++) {
               int pIdx = m_nodes[i].parentIndices[p];
               int pLen = m_layers[pIdx].OutputSize();
               for(int k = 0; k < pLen; k++) {
                  m_nodeGradients[pIdx][k] += gradIn[offset + k];
               }
               offset += pLen;
            }
         }
      }

      // Gradient with respect to each model input, as produced by the
      // corresponding input node during the reverse traversal.
      grad_inputs.Init((ulong)nInputs, 0);
      int maxInLen = 0;
      for(int i = 0; i < nInputs; i++) maxInLen = (int)MathMax(maxInLen, (int)inGrads[i].Size());
      if(maxInLen > 0) grad_inputs.Init((ulong)nInputs, (ulong)maxInLen);
      for(int i = 0; i < nInputs; i++) {
         int len = (int)inGrads[i].Size();
         for(int k = 0; k < len; k++) grad_inputs[i][k] = inGrads[i][k];
      }
   }

   void UpdateWeights() {
      if(m_optimizer == NULL) return;
      for(int i = 0; i < m_layerCount; i++) {
         m_layers[i].UpdateWeights(m_optimizer);
      }
   }

   void ZeroGrad() {
      for(int i = 0; i < m_layerCount; i++) {
         m_layers[i].ZeroGrad();
      }
   }

   bool Save(string filename) { return SaveWeights(filename); }
   bool Load(string filename) { return LoadWeights(filename); }

   bool SaveWeights(string filename) {
      int fh = FileOpen(filename, FILE_WRITE|FILE_BIN);
      if(fh == INVALID_HANDLE) return false;

      // Header: magic "FMOD", layer count
      FileWriteString(fh, "FMOD", 4);
      FileWriteInteger(fh, m_layerCount);

      for(int i = 0; i < m_layerCount; i++) {
         m_layers[i].SaveWeights(fh);
      }
      FileClose(fh);
      return true;
   }

   bool LoadWeights(string filename) {
      if(!m_built) return false;
      int fh = FileOpen(filename, FILE_READ|FILE_BIN);
      if(fh == INVALID_HANDLE) return false;

      string magic = FileReadString(fh, 4);
      if(magic != "FMOD") { FileClose(fh); return false; }

      int count = FileReadInteger(fh);
      if(count != m_layerCount) { FileClose(fh); return false; }

      for(int i = 0; i < m_layerCount; i++) {
         if(!m_layers[i].LoadWeights(fh)) {
            FileClose(fh);
            return false;
         }
      }
      FileClose(fh);
      return true;
   }

   bool IsBuilt() const { return m_built; }
   int LayerCount() const { return m_layerCount; }
};

#endif
