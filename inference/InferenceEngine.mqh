//+------------------------------------------------------------------+
//|                                              InferenceEngine.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_INFERENCEENGINE_MQH
#define FORGEAI_INFERENCEENGINE_MQH

#include "../models/Sequential.mqh"
#include "../core/MathOps.mqh"

//+------------------------------------------------------------------+
//| CInferenceEngine: Inferencia congelada (sin entrenamiento)        |
//| Mantiene punteros al modelo y valida la forma de la entrada; el   |
//| coste por llamada es el de un forward sin dropout ni gradientes.  |
//+------------------------------------------------------------------+
class CInferenceEngine {
private:
   CSequential *m_sourceModel;
   int          m_inputSize;
   int          m_outputSize;
   bool         m_isFrozen;

   // Buffer reutilizado para la salida del hot path
   vector       m_nextBuffer;

public:
   CInferenceEngine() : m_sourceModel(NULL), m_inputSize(0), m_outputSize(0), m_isFrozen(false) {}

   ~CInferenceEngine() {}

   // Congela el modelo validando la forma de entrada/salida
   bool Freeze(CSequential *model) {
      m_isFrozen = false;   // un intento fallido no debe dejar el motor congelado
      if(model == NULL || !model.IsBuilt()) return false;
      m_sourceModel = model;

      // Evaluar prediccion dummy para conocer el tamano de salida
      vector dummyIn;
      dummyIn.Init((ulong)model.InputSize());
      dummyIn.Fill(0.0);

      vector dummyOut;
      m_sourceModel.Predict(dummyIn, dummyOut);
      if(dummyOut.Size() == 0) return false;

      m_inputSize = model.InputSize();
      m_outputSize = (int)dummyOut.Size();

      m_nextBuffer.Init((ulong)m_outputSize);

      m_isFrozen = true;
      PrintFormat("[InferenceEngine] Modelo congelado: input=%d, output=%d",
                  m_inputSize, m_outputSize);
      return true;
   }

   // Inferencia rapida: devuelve la primera salida (probabilidad / valor)
   inline double PredictFast(const vector &x) {
      if(!m_isFrozen || m_sourceModel == NULL) return 0.0;
      if((int)x.Size() != m_inputSize) return 0.0;

      m_sourceModel.Predict(x, m_nextBuffer);
      return (m_nextBuffer.Size() > 0) ? m_nextBuffer[0] : 0.0;
   }

   inline bool PredictFastVector(const vector &x, vector &out) {
      if(!m_isFrozen || m_sourceModel == NULL) return false;
      if((int)x.Size() != m_inputSize) return false;

      m_sourceModel.Predict(x, out);
      return (out.Size() > 0);
   }

   bool IsFrozen() const { return m_isFrozen; }
   int InputSize() const { return m_inputSize; }
   int OutputSize() const { return m_outputSize; }
};

#endif
