//+------------------------------------------------------------------+
//|                                                     AutoDiff.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_AUTODIFF_MQH
#define FORGEAI_AUTODIFF_MQH

#include "MathOps.mqh"

enum ENUM_OP_TYPE {
   OP_CONSTANT = 0,
   OP_ADD,
   OP_SUB,
   OP_MUL,
   OP_DIV,
   OP_RELU,
   OP_SIGMOID,
   OP_TANH,
   OP_EXP,
   OP_LOG
};

//+------------------------------------------------------------------+
//| CNode: Nodo individual del Grafo Computacional                  |
//+------------------------------------------------------------------+
class CNode {
public:
   double         val;
   double         grad;
   ENUM_OP_TYPE   op;
   CNode          *parentA;
   CNode          *parentB;
   bool           requiresGrad;

   CNode(double value = 0.0, bool reqGrad = true)
      : val(value), grad(0.0), op(OP_CONSTANT), parentA(NULL), parentB(NULL), requiresGrad(reqGrad) {}

   CNode(ENUM_OP_TYPE operation, CNode *a, CNode *b = NULL)
      : val(0.0), grad(0.0), op(operation), parentA(a), parentB(b), requiresGrad(true) {
      EvaluateForward();
   }

   void EvaluateForward() {
      switch(op) {
         case OP_CONSTANT:
            break;
         case OP_ADD:
            val = ((parentA != NULL) ? parentA.val : 0.0) + ((parentB != NULL) ? parentB.val : 0.0);
            break;
         case OP_SUB:
            val = ((parentA != NULL) ? parentA.val : 0.0) - ((parentB != NULL) ? parentB.val : 0.0);
            break;
         case OP_MUL:
            val = ((parentA != NULL) ? parentA.val : 0.0) * ((parentB != NULL) ? parentB.val : 0.0);
            break;
         case OP_DIV:
            val = SafeDiv((parentA != NULL) ? parentA.val : 0.0, (parentB != NULL) ? parentB.val : 1.0);
            break;
         case OP_RELU:
            val = (parentA != NULL && parentA.val > 0.0) ? parentA.val : 0.0;
            break;
         case OP_SIGMOID:
            val = 1.0 / (1.0 + MathExp(-SafeClamp((parentA != NULL) ? parentA.val : 0.0, -500.0, 500.0)));
            break;
         case OP_TANH:
            val = MathTanh(SafeClamp((parentA != NULL) ? parentA.val : 0.0, -30.0, 30.0));
            break;
         case OP_EXP:
            val = MathExp(SafeClamp((parentA != NULL) ? parentA.val : 0.0, -500.0, 500.0));
            break;
         case OP_LOG:
            val = MathLog(MathMax((parentA != NULL) ? parentA.val : 0.0, FORGEAI_EPSILON));
            break;
      }
      val = SanitizeValue(val, 0.0);
   }

   void PropagateBackward() {
      if(grad == 0.0) return;

      switch(op) {
         case OP_ADD:
            if(parentA != NULL && parentA.requiresGrad) parentA.grad += grad;
            if(parentB != NULL && parentB.requiresGrad) parentB.grad += grad;
            break;
         case OP_SUB:
            if(parentA != NULL && parentA.requiresGrad) parentA.grad += grad;
            if(parentB != NULL && parentB.requiresGrad) parentB.grad -= grad;
            break;
         case OP_MUL:
            if(parentA != NULL && parentA.requiresGrad && parentB != NULL) parentA.grad += grad * parentB.val;
            if(parentB != NULL && parentB.requiresGrad && parentA != NULL) parentB.grad += grad * parentA.val;
            break;
         case OP_DIV:
            if(parentB != NULL) {
               double bVal = parentB.val;
               if(parentA != NULL && parentA.requiresGrad) parentA.grad += SafeDiv(grad, bVal);
               if(parentB != NULL && parentB.requiresGrad && parentA != NULL) {
                  double bSq = bVal * bVal;
                  parentB.grad -= SafeDiv(grad * parentA.val, bSq);
               }
            }
            break;
         case OP_RELU:
            if(parentA != NULL && parentA.requiresGrad) {
               parentA.grad += (parentA.val > 0.0) ? grad : 0.0;
            }
            break;
         case OP_SIGMOID:
            if(parentA != NULL && parentA.requiresGrad) {
               double s = val;
               parentA.grad += grad * s * (1.0 - s);
            }
            break;
         case OP_TANH:
            if(parentA != NULL && parentA.requiresGrad) {
               double t = val;
               parentA.grad += grad * (1.0 - t * t);
            }
            break;
         case OP_EXP:
            if(parentA != NULL && parentA.requiresGrad) {
               parentA.grad += grad * val;
            }
            break;
         case OP_LOG:
            if(parentA != NULL && parentA.requiresGrad) {
               parentA.grad += SafeDiv(grad, MathMax(parentA.val, FORGEAI_EPSILON));
            }
            break;
         case OP_CONSTANT:
            break;
      }
   }
};

//+------------------------------------------------------------------+
//| CTapeGraph: Cinta de Diferenciación Automática Generica         |
//+------------------------------------------------------------------+
class CTapeGraph {
private:
   CNode *m_nodes[];
   int    m_numNodes;

public:
   CTapeGraph() : m_numNodes(0) {
      ArrayResize(m_nodes, 0);
   }

   ~CTapeGraph() {
      Clear();
   }

   void Clear() {
      for(int i = 0; i < m_numNodes; i++) {
         if(CheckPointer(m_nodes[i]) == POINTER_DYNAMIC) {
            delete m_nodes[i];
         }
      }
      m_numNodes = 0;
      ArrayResize(m_nodes, 0);
   }

   int NumNodes() const { return m_numNodes; }

   CNode* CreateLeafNode(double value, bool requiresGrad = true) {
      CNode *n = new CNode(value, requiresGrad);
      ArrayResize(m_nodes, m_numNodes + 1);
      m_nodes[m_numNodes++] = n;
      return n;
   }

   CNode* CreateOpNode(ENUM_OP_TYPE op, CNode *a, CNode *b = NULL) {
      CNode *n = new CNode(op, a, b);
      ArrayResize(m_nodes, m_numNodes + 1);
      m_nodes[m_numNodes++] = n;
      return n;
   }

   // Re-evalua todo el grafo en orden de creacion (hijos antes que padres).
   // Necesario para diferencias finitas: re-evaluar solo la raiz deja los
   // nodos intermedios con los valores anteriores y el gradiente sale mal.
   void Forward() {
      for(int i = 0; i < m_numNodes; i++) {
         if(CheckPointer(m_nodes[i]) == POINTER_DYNAMIC) m_nodes[i].EvaluateForward();
      }
   }

   void Backward(CNode *rootNode) {
      if(rootNode == NULL) return;

      // Reiniciar gradientes acumulados
      for(int i = 0; i < m_numNodes; i++) {
         if(CheckPointer(m_nodes[i]) == POINTER_DYNAMIC) m_nodes[i].grad = 0.0;
      }

      // Inicializar gradiente raíz d(Loss)/d(Loss) = 1.0
      rootNode.grad = 1.0;

      // Ejecución topológica inversa
      for(int i = m_numNodes - 1; i >= 0; i--) {
         if(CheckPointer(m_nodes[i]) == POINTER_DYNAMIC) m_nodes[i].PropagateBackward();
      }
   }
};

//+------------------------------------------------------------------+
//| CFiniteDifferenceChecker: Verificador de Gradientes Finitos       |
//+------------------------------------------------------------------+
class CFiniteDifferenceChecker {
public:
   // Devuelve el error relativo entre el gradiente analitico y el numerico.
   static double CheckGradientSingle(CNode *leafNode, CNode *lossNode, CTapeGraph &tape, const double eps = 1e-5) {
      if(leafNode == NULL || lossNode == NULL) return 0.0;

      // 1. Gradiente Analítico del Tape
      tape.Backward(lossNode);
      double analyticalGrad = leafNode.grad;

      // 2. Gradiente Numérico (Diferencias Finitas centradas)
      double origVal = leafNode.val;

      leafNode.val = origVal + eps;
      tape.Forward();
      double lossPlus = lossNode.val;

      leafNode.val = origVal - eps;
      tape.Forward();
      double lossMinus = lossNode.val;

      leafNode.val = origVal; // Restaurar
      tape.Forward();

      double numericalGrad = (lossPlus - lossMinus) / (2.0 * eps);

      // Error relativo
      double diff = MathAbs(analyticalGrad - numericalGrad);
      double denom = MathMax(MathAbs(analyticalGrad) + MathAbs(numericalGrad), FORGEAI_EPSILON);
      return diff / denom;
   }
};

#endif
