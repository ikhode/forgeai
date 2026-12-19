//+------------------------------------------------------------------+
//|                                                KNNQLearning.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai       |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_KNNQLEARNING_MQH
#define FORGEAI_KNNQLEARNING_MQH

#include "../core/MathOps.mqh"




//+------------------------------------------------------------------+
//| Políticas de Exploración para Reinforcement Learning             |
//+------------------------------------------------------------------+
enum ENUM_RL_EXPLORATION_POLICY
{
   RL_POLICY_EPSILON_GREEDY = 0,   // Epsilon-greedy (exploración aleatoria con prob epsilon)
   RL_POLICY_SOFTMAX        = 1,   // Boltzmann / Softmax probabilístico según Q-values
   RL_POLICY_GREEDY         = 2    // Explotación pura (ArgMax Q-values)
};

//+------------------------------------------------------------------+
//| Tipo de Kernel de Distancia para Interpolación KNN               |
//+------------------------------------------------------------------+
enum ENUM_KNN_KERNEL_TYPE
{
   KNN_KERNEL_INVERSE_DISTANCE = 0, // w_i = 1 / (dist + epsilon)^2
   KNN_KERNEL_GAUSSIAN         = 1, // w_i = exp(-dist^2 / (2 * sigma^2))
   KNN_KERNEL_UNIFORM          = 2  // w_i = 1 / K
};

//+------------------------------------------------------------------+
//| Nodo de Memoria de Estado para KNN Q-Learning                    |
//+------------------------------------------------------------------+
struct SKNNStateNode
{
   double   features[];        // Vector de características del estado (Dim = D)
   double   q_values[];        // Valores Q para cada acción (Dim = NumActions)
   int      visit_count;       // Frecuencia de actualización/visitas
   ulong    last_used_step;    // Contador de paso para reemplazo LRU
   double   last_td_error;     // Último error de Diferencia Temporal (TD error)
};

//+------------------------------------------------------------------+
//| Resultado de Búsqueda de Vecinos Cercanos                       |
//+------------------------------------------------------------------+
struct SKNNQueryResult
{
   int      node_index;        // Índice en el arreglo de nodos m_nodes
   double   distance;          // Distancia Euclidiana al estado consulta
   double   weight;            // Peso asignado por el kernel
};

//+------------------------------------------------------------------+
//| CKNNQLearning: Motor de Reinforcement Learning continuo basado   |
//| en K-Nearest Neighbors y Tablas Q No Parámetricas en MQL5       |
//+------------------------------------------------------------------+
class CKNNQLearning
{
private:
   SKNNStateNode              m_nodes[];           // Base de datos de nodos de memoria
   int                        m_node_count;        // Cantidad actual de nodos almacenados
   int                        m_state_dim;         // Dimensión del espacio de características D
   int                        m_num_actions;       // Número de acciones discretas A
   int                        m_k_neighbors;       // Número de vecinos más cercanos K
   int                        m_max_capacity;      // Capacidad máxima de nodos de memoria
   ulong                      m_current_step;      // Contador global de pasos / ticks

   // Hyperparámetros de Aprendizaje
   double                     m_alpha;             // Tasa de aprendizaje (Learning rate)
   double                     m_gamma;             // Factor de descuento (Discount factor)
   double                     m_epsilon;           // Tasa de exploración inicial/actual
   double                     m_epsilon_min;       // Exploración mínima
   double                     m_epsilon_decay;     // Decaimiento de epsilon por paso
   double                     m_temperature;       // Temperatura para exploración Softmax
   double                     m_novelty_threshold; // Umbral de distancia para crear nuevo nodo
   double                     m_gaussian_sigma;    // Ancho de banda sigma para Kernel Gaussiano

   ENUM_RL_EXPLORATION_POLICY m_policy;            // Política por defecto
   ENUM_KNN_KERNEL_TYPE       m_kernel_type;       // Tipo de kernel por defecto

   // Métricas de Rendimiento
   int                        m_total_updates;     // Total de actualizaciones Bellman realizadas
   double                     m_cum_reward;        // Recompensa acumulada del episodio actual

private:
   // Método auxiliar de distancia Euclidiana
   double ComputeDistance(const double &features1[], const double &features2[]) const
   {
      double sum = 0.0;
      for(int i = 0; i < m_state_dim; i++) {
         double diff = features1[i] - features2[i];
         sum += diff * diff;
      }
      return MathSqrt(sum);
   }

   // Ordenamiento simple de resultados de vecinos (Insertion Sort por distancia ascendente)
   void SortQueryResults(SKNNQueryResult &results[], int count) const
   {
      for(int i = 1; i < count; i++) {
         SKNNQueryResult key = results[i];
         int j = i - 1;
         while(j >= 0 && results[j].distance > key.distance) {
            results[j + 1] = results[j];
            j--;
         }
         results[j + 1] = key;
      }
   }

   // Reemplazo LRU (Least Recently Used) o por baja frecuencia si la memoria se llena
   void EvictOldestNode()
   {
      if(m_node_count <= 0) return;

      int victim_idx = 0;
      ulong min_step = m_nodes[0].last_used_step;
      int min_visits = m_nodes[0].visit_count;

      // Buscar el nodo menos usado recientemente o con menos visitas
      for(int i = 1; i < m_node_count; i++) {
         if(m_nodes[i].last_used_step < min_step ||
           (m_nodes[i].last_used_step == min_step && m_nodes[i].visit_count < min_visits)) {
            min_step = m_nodes[i].last_used_step;
            min_visits = m_nodes[i].visit_count;
            victim_idx = i;
         }
      }

      // Desplazar elementos para eliminar victim_idx
      for(int i = victim_idx; i < m_node_count - 1; i++) {
         m_nodes[i] = m_nodes[i + 1];
      }
      m_node_count--;
      ArrayResize(m_nodes, m_node_count);
   }

public:
   //+------------------------------------------------------------------+
   //| Constructor & Destructor                                         |
   //+------------------------------------------------------------------+
   CKNNQLearning()
      : m_node_count(0),
        m_state_dim(0),
        m_num_actions(0),
        m_k_neighbors(5),
        m_max_capacity(2000),
        m_current_step(0),
        m_alpha(0.1),
        m_gamma(0.95),
        m_epsilon(0.1),
        m_epsilon_min(0.01),
        m_epsilon_decay(0.995),
        m_temperature(1.0),
        m_novelty_threshold(0.05),
        m_gaussian_sigma(0.2),
        m_policy(RL_POLICY_EPSILON_GREEDY),
        m_kernel_type(KNN_KERNEL_INVERSE_DISTANCE),
        m_total_updates(0),
        m_cum_reward(0.0)
   {
      ArrayResize(m_nodes, 0);
   }

   ~CKNNQLearning()
   {
      Reset();
   }

   //+------------------------------------------------------------------+
   //| Inicialización del agente KNN Q-Learning                         |
   //+------------------------------------------------------------------+
   bool Init(int state_dim, int num_actions, int k_neighbors = 5, int max_capacity = 2000)
   {
      if(state_dim <= 0 || num_actions <= 0 || k_neighbors <= 0 || max_capacity <= 0) {
         Print("[ForgeAI::CKNNQLearning] Error: Parámetros de inicialización inválidos.");
         return false;
      }
      m_state_dim = state_dim;
      m_num_actions = num_actions;
      m_k_neighbors = k_neighbors;
      m_max_capacity = max_capacity;
      Reset();
      return true;
   }

   //+------------------------------------------------------------------+
   //| Reinicio de estado y memoria                                    |
   //+------------------------------------------------------------------+
   void Reset()
   {
      m_node_count = 0;
      m_current_step = 0;
      m_total_updates = 0;
      m_cum_reward = 0.0;
      ArrayResize(m_nodes, 0);
   }

   //+------------------------------------------------------------------+
   //| Búsqueda de los K vecinos más cercanos para un estado dado       |
   //+------------------------------------------------------------------+
   int QueryKNN(const double &state[], SKNNQueryResult &results[]) const
   {
      if(m_node_count == 0 || ArraySize(state) != m_state_dim) return 0;

      int effective_k = MathMin(m_k_neighbors, m_node_count);
      SKNNQueryResult all_results[];
      ArrayResize(all_results, m_node_count);

      // Calcular distancias a todos los nodos
      for(int i = 0; i < m_node_count; i++) {
         all_results[i].node_index = i;
         all_results[i].distance = ComputeDistance(state, m_nodes[i].features);
         all_results[i].weight = 0.0;
      }

      // Ordenar por distancia ascendente
      SortQueryResults(all_results, m_node_count);

      // Extraer los K más cercanos y calcular pesos
      ArrayResize(results, effective_k);
      double weight_sum = 0.0;

      for(int i = 0; i < effective_k; i++) {
         results[i] = all_results[i];
         double dist = results[i].distance;

         if(m_kernel_type == KNN_KERNEL_INVERSE_DISTANCE) {
            results[i].weight = 1.0 / (dist * dist + 1e-6);
         }
         else if(m_kernel_type == KNN_KERNEL_GAUSSIAN) {
            double sigma2 = m_gaussian_sigma * m_gaussian_sigma;
            results[i].weight = MathExp(-(dist * dist) / (2.0 * sigma2 + 1e-6));
         }
         else { // KNN_KERNEL_UNIFORM
            results[i].weight = 1.0 / (double)effective_k;
         }

         weight_sum += results[i].weight;
      }

      // Normalizar pesos si la suma > 0
      if(weight_sum > 1e-12) {
         for(int i = 0; i < effective_k; i++) {
            results[i].weight /= weight_sum;
         }
      }

      return effective_k;
   }

   //+------------------------------------------------------------------+
   //| Obtención de Q-Values interpolados para un estado continuo       |
   //+------------------------------------------------------------------+
   bool GetQValues(const double &state[], double &out_q[]) const
   {
      if(ArraySize(state) != m_state_dim) return false;
      ArrayResize(out_q, m_num_actions);
      ArrayInitialize(out_q, 0.0);

      SKNNQueryResult results[];
      int k_found = QueryKNN(state, results);

      if(k_found == 0) return true; // Si está vacío, retorna Q=0.0 para todas las acciones

      for(int a = 0; a < m_num_actions; a++) {
         double q_interp = 0.0;
         for(int i = 0; i < k_found; i++) {
            int node_idx = results[i].node_index;
            q_interp += results[i].weight * m_nodes[node_idx].q_values[a];
         }
         out_q[a] = q_interp;
      }
      return true;
   }

   //+------------------------------------------------------------------+
   //| Selección de Acción (Exploración / Explotación)                  |
   //+------------------------------------------------------------------+
   int SelectAction(const double &state[], ENUM_RL_EXPLORATION_POLICY override_policy = (ENUM_RL_EXPLORATION_POLICY)-1)
   {
      if(m_num_actions <= 0 || ArraySize(state) != m_state_dim) return 0;

      ENUM_RL_EXPLORATION_POLICY policy = (override_policy == (ENUM_RL_EXPLORATION_POLICY)-1) ? m_policy : override_policy;
      double q_values[];
      GetQValues(state, q_values);

      // 1. Explotación codiciosa pura (ArgMax Q)
      int best_action = 0;
      double max_q = q_values[0];
      for(int a = 1; a < m_num_actions; a++) {
         if(q_values[a] > max_q) {
            max_q = q_values[a];
            best_action = a;
         }
      }

      if(policy == RL_POLICY_GREEDY) return best_action;

      // 2. Epsilon-Greedy
      if(policy == RL_POLICY_EPSILON_GREEDY) {
         double r = (double)MathRand() / 32767.0;
         if(r < m_epsilon) {
            return MathRand() % m_num_actions; // Exploración aleatoria uniformemente
         }
         return best_action;
      }

      // 3. Softmax / Boltzmann
      if(policy == RL_POLICY_SOFTMAX) {
         double probs[];
         ArrayResize(probs, m_num_actions);
         double temp = MathMax(1e-4, m_temperature);
         double exp_sum = 0.0;

         for(int a = 0; a < m_num_actions; a++) {
            // Restar max_q para estabilidad numérica de exp
            probs[a] = MathExp((q_values[a] - max_q) / temp);
            exp_sum += probs[a];
         }

         if(exp_sum > 0.0) {
            double rnd = (double)MathRand() / 32767.0;
            double cum = 0.0;
            for(int a = 0; a < m_num_actions; a++) {
               cum += (probs[a] / exp_sum);
               if(rnd <= cum) return a;
            }
         }
         return best_action;
      }

      return best_action;
   }

   //+------------------------------------------------------------------+
   //| Agregar un nuevo Nodo Prototipo de Estado                        |
   //+------------------------------------------------------------------+
   int AddStateNode(const double &state[], const double &init_q_values[])
   {
      if(m_node_count >= m_max_capacity) {
         EvictOldestNode();
      }

      int new_idx = m_node_count;
      m_node_count++;
      ArrayResize(m_nodes, m_node_count);

      ArrayResize(m_nodes[new_idx].features, m_state_dim);
      ArrayCopy(m_nodes[new_idx].features, state);

      ArrayResize(m_nodes[new_idx].q_values, m_num_actions);
      if(ArraySize(init_q_values) == m_num_actions) {
         ArrayCopy(m_nodes[new_idx].q_values, init_q_values);
      } else {
         ArrayInitialize(m_nodes[new_idx].q_values, 0.0);
      }

      m_nodes[new_idx].visit_count = 1;
      m_nodes[new_idx].last_used_step = m_current_step;
      m_nodes[new_idx].last_td_error = 0.0;

      return new_idx;
   }

   //+------------------------------------------------------------------+
   //| Actualización de Bellman TD para KNN Q-Learning                  |
   //+------------------------------------------------------------------+
   double Update(const double &state[], int action, double reward, const double &next_state[], bool is_terminal = false)
   {
      if(ArraySize(state) != m_state_dim || ArraySize(next_state) != m_state_dim) return 0.0;
      if(action < 0 || action >= m_num_actions) return 0.0;

      m_current_step++;
      m_cum_reward += reward;

      // 1. Calcular el valor max_a' Q(next_state, a')
      double next_q[];
      GetQValues(next_state, next_q);
      double max_next_q = next_q[0];
      for(int a = 1; a < m_num_actions; a++) {
         if(next_q[a] > max_next_q) max_next_q = next_q[a];
      }

      // Target Q = reward + (1 - terminal) * gamma * max Q(s', a')
      double target_q = reward + (is_terminal ? 0.0 : (m_gamma * max_next_q));

      // 2. Consultar vecinos más cercanos de state
      SKNNQueryResult results[];
      int k_found = QueryKNN(state, results);

      // Si la memoria está vacía o el estado es "novedoso" (distancia > umbral), crear prototipo
      bool create_new_node = false;
      if(k_found == 0) {
         create_new_node = true;
      }
      else if(results[0].distance > m_novelty_threshold && m_node_count < m_max_capacity) {
         create_new_node = true;
      }

      if(create_new_node) {
         double init_q[];
         ArrayResize(init_q, m_num_actions);
         ArrayInitialize(init_q, 0.0);
         init_q[action] = target_q;

         int new_idx = AddStateNode(state, init_q);

         // Volver a consultar vecinos tras agregar el nodo
         k_found = QueryKNN(state, results);
      }

      // 3. Obtener el valor Q(state, action) interpolado actual
      double current_q[];
      GetQValues(state, current_q);
      double td_error = target_q - current_q[action];

      // 4. Actualizar los valores Q de los K vecinos según sus pesos kernel
      for(int i = 0; i < k_found; i++) {
         int node_idx = results[i].node_index;
         double w = results[i].weight;

         m_nodes[node_idx].q_values[action] += m_alpha * w * td_error;
         m_nodes[node_idx].visit_count++;
         m_nodes[node_idx].last_used_step = m_current_step;
         m_nodes[node_idx].last_td_error = td_error;
      }

      m_total_updates++;

      // 5. Decaimiento de Epsilon
      if(m_epsilon > m_epsilon_min) {
         m_epsilon = MathMax(m_epsilon_min, m_epsilon * m_epsilon_decay);
      }

      return td_error;
   }

   //+------------------------------------------------------------------+
   //| Persistencia: Guardar Tabla Q en Archivo Binario                |
   //+------------------------------------------------------------------+
   bool Save(string filename) const
   {
      int handle = FileOpen(filename, FILE_WRITE | FILE_BIN);
      if(handle == INVALID_HANDLE) {
         Print("[ForgeAI::CKNNQLearning] Error al abrir archivo para guardar: ", filename);
         return false;
      }

      // Encabezado de la estructura
      FileWriteInteger(handle, 0x46414951); // Magic Header 'FAIQ'
      FileWriteInteger(handle, 100);        // Versión 1.00
      FileWriteInteger(handle, m_state_dim);
      FileWriteInteger(handle, m_num_actions);
      FileWriteInteger(handle, m_node_count);
      FileWriteDouble(handle, m_epsilon);

      // Escribir cada nodo
      for(int i = 0; i < m_node_count; i++) {
         FileWriteArray(handle, m_nodes[i].features, 0, m_state_dim);
         FileWriteArray(handle, m_nodes[i].q_values, 0, m_num_actions);
         FileWriteInteger(handle, m_nodes[i].visit_count);
         FileWriteLong(handle, (long)m_nodes[i].last_used_step);
         FileWriteDouble(handle, m_nodes[i].last_td_error);
      }

      FileClose(handle);
      PrintFormat("[ForgeAI::CKNNQLearning] Memoria guardada exitosamente: %s (%d nodos).", filename, m_node_count);
      return true;
   }

   //+------------------------------------------------------------------+
   //| Persistencia: Cargar Tabla Q desde Archivo Binario              |
   //+------------------------------------------------------------------+
   bool Load(string filename)
   {
      int handle = FileOpen(filename, FILE_READ | FILE_BIN);
      if(handle == INVALID_HANDLE) {
         Print("[ForgeAI::CKNNQLearning] Advertencia: No se pudo abrir archivo para cargar: ", filename);
         return false;
      }

      int magic = FileReadInteger(handle);
      if(magic != 0x46414951) {
         Print("[ForgeAI::CKNNQLearning] Error: Formato de archivo KNN Q-Table no válido.");
         FileClose(handle);
         return false;
      }

      int ver = FileReadInteger(handle);
      int file_dim = FileReadInteger(handle);
      int file_act = FileReadInteger(handle);

      if(file_dim != m_state_dim || file_act != m_num_actions) {
         PrintFormat("[ForgeAI::CKNNQLearning] Error: Dimensión incompatible (Archivo D=%d A=%d, Actual D=%d A=%d).",
                     file_dim, file_act, m_state_dim, m_num_actions);
         FileClose(handle);
         return false;
      }

      int saved_nodes = FileReadInteger(handle);
      m_epsilon = FileReadDouble(handle);

      Reset();
      m_node_count = saved_nodes;
      ArrayResize(m_nodes, m_node_count);

      for(int i = 0; i < m_node_count; i++) {
         ArrayResize(m_nodes[i].features, m_state_dim);
         FileReadArray(handle, m_nodes[i].features, 0, m_state_dim);

         ArrayResize(m_nodes[i].q_values, m_num_actions);
         FileReadArray(handle, m_nodes[i].q_values, 0, m_num_actions);

         m_nodes[i].visit_count = FileReadInteger(handle);
         m_nodes[i].last_used_step = (ulong)FileReadLong(handle);
         m_nodes[i].last_td_error = FileReadDouble(handle);
      }

      FileClose(handle);
      PrintFormat("[ForgeAI::CKNNQLearning] Memoria cargada exitosamente desde: %s (%d nodos).", filename, m_node_count);
      return true;
   }

   //+------------------------------------------------------------------+
   //| Getters & Setters para Hiperparámetros                           |
   //+------------------------------------------------------------------+
   void SetAlpha(double alpha)               { m_alpha = MathMax(1e-5, alpha); }
   double GetAlpha() const                   { return m_alpha; }

   void SetGamma(double gamma)               { m_gamma = MathMax(0.0, MathMin(1.0, gamma)); }
   double GetGamma() const                   { return m_gamma; }

   void SetEpsilon(double eps)               { m_epsilon = MathMax(0.0, MathMin(1.0, eps)); }
   double GetEpsilon() const                 { return m_epsilon; }

   void SetEpsilonMin(double eps_min)        { m_epsilon_min = MathMax(0.0, eps_min); }
   double GetEpsilonMin() const              { return m_epsilon_min; }

   void SetEpsilonDecay(double decay)        { m_epsilon_decay = MathMax(0.0, MathMin(1.0, decay)); }
   double GetEpsilonDecay() const            { return m_epsilon_decay; }

   void SetTemperature(double temp)          { m_temperature = MathMax(1e-4, temp); }
   double GetTemperature() const             { return m_temperature; }

   void SetNoveltyThreshold(double thresh)   { m_novelty_threshold = MathMax(0.0, thresh); }
   double GetNoveltyThreshold() const        { return m_novelty_threshold; }

   void SetKernelType(ENUM_KNN_KERNEL_TYPE k) { m_kernel_type = k; }
   ENUM_KNN_KERNEL_TYPE GetKernelType() const { return m_kernel_type; }

   void SetPolicy(ENUM_RL_EXPLORATION_POLICY p) { m_policy = p; }
   ENUM_RL_EXPLORATION_POLICY GetPolicy() const { return m_policy; }

   int GetNodeCount() const                  { return m_node_count; }
   int GetStateDim() const                   { return m_state_dim; }
   int GetNumActions() const                 { return m_num_actions; }
   int GetTotalUpdates() const               { return m_total_updates; }
   double GetCumulativeReward() const        { return m_cum_reward; }
};

#endif // FORGEAI_KNNQLEARNING_MQH
