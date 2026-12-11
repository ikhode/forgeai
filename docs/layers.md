# Capas (Layers) en ForgeAI (v0.9.0-rc1)

ForgeAI ofrece capas neuronales nativas en MQL5 para construir arquitecturas secuenciales y grafos funcionales DAG.

## 1. CDenseLayer (Capa Completamente Conectada)
La capa Densa conecta cada neurona de entrada con cada neurona de salida.

```mql5
CDenseLayer(int units, ENUM_ACTIVATION act=AF_RELU, ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="dense")
```

### Funciones de Activación Soportadas (`ENUM_ACTIVATION`):
- `AF_NONE` / `AF_LINEAR`: Sin activación (salida lineal).
- `AF_RELU`: Rectified Linear Unit.
- `AF_SIGMOID`: Sigmoide.
- `AF_TANH`: Tangente Hiperbólica.
- `AF_LEAKY_RELU`: Leaky ReLU.
- `AF_ELU`: Exponential Linear Unit.
- `AF_SELU`: Scaled ELU.
- `AF_SWISH`: Swish.
- `AF_SOFTMAX`: Softmax elemental.

---

## 2. CDropoutLayer (Regularización)
Desactiva aleatoriamente una fracción de conexiones durante el entrenamiento para evitar el sobreajuste.

```mql5
CDropoutLayer(double rate=0.2, string name="dropout")
```

---

## 3. CSoftmaxLayer (Cabezal de Salida Multiclase)
Calcula la distribución de probabilidad multiclase con la matriz Jacobiana exacta para la retropropagación.

```mql5
CSoftmaxLayer(string name="softmax")
```

---

## 4. CLSTMLayer (Memoria Recurrente LSTM)
Procesa secuencias de datos financieros de dimensión $[T \times F]$ con Backpropagation Through Time (BPTT).

```mql5
CLSTMLayer(int units, int timesteps=0, int features=0, bool returnSequences=false, ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="lstm")
```

---

## 5. CGRULayer (Unidad Recurrente con Puertas)
Variante recurrente compacta con puertas de reinicio (reset) y actualización (update) con BPTT completo.

```mql5
CGRULayer(int units, int timesteps=0, int features=0, bool returnSequences=false, ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="gru")
```

---

## 6. CConv1DLayer & CMaxPool1DLayer (Convolución Temporal 1D)
Extrae patrones locales mediante filtro de ventana deslizante sobre series temporales 1D.

```mql5
CConv1DLayer(int filters, int kernelSize, int stride=1, bool samePadding=false, ENUM_ACTIVATION act=AF_RELU, int inSeqLen=0, int inFeatures=0, ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="conv1d")

CMaxPool1DLayer(int poolSize=2, int stride=0, int inSeqLen=0, int inFeatures=0, string name="maxpool1d")
```

---

## 7. CBidirectionalLSTM & CBidirectionalGRU (Recurrentes Bidireccionales)
Envoltorio sobre dos capas recurrentes independientes: una recorre la secuencia en orden temporal y la otra en orden inverso. La salida concatena ambas direcciones y el gradiente de entrada suma las dos contribuciones. La matemática de puertas y el BPTT son los de `CLSTMLayer`/`CGRULayer`; el envoltorio solo invierte y recompone el eje temporal.

```mql5
CBidirectionalLSTM(int units, int timesteps=0, int features=0, bool returnSequences=false, ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="bilstm")
CBidirectionalGRU(int units, int timesteps=0, int features=0, bool returnSequences=false, ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="bigru")
```

- `OutputSize()`: `2 * units` con `returnSequences=false`; `timesteps * 2 * units` con `returnSequences=true` (layout por paso: `[forward_t | backward_t]`).
- Cada dirección tiene sus propios pesos, momentos del optimizador y estado de serialización (orden forward → backward).
- Coste: dos pasadas recurrentes completas por llamada. Verificado en `Audit09_Bidirectional` (23/23).

---

## 8. CLayerNorm & CAttentionLayer (Normalización y Auto-Atención 1D)
`CLayerNorm` normaliza a través de las características para estabilizar el gradiente en arquitecturas profundas y recurrentes. `CAttentionLayer` implementa Auto-Atención Temporal 1D con proyecciones Query, Key, Value escaladas por Softmax.

```mql5
CLayerNorm(int size=0, double eps=1e-5, string name="layernorm")
CAttentionLayer(int size=0, ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="attention")
```

---

## Ejemplo de Ensamblado de Capas
```mql5
CSequential model;
model.Add(new CLSTMLayer(16, 10, 4, false, INIT_GLOROT_UNIFORM, "lstm1"));
model.Add(new CDenseLayer(16, AF_RELU, INIT_GLOROT_UNIFORM, "dense1"));
model.Add(new CDenseLayer(3,  AF_LINEAR, INIT_GLOROT_UNIFORM, "logits"));
model.Add(new CSoftmaxLayer("softmax_head"));
```
