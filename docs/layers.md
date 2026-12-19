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
CLayerNorm(double eps=1e-5, string name="layernorm")
CAttentionLayer(string name="attention")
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

---

## 9. Vision 2D nativa: CConv2DLayer, CMaxPool2DLayer, CFlattenLayer y CChartImageExtractor

Capas para clasificar imagenes/patrones visuales dentro de MQL5 puro. El tensor viaja como
`vector` con layout **canal-mayor** `[C][H][W]`, el mismo orden que produce el extractor.

```mql5
CConv2DLayer(int filters, int kernelSize=3, int stride=1, bool samePadding=true,
             ENUM_ACTIVATION act=AF_RELU, int inChannels=1, int inHeight=0, int inWidth=0,
             ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="conv2d")

CMaxPool2DLayer(int poolSize=2, int stride=2, int inChannels=1, int inHeight=0, int inWidth=0,
                string name="maxpool2d")

CFlattenLayer(int inChannels=0, int inHeight=0, int inWidth=0, string name="flatten")

// Extractor: ChartScreenShot -> BMP -> vector RGB normalizado [0,1]
static bool CChartImageExtractor::Extract(long chart_id, int outH, int outW, vector &out,
                                          string tmpFile="forgeai_chart_tmp.bmp")
```

- `CConv2DLayer`: padding SAME/VALID, `OutputSize() = filters * outH * outW`, gradientes
  exactos de `dW`, `db` y `dX` (Audit13 los compara con diferencias finitas, `relErr = 0`).
- `CMaxPool2DLayer`: enrutamiento del gradiente por `argMax` (una sola ruta por ventana).
- `CFlattenLayer`: transicion 2D/3D -> 1D; reenvia el gradiente sin cambios.
- `CChartImageExtractor`: decodifica BMP 24/32 bpp en memoria (filas bottom-up o top-down).
  No usa `ResourceReadImage`, que solo lee recursos creados con `ResourceCreate()` o
  incrustados con `#resource`. Una captura por vela, nunca por tick.

```mql5
CSequential cnn;
cnn.Add(new CConv2DLayer(8, 3, 1, true, AF_RELU, 3, 32, 32, INIT_HE_UNIFORM, "conv1"));
cnn.Add(new CMaxPool2DLayer(2, 2, 8, 32, 32, "pool1"));
cnn.Add(new CFlattenLayer(8, 16, 16, "flat"));
cnn.Add(new CDenseLayer(3, AF_LINEAR, INIT_GLOROT_UNIFORM, "head"));
cnn.Add(new CSoftmaxLayer("softmax"));
cnn.Compile(new CAdam(0.001), new CCategoricalCrossEntropy(), new CCategoricalAccuracy());
cnn.Build(3 * 32 * 32);
```

`SAME` sigue la convencion de TensorFlow: `out = ceil(in / stride)` y el relleno total
`(out-1)*stride + k - in` se reparte con `pad_before = pad_total / 2` (el resto se omite al
final). Funciona con kernels pares e impares; con kernel impar y stride 1 coincide con el
centrado simetrico clasico.
