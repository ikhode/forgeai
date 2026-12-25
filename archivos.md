# Catálogo Oficial de Archivos de ForgeAI (v0.9.0-rc1)

Documentación exhaustiva de la estructura de archivos, módulos y clases reales que forman parte del framework de Deep Learning **ForgeAI** para MetaTrader 5 (MQL5).

---

## 📁 Directorio Raíz (`MQL5/Include/ForgeAI/`)

| Archivo | Descripción | Clases / Componentes Clave |
|---|---|---|
| `ForgeAI.mqh` | Inclusión maestra del framework | Carga todos los módulos (core, layers, models, optimizers, losses, metrics, callbacks, validation, utils, inference, feedback) |
| `README.md` | Guía principal del repositorio | Resumen del framework, tabla de componentes, capacidades de la capa kernel y el último registro de auditoría publicado por el autor (644 comprobaciones, no reproducido en el repo) |
| `CHANGELOG.md` | Historial de versiones y cambios | Registro de actualizaciones de 0.1.0 a 0.9.0-rc1 |
| `AUDIT_REPORT.md` | Informe detallado de verificación | Registros de ejecución fechados de las suites (ver el informe para cada fecha; apéndice histórico v0.6.1) |
| `CONTRIBUTING.md` | Guía de contribución | Normas para desarrolladores |
| `LICENSE` | Licencia del proyecto | GNU AGPL-3.0-only (ver también `LICENSE-COMMERCIAL.md`) |
| `archivos.md` | Catálogo de archivos y API real | Este documento descriptivo |

---

## 🛠️ 1. Módulo Core (`core/`)

| Archivo | Descripción | Funcionalidades / Clases |
|---|---|---|
| `Activations.mqh` | Funciones de activación matriciales | `AF_NONE`, `AF_LINEAR`, `AF_RELU`, `AF_SIGMOID`, `AF_TANH`, `AF_LEAKY_RELU`, `AF_ELU`, `AF_SELU`, `AF_SWISH`, `AF_SOFTMAX` |
| `Initializers.mqh` | Inicialización de pesos | `INIT_GLOROT_UNIFORM`, `INIT_GLOROT_NORMAL`, `INIT_HE_UNIFORM`, `INIT_HE_NORMAL`, `INIT_XAVIER`, `INIT_ZERO`, `INIT_ONES`, `INIT_UNIFORM`, `INIT_GAUSSIAN` |
| `MathOps.mqh` | Operaciones matemáticas seguras | `ContainNonFinite`, `ClipVector`, `ClipMatrix`, derivadas numéricas |
| `Kernel.mqh` | **Capa 0 (v0.8.0)**: contratos transversales sin dependencias del framework | `CForgeAIDiagnostics` (niveles, throttle por código, historial circular, contadores), `SForgeAIIdentity` (`Key()`, `Seed()` FNV-1a, `TimeframeName()`), `ForgeAI_BuildArtifactName`, `ForgeAI_ApplySeed`, `ForgeAI_SameSpace`, `SForgeAICheck`/`ForgeAI_Check`, `ForgeAI_InRange`, `ForgeAI_Finite`, `ForgeAI_SanitizeToken`, y la API de plugins: `IForgeAIPlugin`, `IForgeAIFeatureProvider`, `SForgeAIPluginContext`, `CForgeAIPluginRegistry` |
| `MatrixOps.mqh` | Utilidades matriciales | Multiplicación, transposición y ajustes matriciales en MQL5 |
| `Tensor.mqh` | Envoltorio de tensores | Clase `CTensor` para soporte de dimensiones matriciales |
| `Serialization.mqh` | Persistencia binaria v2 | `SaveMatrixV2`, `LoadMatrixV2`, `SaveVectorV2`, `LoadVectorV2` |
| `SecureIO.mqh` | Persistencia binaria v3 autenticada (keystream SHA-256 + etiqueta; no es AES) | `SaveWeightsSecure`, `LoadWeightsSecure` con verificación de etiqueta |
| `AutoDiff.mqh` | Autodiferenciación basada en nodos | `CGraphNode`, `CVarNode`, `CAddNode`, `CMulNode` |

---

## 🧱 2. Módulo de Capas (`layers/`)

| Archivo | Clase Principal | Parámetros del Constructor / Descripción |
|---|---|---|
| `BaseLayer.mqh` | `CBaseLayer` | Clase base abstracta (`Forward`, `Backward`, `Build`, `Save`, `Load`, `OutputSize`, `Signature`) |
| `DenseLayer.mqh` | `CDenseLayer` | `CDenseLayer(int units, ENUM_ACTIVATION act=AF_RELU, ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="dense")` |
| `DropoutLayer.mqh` | `CDropoutLayer` | `CDropoutLayer(double rate=0.2, string name="dropout")` |
| `SoftmaxLayer.mqh` | `CSoftmaxLayer` | `CSoftmaxLayer(string name="softmax")` — Matriz Jacobiana exacta $dL/dz_i = y_i(g_i - \sum g_j y_j)$ |
| `LSTMLayer.mqh` | `CLSTMLayer` | `CLSTMLayer(int units, int timesteps=0, int features=0, bool returnSequences=false, ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="lstm")` — Recurrente con BPTT completo |
| `GRULayer.mqh` | `CGRULayer` | `CGRULayer(int units, int timesteps=0, int features=0, bool returnSequences=false, ENUM_INITIALIZER init=INIT_GLOROT_UNIFORM, string name="gru")` — Recurrente con BPTT completo y puertas reset/update |
| `Conv1DLayer.mqh` | `CConv1DLayer`<br/>`CMaxPool1DLayer` | `CConv1DLayer(int filters, int kernelSize, int stride=1, bool samePadding=false, ENUM_ACTIVATION act=AF_RELU)`<br/>`CMaxPool1DLayer(int poolSize=2, int stride=0)` — Convolución y max pooling temporal 1D |
| `Conv2DLayer.mqh` | `CConv2DLayer` | `CConv2DLayer(int filters, int kernelSize=3, int stride=1, bool samePadding=true, ENUM_ACTIVATION act=AF_RELU, int inChannels=1, int inHeight=0, int inWidth=0)` — Convolucion 2D nativa para vision |
| `MaxPool2DLayer.mqh` | `CMaxPool2DLayer` | `CMaxPool2DLayer(int poolSize=2, int stride=2, int inChannels=1, int inHeight=0, int inWidth=0)` — Max pooling 2D con gradiente por indice |
| `FlattenLayer.mqh` | `CFlattenLayer` | `CFlattenLayer(int inChannels=0, int inHeight=0, int inWidth=0)` — Transicion 2D/3D a vector 1D |
| `ChartImageExtractor.mqh` | `CChartImageExtractor` | `Extract(long chart_id, int outH, int outW, vector &out)` — Captura del grafico a tensor RGB [0,1] |
| `LayerNorm.mqh` | `CLayerNorm` | `CLayerNorm(double eps=1e-5, string name="layernorm")` — Normalización por atributos con `gamma`/`beta` entrenables |
| `AttentionLayer.mqh` | `CAttentionLayer` | `CAttentionLayer(string name="attention")` — Self-attention 1D con producto escalar escalado (`W_Q`, `W_K`, `W_V`, `W_O`). Opera sobre un vector plano de `m_size` valores; `Build(inputSize)` fija la dimensión |
| `Bidirectional.mqh` | `CBidirectionalLSTM`, `CBidirectionalGRU` | Envoltorio sobre dos `CLSTMLayer` / `CGRULayer` independientes. Constructor: `(int units, int timesteps=0, int features=0, bool returnSequences=false, ENUM_INITIALIZER init, string name)`. Salida `2H` (concatenación de últimos estados) o `T*2H` con `returnSequences`. Serializa en orden forward→backward |

---

## 🏛️ 3. Módulo de Modelos (`models/`)

| Archivo | Clase Principal | Métodos Clave |
|---|---|---|
| `Sequential.mqh` | `CSequential` | `Add()`, `Compile()`, `Build()`, `Fit()`, `Predict()`, `EvaluateLoss()`, `EvaluateMetric()`, `SetTemporalSplit()`, `SaveToFile()`, `LoadFromFile()` |
| `Model.mqh` | `CModel` | Modelo Funcional DAG: `AddLayer()`, `SetInputNodes()`, `SetOutputNodes()`, `Compile()`, `Build()`, `Forward()`, `Backward()`, `SaveWeights()`, `LoadWeights()` |

---

## ⚡ 4. Módulo de Optimizadores (`optimizers/`)

| Archivo | Clase Principal | Parámetros del Constructor |
|---|---|---|
| `BaseOptimizer.mqh` | `CBaseOptimizer` | Clase base abstracta para optimizadores |
| `SGD.mqh` | `CSGD` | `CSGD(double lr=0.01, double momentum=0.0)` |
| `Adam.mqh` | `CAdam` | `CAdam(double lr=0.001, double beta1=0.9, double beta2=0.999, double epsilon=1e-8)` |
| `AdamW.mqh` | `CAdamW` | `CAdamW(double lr=0.001, double weightDecay=0.01, double beta1=0.9, double beta2=0.999, double epsilon=1e-8)` |
| `RMSProp.mqh` | `CRMSProp` | `CRMSProp(double lr=0.001, double rho=0.9, double epsilon=1e-8)` |
| `Schedulers.mqh` | `CCosineAnnealingLR`<br/>`CReduceLROnPlateau`<br/>`CStepLR` | Planificadores de tasa de aprendizaje (coseno, meseta y escalones) aplicables desde `CSequential::SetLearningRate()` |

---

## 📉 5. Módulo de Funciones de Pérdida (`losses/`)

| Archivo | Clase Principal | Descripción |
|---|---|---|
| `BaseLoss.mqh` | `CBaseLoss` | Clase base abstracta de pérdida |
| `MSE.mqh` | `CMSE` | Mean Squared Error (Error Cuadrático Medio) |
| `MAE.mqh` | `CMAE` | Mean Absolute Error (Error Absoluto Medio) |
| `BinaryCrossEntropy.mqh` | `CBinaryCrossEntropy` | Entropía Cruzada Binaria para clasificación de 2 clases |
| `CategoricalCrossEntropy.mqh` | `CCategoricalCrossEntropy` | Entropía Cruzada Categórica para clasificación multiclase (BUY / SELL / HOLD) |

---

## 📊 6. Módulo de Métricas (`metrics/`)

| Archivo | Clase Principal | Descripción |
|---|---|---|
| `BaseMetric.mqh` | `CBaseMetric` | Clase base abstracta de métricas |
| `Accuracy.mqh` | `CAccuracy` | Precisión binaria con umbral 0.5 |
| `CategoricalAccuracy.mqh` | `CCategoricalAccuracy` | Precisión categórica basada en argmax |
| `RSquared.mqh` | `CRSquared` | Coeficiente de determinación R² para regresión |
| `FinancialMetrics.mqh` | `CSharpeRatio`<br/>`CSortinoRatio`<br/>`CMaxDrawdown`<br/>`CProfitFactor`<br/>`CExpectancy`<br/>`CRecoveryFactor` | Métricas cuantitativas de la curva de resultados (Sharpe, Sortino, drawdown máximo, factor de beneficio, esperanza matemática, factor de recuperación) |

---

## ⏱️ 7. Módulo de Callbacks (`callbacks/`)

| Archivo | Clase Principal | Descripción |
|---|---|---|
| `BaseCallback.mqh` | `CBaseCallback` | Clase base para callbacks de entrenamiento |
| `EarlyStopping.mqh` | `CEarlyStopping` | `CEarlyStopping(int patience=5, double minDelta=0.0001)` — Parada temprana por estancamiento |
| `ModelCheckpoint.mqh` | `CModelCheckpoint` | `CModelCheckpoint(string filepath, bool saveBestOnly=true)` — Guardado de los mejores pesos |

---

## 🚀 8. Inferencia Nativa (`inference/`)

| Archivo | Clase Principal | Descripción |
|---|---|---|
| `InferenceEngine.mqh` | `CInferenceEngine` | Motor congelado para `OnTick()`: `Freeze(CSequential *model)` valida formas una vez y pre-dimensiona la salida; `PredictFast`, `PredictFastVector`, `IsFrozen`, `InputSize`. Ruta *allocation-light* (las capas pueden redimensionar su scratch interno). Latencia por arquitectura en `docs/benchmarks.md` — Dense ≈1.2 µs, LSTM/GRU ≈10.9/11.3 µs, Conv1D ≈3.2 µs, atención ≈2.3 µs, BiLSTM/BiGRU ≈21.8/22.4 µs (rango de tres ejecuciones) |

---

## 🔄 9. Feedback & Aprendizaje Online (`feedback/`)

| Archivo | Clase Principal | Descripción |
|---|---|---|
| `ReplayBuffer.mqh` | `CReplayBuffer` | Búfer de experiencia estratificado para aprendizaje online y refuerzo |
| `AutoFeedback.mqh` | `CAutoFeedback` | Retroalimentación adaptativa tras el cierre de operaciones sin colapso del modelo. `RegisterTrade()` valida modelo construido, `features.Size() == InputSize()` y `entryProb` en `[0,1]`; `GetPnLHistory(vector&)` alimenta criterios de riesgo (Sharpe/Sortino/drawdown); replay mixto (`GetMixedReplayMatrices`) con anclas |
| `ChampionChallenger.mqh` | `CChampionChallenger` | **v2 (0.8.0)**: `Init()` reanuda el Champion persistido (rollback real) e `InitOverride()` reproduce el comportamiento v1; cargas verificadas (`RestoreChampion`/`RestoreChallenger`/`Save*`), `RollbackToChampion()`, presencia explícita de métricas, criterios `PROMOTE_BY_LOSS`, `PROMOTE_BY_ACCURACY`/`PROMOTE_BY_WINRATE` (exactitud del modelo sobre el holdout vía `ModelAccuracy()`) y `PROMOTE_BY_SHARPE`; `BindDiagnostics()` y `Summary()` |

---

## 🧰 10. Utilidades y Preprocesamiento (`utils/`)

| Archivo | Clases / Funciones | Descripción |
|---|---|---|
| `Normalizer.mqh` | `CMinMaxNormalizer`<br/>`CZScoreNormalizer`<br/>`COutOfSampleScaler` | Normalización MinMax, estandarización Z-Score y escalado fuera de muestra |
| `DataPipeline.mqh` | `CDataPipeline` | Procesamiento de datos y creación de ventanas de secuencias temporales `CreateWindows` |
| `DataUtils.mqh` | `CDataUtils` | `ShuffleIndices`, `TrainValSplit`, conversiones matriz/vector |
| `DatabaseManager.mqh` | `CDatabaseManager` | Integración con bases de datos SQLite nativas de MT5 para almacenamiento de indicadores y ticks |

---

## 🔬 11. Validación y Selección de Atributos (`validation/`)

| Archivo | Clase Principal | Descripción |
|---|---|---|
| `PurgedCV.mqh` | `CPurgedKFold` | Validador cruzado con ventanas de purga y embargo para series temporales financieras (evita el sesgo de anticipación) |
| `FeatureImportance.mqh` | `CFeatureImportance` | Evaluación de importancia de atributos por permutación |
| `WalkForwardEngine.mqh` | `CWalkForwardEngine` | Ventanas fuera de muestra encadenadas (deslizantes y expansivas) para validación walk-forward sin fuga temporal |

---

## 💡 Realidad Técnica del Framework (Sin Falsedades)

- **100% Nativo en MQL5**: No requiere instalaciones de Python, ni runtime ONNX, ni servidores DLL externos.
- **Sin Aceleración GPU / OpenCL**: la versión actual v0.9.0-rc1 ejecuta todo en CPU utilizando las funciones matriciales optimizadas de MetaTrader 5 (la aceleración OpenCL sigue en el roadmap, sin fecha).
- **Enfoque en Series Temporales 1D**: No contiene capas de visión por computador 2D (Conv2D). Soporta Densas, LSTM, GRU, Conv1D, MaxPool1D, LayerNorm, self-attention 1D y grafos DAG.

---

## 🧪 12. Suites de Auditoría y Benchmark (`MQL5/Scripts/ForgeAI_Audit/`)

| Archivo | Comprobaciones | Cobertura |
|---|---|---|
| `Audit01_Core.mq5` | 70 | Numéricos, activaciones, pérdidas, gradientes y optimizadores |
| `Audit02_Models.mq5` | 45 | XOR, OLS, sin(x), two-moons, one-vs-rest, autoencoder, callbacks |
| `Audit03_Prod.mq5` | 90 | Persistencia, cifrado, `CInferenceEngine`, replay buffer, purged CV |
| `Audit04_External.mq5` | 21 | Referencias externas (ecuaciones normales, IRLS/Newton, backprop a mano) |
| `Audit05_Recurrent.mq5` | 9 | Gradientes LSTM/GRU contra diferencias finitas, aprendizaje de secuencias (LSTM y GRU), persistencia |
| `Audit06_ConvAndFunctional.mq5` | 8 | Conv1D, MaxPool1D y forward/backward del grafo DAG |
| `Audit07_FinancialML.mq5` | 14 | Métricas financieras, walk-forward y champion/challenger |
| `Audit08_v060.mq5` | 14 | LayerNorm, self-attention, schedulers, clipping y pesos de clase |
| `Audit09_Bidirectional.mq5` | 23 | BiLSTM/BiGRU: formas `2H`/`T*2H`, gradientes de ambas direcciones, `dInput`, persistencia |
| `Bench_Inference.mq5` | 15 | Latencia por arquitectura (µs/llamada), throughput y entrenamiento |
| `AuditHarness.mqh` | — | Arnés xUnit compartido (`AuditBegin/AuditCheck/AuditEnd`) |

> Todas las suites escriben en `MQL5/Files/ForgeAI_Audit_Log.txt` y usan
> `#property version "1.00"` (la forma `xxx.yyy` que exige el Market); la versión
> semántica de la librería vive en `README.md` y `CHANGELOG.md`.
>
> `Include/ForgeAI/tests/TestKernel.mq5` cubre los contratos introducidos en
> 0.8.0: identidad/semillas y nombres de artefacto, throttle del bus de
> diagnóstico, registro/attach/detach de plugins, ChampionChallenger v2 (incluido
> el rechazo de un holdout inválido) y el optimizador endurecido. Compila en
> 0 errores / 0 advertencias.
>
> `TestFeedback.mq5` recorre el ciclo que el smoke test no puede cubrir: el
> Champion se persiste, los pesos vivos se mueven, una instancia **nueva** del
> modelo debe reanudar el Champion guardado (predicciones idénticas bit a bit),
> `InitOverride()` lo sustituye, un holdout inválido se rechaza sin contar como
> evaluación y `RollbackToChampion()` restaura el fichero. Cubre además
> `CAutoFeedback::RegisterTrade` (features desalineadas, probabilidad fuera de
> `[0,1]`), idempotencia por ticket y `GetPnLHistory`.
>
> `examples/PluginFeatureDemo.mq5` es el consumidor de referencia de la API de
> plugins: un `IForgeAIFeatureProvider` con estado propio, registro duplicado
> rechazado, `AttachAll` con un contexto real, validación de
> `baseFeatures + FeatureCount()` contra `CSequential::InputSize()` y `DetachAll`
> ordenado. Es un script y no opera. El contrato está en `docs/plugins.md`.
>
> `tools/ci/check_version.py` es la puerta de versión (Stage 0 de
> `run_audits.ps1`): compara `ForgeAI.mqh` con el badge del README, el encabezado
> más reciente del CHANGELOG, `SECURITY.md` y la constante del servidor MCP.

## ⚙️ 13. Integración Continua (`tools/ci/` y `.github/`)

| Archivo | Función |
|---|---|
| `tools/ci/run_audits.ps1` | Compila todos los programas con `metaeditor64.exe /compile` y falla si alguno no da `0 errors, 0 warnings`; opcionalmente ejecuta cada suite vía `[StartUp] Script=` y lee el resumen del arnés. Escribe `artifacts/ci/summary.json` |
| `.github/workflows/forgeai-ci.yml` | Job estático (Python + `schemas/fss_schema.json` + docs) y compile gate en Windows cuando existe la variable `METAEDITOR_PATH` |
| `docs/ci.md` | Uso local, artefactos y limitación de instancia única de `terminal64.exe` |
