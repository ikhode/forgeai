# Catálogo de Archivos de ForgeAI (v0.9.0-rc1)

Mapa de módulos y orden de inclusión de la librería **ForgeAI** para MetaTrader 5 (MQL5).

> **Fuente canónica:** el catálogo clase por clase, con firmas de constructor y
> notas de API, es [`../archivos.md`](../archivos.md). Este documento existe para
> responder dos preguntas que el otro no responde: *qué carpeta pertenece a la
> librería* y *en qué orden se incluye*. Si ambos documentos discrepan, gana el
> código en `MQL5/Include/ForgeAI/`, luego `../archivos.md`, y el desajuste se
> corrige en el mismo commit.

La versión semántica tiene una única fuente de verdad: `ForgeAI.mqh`
(`FORGEAI_VERSION_STRING`, `FORGEAI_CAPABILITIES`). Todo lo demás —README,
CHANGELOG, MCP— debe coincidir con ese define.

---

## Orden de inclusión (el mapa real)

`ForgeAI.mqh` es el único punto de entrada soportado: `#include <ForgeAI/ForgeAI.mqh>`.
El orden de sus `#include` es arquitectura, no estilo, y codifica las dependencias:

| # | Bloque | Carpetas | Notas de dependencia |
|---|--------|----------|----------------------|
| 1 | Núcleo numérico | `core/` | `MathOps.mqh` primero; `Kernel.mqh` depende solo de `MathOps.mqh`; `Serialization.mqh` arrastra `SecureIO.mqh` |
| 2 | Capas | `layers/` | Todas heredan de `CBaseLayer`; `Bidirectional.mqh` reutiliza `CLSTMLayer`/`CGRULayer` |
| 3 | Modelos | `models/` | `CSequential` (pila) y `CModel` (DAG funcional) |
| 4 | Optimizadores | `optimizers/` | `BaseOptimizer` + SGD/Adam/AdamW/RMSProp + `Schedulers.mqh` |
| 5 | Pérdidas y métricas | `losses/`, `metrics/` | `metrics/FinancialMetrics.mqh` agrupa las seis métricas de curva de resultados |
| 6 | Callbacks | `callbacks/` | `EarlyStopping`, `ModelCheckpoint` |
| 7 | Validación, optimización y datos | `validation/`, `optimization/`, `utils/` | `CPurgedKFold`, `CWalkForwardEngine`, `CRuntimeOptimizer`, normalizadores, pipeline y HUD |
| 8 | Inferencia | `inference/` | `CInferenceEngine` congela un `CSequential` ya construido |
| 9 | Feedback online | `feedback/` | `CReplayBuffer` → `CAutoFeedback` → `CChampionChallenger` |
| 10 | Refuerzo | `rl/` | `KNNQLearning`, sin dependencia de los modelos |
| 11 | Persistencia opcional | `utils/DatabaseManager.mqh` | SQLite de MT5; opcional en tiempo de ejecución |
| 12 | Legado | `core/Tensor.mqh`, `core/MatrixOps.mqh` | Se mantienen solo para que el código de usuario antiguo compile; el framework no los usa |

---

## Inventario por carpeta

Recuento de cabeceras y programas en esta revisión (0.9.0-rc1):

| Carpeta | `.mqh` | `.mq5` | Contenido |
|---------|-------:|-------:|-----------|
| `core/` | 9 | — | `MathOps`, `Kernel`, `Activations`, `Initializers`, `Serialization`, `SecureIO`, `AutoDiff`, `Tensor` (legado), `MatrixOps` (legado) |
| `layers/` | 10 | — | `BaseLayer`, `DenseLayer`, `DropoutLayer`, `SoftmaxLayer`, `LSTMLayer`, `GRULayer`, `Conv1DLayer` (+`CMaxPool1DLayer`), `LayerNorm`, `AttentionLayer`, `Bidirectional` (`CBidirectionalBase`/`LSTM`/`GRU`) |
| `models/` | 2 | — | `Sequential`, `Model` |
| `optimizers/` | 6 | — | `BaseOptimizer`, `SGD`, `Adam`, `AdamW`, `RMSProp`, `Schedulers` |
| `losses/` | 5 | — | `BaseLoss`, `MSE`, `MAE`, `BinaryCrossEntropy`, `CategoricalCrossEntropy` |
| `metrics/` | 5 | — | `BaseMetric`, `Accuracy`, `CategoricalAccuracy`, `RSquared`, `FinancialMetrics` |
| `callbacks/` | 3 | — | `BaseCallback`, `EarlyStopping`, `ModelCheckpoint` |
| `validation/` | 3 | — | `PurgedCV`, `FeatureImportance`, `WalkForwardEngine` |
| `optimization/` | 1 | — | `RuntimeOptimizer` (`CRuntimeOptimizer`, `IStrategySimulator`, `SParamDefinition`, `SParamSet`) |
| `utils/` | 6 | — | `DataUtils`, `Normalizer`, `DataPipeline`, `HUDDashboard`, `DatabaseManager`, `AutoUpdater` |
| `inference/` | 1 | — | `InferenceEngine` |
| `feedback/` | 3 | — | `ReplayBuffer`, `AutoFeedback`, `ChampionChallenger` |
| `rl/` | 1 | — | `KNNQLearning` |
| `tests/` | — | 8 | Suites de humo y de regresión (`TestKernel`, `TestFeedback`, `TestReplayBuffer` desde 0.8.0) |
| `examples/` | — | 5 | EAs y scripts de ejemplo (incluye `PluginFeatureDemo.mq5`); ninguno se distribuye como estrategia rentable |

---

## Capa 0 — `core/Kernel.mqh` (nueva en 0.8.0)

Contratos transversales sin dependencias del framework (solo `core/MathOps.mqh`),
de modo que ningún módulo necesita incluir a otro para usarlos:

| Componente | Responsabilidad |
|------------|-----------------|
| `CForgeAIDiagnostics` | Bus de log con niveles `TRACE/INFO/WARN/ERROR/FATAL`, throttle por código, historial circular, contadores y `Summary()`. Los módulos aceptan un `CForgeAIDiagnostics*` y callan si es `NULL` |
| `SForgeAIIdentity` | Descripción única del espacio de artefactos (símbolo, timeframe, magic, esquema, versión, etiqueta) con `Key()`, `TimeframeName()` y `Seed()` determinista (FNV-1a) |
| `ForgeAI_BuildArtifactName`, `ForgeAI_ApplySeed`, `ForgeAI_SameSpace` | Derivar nombres de fichero y semillas de esa identidad; comparar dos espacios |
| `SForgeAICheck`, `ForgeAI_Check`, `ForgeAI_InRange`, `ForgeAI_Finite`, `ForgeAI_SanitizeToken` | Validación acumulativa para `OnInit` y saneado de tokens |
| `IForgeAIPlugin`, `IForgeAIFeatureProvider`, `SForgeAIPluginContext`, `CForgeAIPluginRegistry` | API de extensión para módulos de la comunidad: registro por puntero, attach en orden de `Priority()`/`Name()`, detach inverso, sin transferencia de propiedad |

Reglas de la capa: no incluye nada del framework, no abre ficheros, no llama a la
API de trading y no asigna propiedad de punteros. El host sigue siendo dueño de
todo lo que registra.

---

## Qué no es parte de la librería

`docs/`, `tools/`, `wiki/`, `website/`, `schemas/`, `skills/`, `Scripts/`,
`artifacts/` y los scripts de instalación/CI (`install.ps1`, `install.sh`,
`build_release.ps1`, `setup_github.ps1`, `deploy_community.ps1`) son andamiaje:
documentación, herramientas o automatización. Nada de eso se incluye desde
`ForgeAI.mqh` ni debe usarse desde el código de un EA.
