# Changelog

All notable changes to ForgeAI are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [Unreleased]

### Fixed
- **`models/GradientBoosting.mqh` (D1, pendiente de validacion en MT5):** `PredictRaw` en multiclase devolvia solo el margen de la ronda 0. Ahora suma `lr * TreePredictAbs(r*K, x)` sobre todas las rondas (`r < m_n_rounds`, `r*K < m_n_trees`) mas la base. Regresion y binario no cambian. Sin cambio de firma.
- **`tools/bridge/mt5/gen_fixtures.py`:** `n_classes` de `multiclass_label` sale del modelo (antes 1, lo que habria hecho fallar `NClasses()` en MT5).
- **`tools/bridge/forgeai_xgboost_bridge.py`:** `binary:logitraw` se exporta como regresion (salida = margen, sin sigmoide). `reg:logistic` se exporta como binario con sigmoide y enlace logit. Los objetivos cuya prediccion no puede representar el consumidor MQL5 (`binary:hinge`, `count:poisson`, `reg:gamma`, `reg:tweedie`, `survival:cox`, `survival:aft`, `reg:quantileerror`, y cualquier objetivo desconocido) se rechazan con un error y no se escribe ningun fichero.
- **LightGBM:** el objetivo `binary` se exportaba como regresion; ahora es binario con sigmoide. El margen inicial de LightGBM (0) ya es margen y no recibe enlace.
- **`base_score` fuera de (0, 1)** en objetivos logisticos se rechaza en lugar de recortarse en silencio.
- **Valores no finitos:** `num()` y `shift_left()` rechazan NaN e ±Inf en lugar de escribir `0.0`.
- **Enrutado NaN por defecto:** los modelos con `default_left` (XGBoost), `missing==yes` (dump) o LightGBM sin `missing_type NaN` se rechazan sin escribir salida. Solo se exportan con `--finite-inputs-only`, que documenta que las entradas deben ser finitas.
- **LightGBM:** `binary` solo acepta `sigmoid:1` y `multiclass` solo `num_class:*`; otras transformaciones se rechazan.
- **Escritura atomica:** la salida se escribe en `<out>.tmp` y se reemplaza con `os.replace`. Un rechazo no deja ficheros parciales ni sobrescribe el existente.

### Added
- `tools/bridge/test_xgboost_bridge.py`: 31 pruebas, incluidas LightGBM regresion, binario y multiclase; rutas `.ubj`; base vectorial en `multi:softprob`; fronteras de split; rechazos sin salida y sin sobrescritura.
- `.github/workflows/forgeai-ci.yml`: job `bridge-python` (Python 3.10 y 3.13) con dependencias fijadas en `tools/bridge/requirements-py{310,313}.txt`. Sin cambios en los jobs ni disparadores existentes. Pendiente de ejecucion en GitHub Actions.
- `tools/bridge/mt5/` (**pendiente de ejecucion en MT5**): generador reproducible de fixtures (`gen_fixtures.py`, 12 casos de equivalencia y 2 negativos de carga, XGBoost 3.5.0 y LightGBM 4.7.0), script MQL5 `ForgeAI_BridgeEquivalence.mq5` que usa `CGBDTModel::LoadText` y `AuditHarness.mqh` con informe v2 (checks, metodos, peor caso), verificador `check_report.py` con copia verificable por SHA-256, y pruebas `test_check_report.py` (48 pruebas en Python) y `test_multiclass_margin.py` (oraculo Python de D1, 7 pruebas). Columna de margen de clase 0 en los casos multiclase; 12 casos predictivos y 2 negativos de carga; 12 608 checks esperados. No compilado ni ejecutado; ningun resultado aprobado hasta registrar `AUDIT SUMMARY` y el informe en MT5.
- Defectos de produccion documentados, no corregidos (fuera de contrato; ver `tools/bridge/mt5/README.md`): entradas no finitas (D2); longitud de `x` no validada (D3); `LoadText` acepta cabeceras incompletas (D4).

## [0.9.0-rc1] — 2026-12-10

### Added & Unified Persistence
- **Release Candidate 1 (RC1) Transition:** Major stabilization milestone towards v1.0.0.
- **Unified Persistence API (`Save()` / `Load()`):** Added backward-compatible `Save()` and `Load()` method aliases across `CSequential` and `CModel` classes for standardized persistence across the framework.
- **Optimized EA Integration (`TrendFlowEA.mq5`):** Full zero-latency inference integration with 8 strict indicator features and single binary decision output (0|1).

## [Unreleased]

### Added - Vision 2D nativa (CNN + extractor de grafico)

- **`layers/Conv2DLayer.mqh` - `CConv2DLayer`:** convolucion 2D nativa con `filters`,
  kernel configurable, stride, padding SAME (convencion TensorFlow, tambien con kernel
  par)/VALID, activaciones integradas y gradientes
  completos (`dW`, `db`, `dX`) compatibles con `CAdam`, `CAdamW`, `CSGD` y `CRMSProp`.
- **`layers/MaxPool2DLayer.mqh` - `CMaxPool2DLayer`:** submuestreo maximo 2D con
  enrutamiento exacto del gradiente mediante `argMax` por ventana.
- **`layers/FlattenLayer.mqh` - `CFlattenLayer`:** transicion de mapas 2D/3D a vector 1D.
- **`utils/ChartImageExtractor.mqh` - `CChartImageExtractor`:** captura el grafico con
  `ChartScreenShot` y decodifica el BMP (24/32 bpp, filas bottom-up/top-down) a un vector
  RGB normalizado `[0,1]` en layout canal-mayor. No usa `ResourceReadImage`, que solo lee
  recursos graficos.
- **`Scripts/ForgeAI_Audit/Audit13_Vision2D.mq5`:** 24 comprobaciones: formas, gradientes
  contra diferencias finitas (SAME lineal y VALID multicanal), pooling, flatten,
  entrenamiento de una CNN, `Save()`/`Load()` y captura real del grafico.
- **MCP:** `forgeai_get_system_info` publica `vision_2d`; `forgeai_inspect_architecture`
  calcula geometria/params/FLOPs de Conv2D, MaxPool2D y Flatten; `forgeai_generate_ea`
  emite las nuevas capas; `schemas/fss_schema.json` acepta `channels`, `height`,
  `width`, `pool_size` y `padding`.


### Added — GBDT nativo (estilo XGBoost / LightGBM)

- **`models/GradientBoosting.mqh` — `CGBDTModel`:** gradient boosting nativo en MQL5 puro
  (sin ONNX, sin DLL y sin Python en runtime). Árboles CART por histograma con binning de
  cuantiles (`max_bins`), split con la ganancia de XGBoost
  `0.5*(GL²/(HL+λ) + GR²/(HR+λ) − G²/(H+λ)) − γ`, hoja `−G/(H+λ)`, `learning_rate`
  aplicado al sumar cada árbol, `subsample` de filas por árbol con xorshift32 determinista
  (no toca `MathSrand`), `min_samples_leaf` y `max_depth` (límite 24). Objetivos:
  `GBDT_REGRESSION` (L2), `GBDT_BINARY` (logístico con sigmoide) y `GBDT_MULTICLASS`
  (softmax, un árbol por clase y ronda).
- **API:** `Configure()`, `Fit(matrix&,vector&)` / `Fit(plano)`, `PredictRaw()`,
  `PredictProba()` (escalar y vector), `PredictClass()`, `PredictBatch()`,
  `FeatureImportance()`, `Describe()`, `Clear()`.
- **Persistencia:** binaria `.fgb` (magic `FGB1`, versión 1) y de texto `.fgb.txt`
  (cabecera `# ForgeAI-BoostedTrees 1` + bloques `tree`/`node` con índices locales al árbol),
  pensada como formato de intercambio con Python. Los doubles se serializan con 17 dígitos
  significativos verificados en runtime (`StringToDouble(s) == v`): los umbrales coinciden
  exactamente con valores del dataset y cualquier redondeo invierte ramas en la frontera.
- **`tools/bridge/forgeai_xgboost_bridge.py`:** exporta modelos XGBoost (JSON nativo, o
  `.ubj`/`.model` vía `get_dump`) y LightGBM (`dump_model()`) al formato `.fgb.txt`.
  Los modelos importados usan `learning_rate = 1.0` (las hojas ya vienen encogidas por eta),
  `base_score` se convierte al espacio de margen (`logit` en `binary:*`, 0 en `multi:*`) y
  los umbrales de XGBoost se desplazan una ULP con `nextafter()` para conservar la semántica
  `x < thr` frente al `x <= thr` de MQL5.
- **Tests:** `tests/TestGradientBoosting.mq5` (runner `Scripts/ForgeAI/TestGradientBoostingRun.mq5`)
  cubre accuracy binaria y multiclase, R² de regresión, determinismo por semilla, round-trip
  binario y de texto (incluidos umbrales microscópicos), NaN en la entrada y modelo vacío.
  42 comprobaciones con `=== Resultado: PASS (0 fallos) ===`.

### Added — Ajuste OFFLINE de hojas (RefitLeaves) y GBDT en el EA

- **`models/GradientBoosting.mqh` — refit de hojas sin reentrenar:** `RefitLeaves()` y
  `RefitLeavesWindow()` mantienen la estructura (splits y umbrales) y reestiman solo el valor
  de cada hoja con un paso de Newton `-G/(H+lambda)`. Se usa el esquema leave-one-tree-out
  (la contribucion del propio arbol se descuenta antes de calcular g/h) y una mezcla `decay`
  al estilo `refit_decay_rate` de LightGBM (1.0 = no cambia, 0.0 = reemplaza). Coste
  `O(n*T*depth)` y sin busqueda de cortes nueva, de modo que no anade fuga sobre el historico.
  API: `RefitLeaves(plano)`, `RefitLeaves(matrix,vector)` y
  `RefitLeavesWindow(matrix,vector,first_row,count,decay)`.
- **`Experts/MomentumFlipEA_ForgeAI.mq5` — `ML_ARCH_GBDT = 4` (opt-in):** el EA puede usar el
  booster en lugar de la red. `MLIsGBDT()`, `MLIsRecurrent()`, `MLReady()` y `MLArchTag()` son
  el unico punto de decision: entrada plana (`g_featDim`, T=1), `FitChampionGBDT()` con
  `ConfigureGBDT()`, refit opcional (`InpGBDTRefit`, `InpGBDTRefitDecay`, `InpGBDTRefitWindow`),
  artefacto de texto `*.fgb.txt` (no se hereda en el tester), folds purgados y walk-forward con
  un `CGBDTModel` por ventana, y desactivacion automatica del ensemble de semillas, del feedback
  online y del champion/challenger. El default sigue siendo BiLSTM: elegir GBDT no invalida los
  pesos persistidos de la red.

### Added - Panel heterogeneo con salida unificada (`ML_ARCH_ENSEMBLE = 5`)

- **`Experts/MomentumFlipEA_ForgeAI.mq5` - comite de arquitecturas distintas:** nuevo valor
  `ML_ARCH_ENSEMBLE = 5` (opt-in; el default sigue siendo BiLSTM). Entrena miembros
  independientes -Dense MLP, BiLSTM, BiGRU y GBDT nativo- sobre las mismas muestras y etiquetas
  y publica UNA sola `P(favor)`: la media (o la mediana con `InpEnsMedian`) de las
  probabilidades de todos los miembros, de modo que `ML_OPEN_THRESHOLD` y `ML_EDGE_THRESHOLD`
  siguen siendo validos sin recalibrar.
- **Entrada y consumo:** la entrada es la secuencia ancha `T * g_featDim` (igual que una RNN) y
  los miembros sin memoria (Dense y GBDT) consumen el ultimo corte -la vela mas reciente-, que
  es exactamente lo que veria la ruta Dense. `CreateModelArch()` se refactorizo en
  `CreateArchFor(arch, inputSize)` para poder instanciar arquitecturas distintas en el mismo EA.
- **Seleccion y combinacion:** `InpEnsDense`, `InpEnsBiLSTM`, `InpEnsBiGRU`, `InpEnsGBDT`
  (todos por defecto) e `InpEnsMedian`. `PanelNeed()` es el contrato: el panel solo esta listo
  (`MLReady()`) si se entrenaron TODOS los miembros pedidos; un panel a medias seria otro
  comite con el mismo nombre de artefacto.
- **Persistencia y validacion:** un artefacto por miembro (`EnsDense`/`EnsBiLSTM`/`EnsBiGRU`
  binarios seguros y `EnsGBDT` en `.fgb.txt`), carga y guardado conjuntos (todos o ninguno) y
  nunca dentro del tester. `PanelFoldAccuracy()` entrena copias locales por fold y publica la
  precision del BLEND en las validaciones purgada y walk-forward, de modo que la cifra es
  comparable con la de cada arquitectura suelta. El feedback online, el champion/challenger y
  el ensemble de semillas se desactivan: el panel es un comite de inferencia, no un modelo
  unico adaptable.
- **Medido (GOLD M15, modelo 'm1 ohlc', 2026.08.01-2026.12.01):** panel completo -585.82
  (PF 0.834, 47 trades, DD 9.9%) frente a Dense -1982.68, BiLSTM -2699.03, BiGRU -2745.92,
  BiLSTM+BiGRU -2199.27 y GBDT solo -345.15; precision OOS del blend 0.5776 (PurgedCV) y
  0.5741 (walk-forward), la mas alta de todas las variantes. Sin el miembro GBDT el panel cae a
  -980.14 con DD 20.1%: el booster es el que filtra y sostiene el drawdown. La mediana en lugar
  de la media empeora (-1525.49). En la ventana fuera de muestra 2025.09.01-2026.01.01 el panel
  da +128.30 (PF 1.135, 9 trades, DD 6.5%) y opera ambos lados, mientras el GBDT solo hacia
  SHORT.

## [0.8.1] — 2026-12-05

Hardening design fixes & CI runner improvements.

### Fixed & Improved

- **Fixed `CRuntimeOptimizer::Init()` (AUDIT-12, High) — the `32767` init failure:** `Init()`
  reset the counters but not the parameter definition, and MetaTrader re-runs `OnInit()`
  *without recreating globals* on a timeframe/symbol change, recompile or input change.
  The second `OnInit()` therefore re-registered the same names, `AddParam()` saw them as
  duplicates, returned `false`, and the EA aborted with `INIT_PARAMETERS_INCORRECT`
  (32767) on every period switch (`BTCUSD,M10`, `BTCUSD,M1`, `BTGUSD,M1` in the log).
  `Init()` now starts from an empty definition; `Reset()` still keeps it on purpose.
  `MomentumFlipEA_ForgeAI` also names the rejected parameter instead of failing silently.
  `Audit12` pins the contract with four new checks (72 -> 76) and the same EA initialises
  and optimises in the Strategy Tester on BTCUSD M1, the configuration that used to fail.

- **Fixed `CRuntimeOptimizer::AddParam()` (AUDIT-12, High):** `isInt` was written
  *after* `ClampValue()`, which reads it to decide whether to round, and
  `ArrayResize` does not zero-initialise new struct elements. An inherited non-zero
  byte made a decimal parameter read as an integer, so an accepted `currentVal = 0.5`
  was rounded to `1.0` non-deterministically (two identical optimizers could
  disagree, and a live parameter set could start from a value the caller never
  configured). All six fields are now written before clamping. `Audit12` went from
  an intermittent 65/2 to **72/72 in three consecutive runs**, with five new checks
  pinning the mixed integer/decimal contract. This is the second defect the suite
  caught, after the `SParamSet::CopyFrom()` stale `currentVal`.

- **Fixed CI Test Execution (TASK-1314):** Created `tools/ci/run_tests.ps1` with incremental journal log reading (`$startLineCount` offset) to prevent false positives from historical log files. Added `test-gate` job in `.github/workflows/forgeai-ci.yml`.
- **Added SecureIO Runtime Notice (v3 format):** Added `FAI_SecureIO_RuntimeNotice()` in `core/SecureIO.mqh` triggered during `LoadWeightsSecure()` to explicitly inform users in runtime that SHA-256 keystream obfuscation protects model files against casual file sharing/copying, not executable binary decompilation.
- **Fixed Plugin Registry Detach (`core/Kernel.mqh`):** Added `DetachAll()` call in `~CForgeAIPluginRegistry()` destructor to automatically detach plugins on destruction, preventing dangling pointers to `ctx.diagnostics`, `ctx.host`, or `ctx.model`.
- **Fixed Memory Leak in CSequential (`models/Sequential.mqh`):** Added `Clear()` method and updated `~CSequential()` and `Add(layer)` to delete dynamic `layer` pointers when `FORGEAI_MAX_LAYERS` capacity is reached or when the model is destroyed.
- **Fixed Multi-Instance State in ChampionChallenger (`feedback/ChampionChallenger.mqh`):** Replaced `static int lastEvaluatedSize` in `EvaluateFromAutoFeedback()` with instance member variable `m_lastEvaluatedSize`, resolving inter-EA instance state collision in the same terminal process.
- **Audited DatabaseManager Ticket-Position Correlation (`utils/DatabaseManager.mqh`):** Added `PositionID` column and automatic database migration (`ALTER TABLE`). Updated `LogTrade()` overloads and `UpdateTradeResult()` SQL (`WHERE Ticket = ticket OR PositionID = ticket`) to correctly correlate order tickets and position identifiers.
- **Fixed ReplayBuffer Clear Semantics (`feedback/ReplayBuffer.mqh`):** `Clear()` wiped the anchor set unconditionally while its `clearAnchors` parameter pretended to control it, so any `Clear()` call inside the feedback loop could destroy the anti-collapse ground-truth anchors without a warning. The signature is now `Clear(bool clearAnchors = false)`: it clears the online buffer only, `Clear(true)` performs a full reset, `ClearAnchors()` stays the explicit anchor reset and `ClearOnline()` the explicit online-only reset. **Behaviour change:** a caller that relied on the old unconditional wipe has to pass `Clear(true)`. `LoadFromFile()` is unaffected (it already calls `ClearAnchors()` explicitly). Found by `Audit10_Coverage` (140/1 → 141/0) and now pinned by `tests/TestReplayBuffer.mq5`.
- **Configured CI Stage 2 Pipeline (`.github/workflows/forgeai-ci.yml` & `docs/ci.md`):** Configured automated execution pipeline in GitHub Actions with `TERMINAL_PATH` / `METAEDITOR_PATH` variables and updated `docs/ci.md`.

### Added — Verification gaps closed

- **Added `Scripts/ForgeAI_Audit/Audit11_Database.mq5` (91 checks):** the dedicated
  suite the database module never had. It pins `Init("")` rejection, table
  creation, the idempotent `ALTER TABLE` migration of a legacy `TradeMemory`
  table *including survival of the pre-existing rows*, all three `LogTrade()`
  overloads, `UpdateTradeResult()` correlation by ticket and by position id,
  `GetAvgConfidence()` filtering by symbol / timeframe / winners, `GetSymbolTimeframeStats()`
  counting only `Status = 1` rows with win rate, total profit and average
  confidence plus out-parameter reset on an empty result, quote escaping on
  symbol names, `INSERT OR REPLACE` idempotency, `SaveState`/`LoadState`
  round-trip and miss, refusal to work after `Close()`, and persistence across
  a `Close()`/`Init()` cycle. Runs 91/91 on MT5 build 6230 x64.
- **Added `Scripts/ForgeAI_Audit/Audit12_RuntimeOptimizer.mq5` (67 checks; 76 after the 2026-12-05 regression cases):** the
  module that decides in RAM whether the live parameters are replaced by a better
  set had **no suite at all** — the EA exercised it, nothing pinned it. The suite
  covers `AddParam` validation and clamping, the guard clauses (null simulator,
  empty definition, short window) *and* the fact that they do not count as an
  optimization, the first promotion of an unmeasured champion, rollback when the
  bar is missed, the 0.8.0 absolute-margin rule with a negative champion (a
  challenger at -0.48 against a champion at -0.50 must be rejected; under the old
  `champion * (1 + improvement)` rule it was promoted), a negative champion that
  is genuinely improved, determinism across two runs, and `Reset()` semantics.
  It drives an analytic `IStrategySimulator` with `METRIC_NET_PROFIT`, so every
  expected verdict is arithmetic instead of a fitted number. Writing it also
  exposed a misleading comment: `Reset()` keeps the **last accepted** parameters
  (a promotion updates them on purpose) and only clears the measurement —
  `RuntimeOptimizer.mqh` now says so.
- **Extended `tests/TestReplayBuffer.mq5`:** the `Clear()` / `Clear(true)` /
  `ClearOnline()` / `ClearAnchors()` contract the feedback stack depends on is
  now asserted at unit level, so a future "cleanup" cannot quietly reintroduce
  anchor wiping.
- **Smoke coverage of the whole framework (`Profiles/Tester/MomentumFlipEA_ForgeAI.set`):**
  the tester set used for the smoke backtest had `ENABLE_CHAMPION_CHALLENGER=false`,
  `LOG_TO_DATABASE=false`, `ENABLE_RUNTIME_OPTIMIZER=false` and `USE_ATR_STOP=false`,
  which meant those modules were only ever exercised by the audit suites, never
  through the EA. The set now keeps every ForgeAI module enabled, matching the
  shipped `input` defaults, so a smoke run covers champion/challenger artifact
  handling, SQLite trade logging (`momentum_flip_forgeai_v2.50_f4_SMOKE.db` is
  created and written), the runtime optimizer (5 promotions + 18 rollbacks in
  the 2026-11 GOLD H1 run) and the proactive AI exit. The HUD stays disabled
  under `MQL_TESTER` on purpose — it is a chart panel, not a tester feature.
  That run (GOLD H1, 2026.11.01–2026.12.01, deposit 10 000, 1-minute OHLC) closed
  at +180.34 with PF 1.1846, max DD 3.24 % (balance) / 3.97 % (equity), Sharpe
  1.5061 over 22 trades, after the EA hardening described below. It is a
  functional smoke test, not evidence of profitability.
- **`tools/ci/run_audits.ps1` now records the evidence, not just the compile result:**
  the compile list is de-duplicated by program name (the `tests/Bench_Inference.mq5`
  alias was compiled twice, so the count drifted), and `summary.json` gained a
  `matrix` array with the **last** `AUDIT SUMMARY` line of every suite read from
  `MQL5/Files/ForgeAI_Audit_Matrix.txt`, printed as a table. `run_tests.ps1` now
  also drives `TestKNNQLearning` and `ArticleSnippetCheck`, which were missing from
  its map. Local run on 2026-12-05: version gate OK, **25 programs, 0 errors,
  0 warnings**, 13 suites recorded `OK` (617 checks: 602 in the twelve audit suites plus 15 in `Bench_Inference`).
- **CI status stated instead of implied:** every GitHub Actions run since 2026-12-03
  fails before the first step with `The job was not started because your account is
  locked due to a billing issue.` (verified with `gh run view 47532461197`). The
  workflow is not the defect; `docs/ci.md` now documents the blocker, the exact
  commands to verify it, and the local gate that does run.
- **Documentation aligned with the code:** `FEATURE_STATUS.md` (evidence rows,
  suite table, totals), `tests/README.md` (inventory + evidence artifact),
  `docs/ARCHITECTURE.md` (replay-buffer semantics, test inventory) and this
  changelog now describe what the code actually does.

### Changed — reference EA hardened (`MomentumFlipEA_ForgeAI.mq5`, deployed in `MQL5/Experts/`)

`MomentumFlipEA_ForgeAI.mq5` is the consumer that exercises every module (and the
one the smoke set above drives). It is the author's strategy and is **not**
distributed with the framework, so it is not part of this repository; the fixes
found while reviewing it end to end are recorded here because each one is a rule
that any consumer EA has to follow. Nine real defects:

- **Fixed (double-counted bars):** `OnTick()` set `ultimaVela` *after*
  `LeerDireccion()`. While the indicators were warming up, `LeerDireccion()`
  returned early, the new-bar block ran again on every tick, so
  `g_barsSinceLastOptim` inflated and the RAM optimizer fired long before the
  configured `OPTIM_EVERY_N_BARS`; `InvalidateMarketCache()` was also called
  per tick. The bar is now marked as processed on entering the block.
- **Fixed (wrong price persisted):** `AbrirPosicion()` wrote the *requested*
  ask/bid to `TradeMemory` and to the replay buffer. It now stores
  `trade.ResultPrice()` (the actual fill) and reports an `AVISO` when the ticket
  cannot be resolved, so the row is never silently mistagged.
- **Fixed (stale PnL written to SQLite):** the proactive AI exit stored
  `POSITION_PROFIT` *before* the position was closed. That estimate could land
  first and mask the real deal P&L. The write is gone; `OnTradeTransaction`
  reconciles the real profit with the idempotent `UPDATE ... WHERE Status = 0`.
- **Fixed (fail-open lot sizing):** `CalcularLotes()` returned the minimum lot when
  `OrderCalcProfit()` failed and no tick data was usable. A position whose loss
  per lot cannot be computed has no defensible size, so it now returns `0.0` and
  `AbrirPosicion()` refuses the entry (fail-closed).
- **Fixed (volume not fully normalized to the symbol):** `CalcularLotes()` derived the number of
  decimals from a *ladder* over `SYMBOL_VOLUME_STEP` (`>= 0.1 -> 1 decimal`), which is wrong for
  any step that is not a power of ten: with `step = 0.25` a legal `0.75` became `0.8`, and with
  `step = 2.5` a legal `7.5` became `8.0` — the broker rejects both with `10014 Invalid volume`.
  The `equidad <= 0` branch also returned the raw `SYMBOL_VOLUME_MIN` with no step rounding and
  no `NormalizeDouble`, and the invented fallbacks (`0.01` / `100.0` / `0.01`) could send a size
  the symbol does not allow. `NormalizarVolumen()` now reads `VOLUME_MIN/MAX/STEP` from the
  symbol, aligns down to the step, raises to the first legal multiple when the result lands under
  the minimum, clips to the maximum, and returns `0.0` when no legal value exists (a missing or
  contradictory symbol limit is never replaced by a constant). `AbrirPosicion()` re-validates the
  volume immediately before `trade.Buy/Sell`, so the order cannot carry a size outside
  `[VOLUME_MIN, VOLUME_MAX]` or a size that is not a multiple of `VOLUME_STEP`. A probe over
  fifteen configurations (steps `0.01`, `0.1`, `0.25`, `0.5`, `2.5`, minimum that is not a
  multiple of the step, zero/negative sizing, absent symbol limits) reported **15/15 legal
  volumes** for the new code against **four illegal volumes** produced by the old ladder.
- **Fixed (HUD could display values that were never measured):** `UpdateHUD()` printed
  `P(BUY): 0.0% | P(SELL): 0.0%` when `PredictFavorFromMarket()` failed, which reads as a real
  measurement; kept the previous `MomState`/`Telemetry` strings on screen when the market
  snapshot was unavailable (stale data presented as current); labelled the panel
  `INACTIVO (Modo Tradicional)` while the model was configured but not yet frozen; reported
  `Cierre IA` from `USE_AI_EXIT_FILTER` alone, ignoring `ENABLE_PROACTIVE_AI_EXIT`; and printed a
  hard-coded `Estado: EJECUTANDO` even with trading disabled. The panel now prints `n/d` with the
  reason, clears the telemetry rows with an explicit `sin datos`, distinguishes the three ML
  states (frozen / configured-but-not-frozen / disabled), composes the exit state from both
  inputs, and derives the footer from `TERMINAL_TRADE_ALLOWED`/`MQL_TRADE_ALLOWED` and the real
  model state. The `CForgeHUDDashboard` default labels were also changed from plausible numbers
  (`$0.00`, `Abiertas: 0/0`, `EJECUTANDO`) to `---`, so a label that has not been filled in yet
  cannot be mistaken for data. The `RSI` row keeps showing the value returned by the indicator
  (the inverse of the `[-1,1]` model feature), never a synthetic score.
- **Audited (types on the HUD and trade path):** every `StringFormat`/`PrintFormat` call in the EA
  (55) was checked against its argument list, and the numeric plumbing was reviewed for the
  classic silent mistakes: no `float`, no `int` holding a ticket, a timestamp or a volume, no
  `(int)` cast on money/price/volume, `ulong` tickets printed with `%I64u`, `long` from
  `PositionGetInteger()`/`HistoryDealGetInteger()`, and `int` counts (`GetBufferSize()`,
  `GetPromotionsCount()`, `ErrorCount()`) printed with `%d`. The only mismatch found was the lot
  decimal ladder described above.
- **Fixed (fail-open spread filter):** `SpreadDentroDeCoste()` returned `true`
  when `SymbolInfoTick()` or the ATR copy failed, i.e. the cost filter silently
  passed exactly when the cost was unknown. It now returns `false`.
- **Fixed (invented risk distance):** `DistanciaRiesgo()` fell back to
  `100 * point` when the ATR was unavailable, which is a made-up stop distance
  that scales with digits, not with volatility. It now returns `0.0` and
  `AbrirPosicion()` rejects the entry with an HUD message.
- **Clarified (`InpNivel`, no input renamed):** the input is the **neutral axis of
  the Momentum indicator**, not a price level (`iMomentum` oscillates around 100),
  which the old comment "Nivel (solo modo nivel)" actively invited users to
  misread. The comment now says so, `OnInit` rejects `InpNivel <= 0` in
  `MODO_NIVEL` and warns when the value is far from the 100 axis. The input name is
  unchanged on purpose: renaming a public input breaks saved `.set` files.
- **Fixed (wrong fallback on the stop multiplier):** when the RAM optimizer
  promoted `SL_ATR = 0` — which only means "no stop inside the search" —
  `AbrirPosicion()` fell back to `InpMultATR`, the multiplier of the *entry*
  distance, instead of `InpMultSLATR`, the multiplier of the *stop*. The two
  defaults are both 2.0, so it was invisible until a user changed one of them.
- **Added `OPTIM_SEARCH_SL_ATR`:** a switch that keeps the stop distance out of
  the search. It exists for two reasons: a user must be able to stop the
  optimizer from moving a *risk* parameter, and the ablation below is only
  reproducible with it.
- **Verified:** compiles 0 errors / 0 warnings (MT5 build 6230 x64) after every
  change; the smoke backtest above was re-executed against the hardened binary
  with the same date range and all modules enabled, and the runtime optimizer
  produced 5 promotions / 18 rollbacks as before.
- **Fixed (HUD and journal disagreed about the same facts):** the panel and the journal are
  two views of one state, but they were produced independently: the journal printed
  `CierreIA=SOLO-CIERRE` while the panel printed `SOLO-CONFIRMACION` for the same two inputs,
  the panel reported `ML: OFF` where the journal said `DESACTIVADO`, the `AutoOpt` row omitted
  `SL_ATR` (the multiplier that actually sets the stop) and printed `Bnd` with two decimals
  against three in the `RESUMEN` line, and the footer's `Cerradas:` counted only the closes
  the EA ordered, never the SL/TP exits the broker performs. `TextoEstadoML()`,
  `TextoEstadoCierreIA()`, `TextoEstadoChampChall()` and `TextoEstadoAutoOpt()` are now the
  single source of those labels, shared by `OnInit`, `UpdateHUD()` and the state rows, and the
  footer prints `Salidas: <history> (EA: <ea>)`: the first number is rebuilt from
  `HistorySelect()` (deals with `DEAL_ENTRY_OUT/OUT_BY/INOUT` for this symbol and magic) and
  incremented in `OnTradeTransaction`, so SL/TP exits are counted too. Three events that only
  existed on screen are now journal lines (proactive AI close, opposite-position flip,
  Champion/Challenger promotion), and the `Riesgo insuficiente` line is throttled to one per
  bar instead of one per retry attempt.


### Added — the runtime optimizer now searches the stop distance too

`CRuntimeOptimizer` in the EA searched two parameters (`Periodo`, `Banda`). Risk
distance was fixed by the user, so the optimizer could change *when* the EA
enters but never *how much it risks per trade* — the dimension that matters most
when volatility regime changes.

- **Added (`SL_ATR`):** a third parameter, the stop distance in ATR units,
  range `[0, 6]`, applied to the real orders through the new `g_activeSLATR`
  (`AbrirPosicion` uses it, falling back to `InpMultATR` when the optimizer
  promotes 0, so the EA never opens without a stop). With `USE_ATR_STOP=false`
  it starts at 0 = no stop inside the search.
- **Fixed (the simulator did not model it):** adding a parameter that the RAM
  simulation ignores would have made the optimizer fit noise — the fitness would
  be identical for every `SL_ATR` value. `CMomentumFlipSimulator` now builds the
  True Range and ATR of the simulated segment and closes the trade **at the stop
  level when the bar touches it**, not at the bar close, exactly like the EA's
  ATR stop. Cost per round turn is still subtracted.
- **Fixed (observability):** the promotion line did not report the new
  parameter. It now prints `Periodo`, `Banda` and `SL_ATR` together, because a
  parameter that cannot be read in the journal cannot be audited.
- **Verified:** GOLD H1, 2026.09.01-2026.12.01, optimizer every 20 bars,
  genetic 25x12. The search explores the third axis and promotes distinct
  values, including for the same `Periodo`/`Banda` pair, which proves it is
  being evaluated and not passed through:

  ```
  2026.09.01 20:00  Auto-Opt Promoción! Periodo=22, Banda=0.460, SL_ATR=1.0 | Fitness OOS=0.5053
  2026.09.04 11:00  Auto-Opt Promoción! Periodo=18, Banda=0.480, SL_ATR=3.0 | Fitness OOS=3.8368
  2026.10.02 13:00  Auto-Opt Promoción! Periodo=19, Banda=0.460, SL_ATR=6.0 | Fitness OOS=4.6998
  2026.10.05 10:00  Auto-Opt Promoción! Periodo=19, Banda=0.460, SL_ATR=2.0 | Fitness OOS=2.9758
  ```
- **Not added on purpose:** `ML_OPEN_THRESHOLD`, `InpMaxSpreadATR` and the
  staggering distance are *not* in the search. The simulator has no model, so it
  cannot score a confidence gate, and a cost guard must not be tuned by a search
  that is rewarded for trading. Optimizing a parameter the simulation cannot
  evaluate is worse than not optimizing it: it looks adaptive and is random.
- **Measured, not assumed (and it is not good news):** that same 3-month window
  (2026.09-2026.11, gold trending up against a reversal strategy) closed at
  **-970.38, PF 0.61** over 56 trades, while the 6-month run above (which
  contains it plus June-August) closed at +792.14. The window is a losing one
  for this logic; one run of one window is not evidence either way, and no
  baseline existed at the time to attribute the loss to the new parameter. It
  does now — see the section right below, which first had to make the
  measurement reproducible.

### Fixed — backtests were not reproducible (three causes, found by measurement)

Before trusting any number, the same config and the same `.set` were run
repeatedly. They were not trustworthy: the same 3-month window produced
**-970.38, -2153.12, -330.15, -1210.70, -600.00, -733.28, -136.16 and -300.49**
on identical data. Three real defects:

1. **Wall-clock throttles inside the EA.** `FB_SCAN_MS` (feedback scan),
   `CIERRE_IA_MS` (proactive AI exit) and `ESCALON_MIN_MS` (staggering) gated
   trading logic with `GetTickCount()`, which does not advance with simulated
   time, so whether a pass ran on a given tick depended on CPU speed. They now go
   through `EnfriamientoCumplido()`, which always passes in the Strategy Tester
   and keeps the millisecond cooldown live. The market-snapshot cache is
   bar-keyed in the tester for the same reason.
2. **The tester inherited the previous run's model.** `LoadWeightsSecure()` was
   called unconditionally, so a run started from the weights the previous run had
   saved in the agent sandbox. In the tester the EA now always starts from the
   deterministic pre-training.
3. **The agent sandbox also keeps the replay buffer, champion/challenger and
   SQLite.** Those files are deleted at `OnInit` in the tester only; the sandbox
   is isolated from the terminal, so live state is untouched.

After the three fixes, three consecutive runs of the same config give
**-1626.67, 119 trades, PF 0.6000, DD 17.64 %** with every metric identical. That
is the first reproducible baseline this reference EA has had.

**What this invalidates.** The ablation table published earlier in this round
(`-1210.70` / `-1111.65` / `-970.38` for none / two / three searched parameters)
was measured on contaminated state and is withdrawn. On the clean baseline the
optimizer is **not** inert. A clean run journals 19 promotions and closes with
`resumen promociones=19 | efectivo: Periodo=31 Banda=0.200 SL_ATR=3.50` against
the user's `14 / 0.000 / 2.00`, the SL audit line shows the promoted multiplier
applied to real orders, and Champion/Challenger reports `evals=22 prom=3`. What
is still unexplained is narrower than it first looked: in this 3-month window
switching `ENABLE_RUNTIME_OPTIMIZER` off changes nothing in the *final* P&L. The
reason is not established yet, so it is reported as an open observation rather
than a conclusion. No profitability claim is made from any of these runs.

### Fixed — the feedback scan was nested in the wrong branch (regression introduced in this round)

A previous refactor of the tick handler left `g_feedback.CheckClosedTrades()`
inside `if(vela == 0)` and dropped that guard's `return`, so the scan ran once
per tick *only when no bar existed* — in practice never. Online learning and the
replay buffer were therefore dead in every backtest run since. Restored:

```
datetime vela = iTime(_Symbol, InpTimeframe, 0);
if(vela == 0) { ...; UpdateHUD(); return; }
if(USE_FORGEAI_ML && ENABLE_ONLINE_LEARNING &&
   EnfriamientoCumplido(ultimoScanFB, FB_SCAN_MS))
   g_feedback.CheckClosedTrades();
```

### Added — audit trails so a run explains itself

Three journal lines, cheap and silent unless something happens:

- `SL del optimizador en uso: ATR x N (usuario M)`, printed only when the RAM
  optimizer changed the stop, i.e. when a promotion actually reaches an order.
- `AutoOpt RESUMEN promociones=N | efectivo: Periodo=.. Banda=.. SL_ATR=.. |
  usuario: ...` at `OnDeinit`, one line per run, so a report can be tied to the
  parameters that produced it without reading the whole journal.
- `AutoOpt sin velas suficientes para optimizar: X de Y`, so a silently skipped
  optimization becomes a visible once-only warning instead of an invisible no-op.

### Fixed — champion/challenger never fired in a real backtest (measured, then fixed)

The 1-month smoke reported `CC[loss] evals=0 prom=0 rej=0`: the module was
compiled in, initialized, fed — and never evaluated. The hypothesis "widen the
range" was tested before changing anything, and it was **not** the answer:

| Run (GOLD H1, all modules on, 1-min OHLC) | Trades | Accepted samples | CC evaluations |
|---|---|---|---|
| 2026.11.01–2026.12.01 (1 month) | 22 | 8 | 0 |
| 2026.06.01–2026.12.01 (6 months) | 54 | 22 | 0 |

Six months of trading produced 22 usable samples, not 100+. The cause is the
replay buffer only accepting trades the certainty filter did not reject:
**32 of those 54 closed trades (59 %) were discarded** for landing in the
`[ML_OPEN_THRESHOLD, 0.55]` ambiguity band, so the 40-sample threshold needs
roughly eleven months of H1 trading to be crossed. A module that cannot fire in
a plausible test window is not "verified" in any useful sense.

- **Changed:** `CC_MIN_SAMPLES` was a `#define`, so the threshold could not be
  tuned or tested without editing and recompiling the EA. It is now the input
  `InpMinMuestrasCC` (default **40**, unchanged behaviour, validated
  `< 10` -> `INIT_PARAMETERS_INCORRECT`). The `#define` is gone: one source of
  truth. Existing `.set` files keep working (a missing input takes the default).
- **Fixed (state, not just style):** the "buffer has not grown" guard used a
  function-local `static int ultimoTamCC`. It is now the instance global
  `g_ultimoTamCC`, reset in `OnInit`, so two EA instances never share the
  counter and a restart does not inherit a stale size.
- **Fixed (unobservable promotion):** a promotion only called `SetHUDStatus`,
  i.e. it was drawn on a panel that does not exist in the Strategy Tester, so an
  auditor had no way to see it. It now also writes a journal line with the sample
  count and `CChampionChallenger::Summary()`.
- **Verified end to end:** same 6-month window with `InpMinMuestrasCC = 20`:
  `evals=3 prom=3 rej=0`, journaled at 20, 21 and 22 samples, and the run is
  bit-for-bit reproducible (two consecutive runs produced identical reports):

  ```
  2026.10.08 20:18:40  [MomentumFlipEA ChampionChallenger] Modelo PROMOVIDO con 20 muestras. CC[loss] evals=1 prom=1 rej=0 champion=si loss=0.62616
  2026.11.12 15:16:59  [MomentumFlipEA ChampionChallenger] Modelo PROMOVIDO con 21 muestras. CC[loss] evals=2 prom=2 rej=0 champion=si loss=0.64908
  2026.11.13 22:00:20  [MomentumFlipEA ChampionChallenger] Modelo PROMOVIDO con 22 muestras. CC[loss] evals=3 prom=3 rej=0 champion=si loss=0.63115
  ```

  Same window, same inputs otherwise: +514.13 (54 trades, PF 1.1697, DD 8.92 %)
  with the threshold at 40 versus +792.14 (55 trades, PF 1.2704, DD 7.78 %) with
  it at 20. That is **one** pair of runs, not evidence that a lower threshold is
  better — fewer samples means noisier promotions. At the measured sample rate
  40 needs ~11 months of gold, which leaves the module dead for a whole year of
  live trading, and a safety net that only arms after a year is not a safety net.
  The shipped default is **20**: the value verified end to end above. The floor
  stays at 10, and a user who prefers the conservative setting can put 40 back
  in the input.

## [0.8.0] — 2026-12-04

Cross-cutting layer, plugin contracts and hardened promotion logic. This release
does not change the numerical pipeline: weights, buffers and `.bin` artifacts
produced by 0.7.0 remain valid (no version bump inside the artifact schema), so
existing champions and replay buffers keep loading.

### Added — Kernel layer (`core/Kernel.mqh`, layer 0)

A dependency-free layer above `core/MathOps.mqh` that centralises the contracts
every other module needs. It includes nothing from the framework, so it cannot
create include cycles.

- **Added:** `CForgeAIDiagnostics` — structured log bus with levels
  (`FORGEAI_LOG_TRACE|INFO|WARN|ERROR|FATAL`), per-code throttling
  (`Throttled(key, level, code, source, message, cooldownSeconds)`), a circular
  history buffer, counters (`Total`, `Count(level)`, `ErrorCount`, `LastCode`,
  `LastMessage`, `ResetCounters`) and a one-line `Summary()`. Modules take a
  `CForgeAIDiagnostics*` and stay silent when it is `NULL`, so the layer is
  optional for existing code.
- **Added:** `SForgeAIIdentity` — single description of the artifact space
  (`symbol`, `timeframe`, `magic`, `schema`, `version`, `tag`) with `TimeframeName()`,
  `Key()` and a deterministic FNV-1a `Seed()`.
  `ForgeAI_BuildArtifactName()` and `ForgeAI_ApplySeed()` derive file names and
  RNG seeds from that identity, and `ForgeAI_SameSpace()` compares two spaces
  field by field. `utils/DataUtils.mqh` now delegates to it, so the naming scheme
  has exactly one implementation.
- **Added:** `SForgeAICheck` / `ForgeAI_Check()` — accumulate-and-report
  validation used by `OnInit` blocks instead of loose `if` chains.
  `ForgeAI_InRange()`, `ForgeAI_Finite()` and `ForgeAI_SanitizeToken()` complete
  the validation helpers.
- **Added:** plugin API — `IForgeAIPlugin`, `IForgeAIFeatureProvider`,
  `SForgeAIPluginContext` and `CForgeAIPluginRegistry`. Plugins are registered by
  pointer, attached in `Priority()` then `Name()` order, and detached in reverse.
  The context carries borrowed pointers (`diagnostics`, `model`, `feedback`,
  `host`) plus the identity, so the host keeps ownership and the registry never
  destroys anything it did not create. Capacity is `FORGEAI_KERNEL_MAX_PLUGINS`
  (32), and duplicate registration is rejected.

### Changed — Champion/Challenger v2 (`feedback/ChampionChallenger.mqh`)

- **Changed (breaking):** `Init()` now *resumes* the persisted champion instead of
  overwriting it. The previous behaviour is available as `InitOverride()`, so a
  caller that must start from a clean slate has to say so explicitly. This makes
  the rollback path real: after a restart the champion on disk is the model that
  actually won, not the freshly trained network.
- **Fixed:** `PROMOTE_BY_WINRATE` compared the PnL win-rate of two histories,
  which says nothing about the model being promoted. It now uses
  `ModelAccuracy()` over the validation holdout (0..1) and reports
  `"accuracy"` as the criteria name.
- **Fixed:** metric presence is now explicit (`m_hasChampion`, `m_hasChampionLoss`,
  `m_hasChampionWinRate`, `m_hasChampionSharpe`). A champion whose stored metric
  was never computed no longer wins by default over a measured challenger.
- **Added:** verified loads (`RestoreChampion`, `RestoreChallenger`,
  `SaveChampion`, `SaveChallenger`), `RollbackToChampion()`,
  `GetEvaluationsCount()`, `HasChampion()`, `LastPromoted()`, `LastImprovementPct()`,
  `BindDiagnostics()` and `Summary()`. Invalid holdouts are rejected before the
  challenger replaces the active model.
- **Removed:** dead `WinRate(const vector &pnl)` helper left over from the
  win-rate criterion.

### Changed — Runtime optimizer (`optimization/RuntimeOptimizer.mqh`)

- **Fixed:** the promotion threshold multiplied a non-positive champion fitness by
  `(1 + improvement)`. With a negative Sharpe that *lowered* the bar, so a worse
  challenger could be promoted. The rule is now an absolute margin:
  `required = champion + max(FORGEAI_EPSILON, |champion|) * improvement`.
- **Fixed:** `optimize` dereferenced an unmeasured champion. `m_championValid`
  tracks whether the champion fitness was ever measured, and an unmeasured
  champion is replaced unconditionally.
- **Added:** `ValidateDefinition()`, `IsChampionMeasured()`, `GetChampionParams()`,
  `GetChallengerParams()`, `Reset()`.
- **Added:** `AddParam()` validation — non-empty unique name, finite bounds,
  `min < max`, `step > 0`. A rejected parameter does not mutate the definition.

### Changed — Continual feedback (`feedback/AutoFeedback.mqh`)

- **Added:** `GetPnLHistory(vector&)` so risk-based promotion criteria
  (Sharpe, Sortino, drawdown) can be fed from the live trade stream.
- **Fixed:** `RegisterTrade()` accepted any vector. It now requires a built model,
  `features.Size() == model.InputSize()` and `entryProb` inside `[0, 1]`, and
  reports the mismatch instead of silently training on a misaligned row.

### Fixed — Replay buffer (`feedback/ReplayBuffer.mqh`)

- **Fixed (silent learning freeze):** `GetBalancedMatrices()` built the training
  block from the **oldest** `minCategory` samples of each stratum
  (`buyWin[i]`, `i = 0..min-1`). With the ring buffer saturated (the normal state
  after 300 trades) the newest trades could never enter `Fit()`, so online
  learning stopped following the current regime while still reporting updates.
  The block now takes the **most recent** `minCategory` per stratum.
- **Fixed (anchor staleness):** `GetMixedMatrices()` always copied anchors from
  index 0, so the same early anchors were reused forever. It now walks anchors
  newest-first, consistent with the online block and with the holdout rule.
- **Fixed (capacity shrink):** `SetCapacity()` copied the **first** `keep` rows of the
  chronological snapshot, so shrinking the buffer threw away the newest trades and
  kept the oldest. Found by running `TestReplayBuffer` (the check "sigue terminando
  en 29" failed). It now copies the last `keep` rows.
- **Added:** `tests/TestReplayBuffer.mq5` — pins the contract that the rest of
  the feedback stack assumes: `GetMatrices()` is chronological (oldest first),
  the balanced block contains the newest sample, `SetCapacity()` keeps the most
  recent rows, a save/load round-trip preserves order and anchors, and rows with
  a different feature dimension are dropped instead of corrupting the matrix.

### Added — Tests

- **Added:** `tests/TestKernel.mq5` — smoke coverage for identity/seed/artifact
  naming, diagnostic throttling, plugin register/attach/detach, ChampionChallenger
  v2 (including rejection of an invalid holdout) and the hardened optimizer
  (duplicate parameter rejection, `Reset()` semantics). Compiles at
  0 errors / 0 warnings.
- **Added:** `tests/TestFeedback.mq5` — the champion lifecycle that the smoke test
  cannot cover: the champion is persisted, the live weights are moved, a **new**
  model instance is created and `Init()` must resume the *persisted* champion
  (bit-exact predictions), `InitOverride()` must replace it, an invalid holdout
  must be rejected without counting as an evaluation, and `RollbackToChampion()`
  must restore the file. Also covers `CAutoFeedback::RegisterTrade` validation
  (wrong feature count, probability outside `[0,1]`), ticket idempotency and
  `GetPnLHistory`.
- **Added:** `examples/PluginFeatureDemo.mq5` — the plugin API with a real
  consumer: a stateful `IForgeAIFeatureProvider` (5-bar return + Z-Score), a
  duplicated `Register` that must be rejected, `AttachAll` with a real context,
  a schema check against `CSequential::InputSize()`, and an ordered `DetachAll`.
  It is a script and never places an order.

### Added — Tooling

- **Added:** `tools/ci/check_version.py` — version consistency gate. `ForgeAI.mqh`
  is the single source of truth; the README badge, the newest `CHANGELOG.md`
  heading, `SECURITY.md` and the MCP server constant are compared against it and
  any drift exits non-zero. Wired into `run_audits.ps1` as **Stage 0**, and
  skipped with a warning when no `python` is available.
- **Added:** `docs/plugins.md` — the plugin contract (interfaces, lifecycle,
  ownership, schema safety, limits, PR checklist), with
  `examples/PluginFeatureDemo.mq5` as the reference consumer.

### Changed — MCP server (`tools/mcp/forgeai_mcp_server.py`)

- **Fixed:** the server advertised `0.7.0`, a `CBidirectional` class that does not
  exist, omitted `CMaxPool1DLayer`, and named `CRSparser`/`CFinancialMetrics`,
  which are not classes. The layer, optimizer and metric lists now match the real
  modules, and the version lives in one constant (`FORGEAI_FRAMEWORK_VERSION`)
  that also feeds the JSON-RPC `initialize` handshake.
- **Fixed:** `handle_validate_fss()` had a missing comma followed by a duplicated
  line, so Python concatenated two literals and every `CSoftmaxLayer` model was
  rejected with an "invalid layer type" error. The dead line is gone and the list
  now includes the bidirectional wrappers.
- **Added:** `kernel`, `capabilities` and `champion_challenger` blocks in
  `forgeai_get_system_info`, describing the identity/diagnostics/plugin contracts
  and the v2 promotion semantics.

### Added — Framework modules promoted out of the EAs

Three responsibilities that every consumer EA was re-implementing moved into the
library, so they can be tested once instead of copied per strategy:

- **Added:** `CChampionChallenger::EvaluateFromAutoFeedback(CAutoFeedback&, holdoutRatio, minSamples)`
  in `feedback/ChampionChallenger.mqh` — takes the newest slice of the replay
  buffer, rebuilds the feature/label matrices and the PnL vector inside the
  framework. The EA no longer copies rows by hand.
- **Added:** `CMultiZScoreNormalizer` in `utils/Normalizer.mqh` — a type-safe
  container that fits and transforms a whole feature vector, replacing the
  `CZScoreNormalizer g_featNorm[N]` arrays with per-feature bookkeeping in EA code.
- **Added:** `CForgeHUDDashboard` in `utils/HUDDashboard.mqh` — chart panel with
  its own 400 ms throttle, so an EA stops calling `ObjectCreate`/`ObjectSetString`
  on every tick. It only touches objects behind its own prefix.

### Changed — MomentumFlipEA_ForgeAI (v2.41 → v2.50)

- **Added:** the EA owns a `CForgeAIDiagnostics` instance, binds it to the
  champion/challenger (`BindDiagnostics`), shows `DiagErr` in the HUD footer and
  prints `g_diag.Summary()` / `g_champChall.Summary()` in `OnDeinit`.
- **Changed:** the holdout reconstruction, the multi-feature normaliser and the
  chart panel are now framework calls (`EvaluateFromAutoFeedback`,
  `CMultiZScoreNormalizer`, `CForgeHUDDashboard`), which removed the manual matrix
  copy, the `g_featNorm[]` array bookkeeping and more than 200 lines of
  `ObjectCreate`/`ObjectSet*` code from the EA.
- **Fixed:** auto-optimization parameter definitions are validated
  (`AddParam()` result), and `OnInit` returns `INIT_PARAMETERS_INCORRECT` when the
  definition is unusable.
- **Fixed:** feature normalisation is refitted after each runtime optimization, so
  live features and training features share the same scale.

## [0.7.0] — 2026-12-03

### Repository completeness

The repository was not self-contained. Its documentation referenced
`Scripts/ForgeAI_Audit/` in 37 places, but those files lived only in the author
terminal (`MQL5/Scripts/ForgeAI_Audit/`) and were never committed, and neither
installer deployed them. Anyone cloning the repo got a framework whose entire
verification matrix was missing.

- **Added:** `Scripts/ForgeAI_Audit/` - the 11 audit/benchmark programs plus
  `AuditHarness.mqh`, now part of the repository as the canonical source. All 11
  compile at 0 errors / 0 warnings from the repository location.
- **Changed:** `install.ps1` and `install.sh` now deploy that folder to
  `MQL5/Scripts/ForgeAI_Audit/`. MetaTrader only runs programs from
  `MQL5/Scripts`, so the repository copy cannot be executed in place; the
  installer bridges the two. `tests/README.md` states which copy is canonical.
- **Added:** `.gitattributes`. `install.sh` is fetched with
  `curl -fsSL ... | bash`, and a CRLF checkout would kill it with
  `$'\r': command not found`. Shell scripts are pinned to LF; PowerShell and
  MQL5 sources stay CRLF so the MetaEditor style survives a Linux checkout.
- **Fixed:** `PROJECT_BOARD.md` still pointed at
  `ForgeAI_MultiClass_Production_EA.mq5`, which no longer ships. It now points at
  `examples/MultiClassLSTM_EA.mq5`.


### Publication audit (MQL5 article)

Six claims in the public documentation were false and are corrected here. They
were found by re-running everything instead of trusting the previous notes, which
is also the reason the evidence artifact below exists.

- **Fixed (documentation):** `FEATURE_STATUS.md` described `SecureIO` v3 as
  *AES-encrypted*. It is a SHA-256 counter-mode keystream with an HMAC-like
  authentication tag; the implementation was never AES, only the description.
  Corrected in `FEATURE_STATUS.md`, `README.md`, `docs/ARCHITECTURE.md` and
  `SECURITY.md`, each now also stating that the scheme does not resist a
  decompiled `.ex5`. `SECURITY.md` was rewritten around an explicit threat-model
  table (what is covered: copying, corruption, tampering; what is not:
  decompilation, strategy reverse-engineering) and no longer claims that
  persistence "prevents strategy decompilation".
- **Fixed (documentation):** `SECURITY.md` and `FEATURE_STATUS.md` described the
  frozen inference path as "zero allocation". `CInferenceEngine::Freeze()`
  validates shapes once and reuses a pre-sized output buffer, but the layer
  forwards may still resize their own scratch vectors. Both documents now say
  allocation-light and point at `Bench_Inference.mq5` for measurement.
- **Fixed (documentation):** `AUDIT_REPORT.md` still reported "277 checks across
  eight audit scripts" and a single-run latency table. The totals are updated and
  the latency table is marked as historical, superseded by the three-run ranges in
  `docs/benchmarks.md`.
- **Fixed (documentation):** the audit total was published as 300 checks, built
  from partially recorded runs. Re-executed end to end on MT5 build 6230 x64 on
  2026-12-03, all eleven programs compiled at 0 errors / 0 warnings immediately
  before the run: `Audit01` 70, `Audit02` 45, `Audit03` 90, `Audit04` 21,
  `Audit05` 9, `Audit06` 8, `Audit07` 14, `Audit08` 14, `Audit09` 23,
  `Audit10` 141, `Bench_Inference` 15 = **450 checks, 0 failures**. The old
  per-suite figures for `Audit06` (10), `Audit07` (12) and `Audit08` (20) were
  wrong, and `Audit10` was missing from the total entirely.
- **Fixed (documentation):** `docs/benchmarks.md` quoted a single run per
  architecture and claimed that differences under ~5% were noise. Three runs of
  the same binary on the same host spread by 20–32%. The page now publishes the
  three runs side by side and a min–max range for every architecture; the "5%"
  claim is deleted, not softened.
- **Fixed (documentation):** the article draft quoted a 61.4% test accuracy with
  a 58.2% majority-class baseline. No script, dataset snapshot or log backed it,
  so it was removed rather than reworded. The article now explains why it is not
  published and tells the reader to measure their own baseline.
- **Fixed (article code):** the split snippet called `matrix::GetRow` /
  `matrix::SetRow`, which do not exist on the native MQL5 `matrix` type (it is
  `Row(i)` to read and `Row(vector, i)` to write), and the persistence snippet
  called `SaveToFile`, which is `SaveWeights`. The article also referenced
  `CDataPipeline::CreateWindows`, which does not exist; it now names the helpers
  that do (`COutOfSampleScaler`, `CZScoreNormalizer`, `CMinMaxNormalizer`,
  `CDataPipelineUtils::AssertNoLookAheadTime`, `TestOverfitOneBatch`).
- **Added:** `tests/ArticleSnippetCheck.mq5` compiles **and runs** every code
  block from `docs/mql5_article_draft.md` against the real API, so the article
  cannot silently drift from the library. Verified on 2026-12-03: 0 errors,
  0 warnings, and a full run producing a trained model, frozen inference whose
  probabilities sum to 1.0, both persistence paths returning `true`, and
  `CPurgedKFold::Split` returning 5 folds.
- **Added:** `AuditHarness.mqh::AuditEnd()` appends one line per suite to
  `MQL5/Files/ForgeAI_Audit_Matrix.txt` (append-only, never truncated), so the
  whole matrix can be handed to a reviewer as a single artifact instead of a
  claim. Documented in `tests/README.md`.
- **Added:** `docs/mql5_article_draft.md` sections *"What is actually verified
  here"* (the 450-check table and the bugs the suite caught) and *"How to judge
  any ML library in MQL5 — including this one"* (nine checkable criteria plus an
  explicit list of what ForgeAI does not claim).
- **Added:** `examples/MultiClassLSTM_EA.mq5` — the official example EA and the
  finished version of the article's pipeline: 4 relative features, 3-class labels
  with a horizon, chronological split with a purge gap, `COutOfSampleScaler`
  fitted on the training segment only, LSTM → Dense → Dense → Softmax, early
  stopping, frozen inference, and model + scaler persisted together so a restart
  can reload both. Every order carries a stop loss and a take profit, and it holds
  at most one position — it is not a grid.
- **Added (behaviour):** the example refuses to trade a model that does not beat
  the majority-class baseline on unseen bars, and re-validates a loaded model
  rather than trusting the file. Verified in the Strategy Tester, EURUSD H1,
  2026.11.01–2026.12.01: accuracy 44.47% vs baseline 45.57% (edge −1.09 pp),
  warning printed, **0 trades**. The first build printed the warning but traded
  anyway; that inconsistency was found by running it and is fixed.
- **Added (API):** `COutOfSampleScaler::Mean()`, `Std()` and `SetMeanStd()` in
  `utils/DataPipeline.mqh`. Without them a fitted scaler could not be persisted,
  so an EA could reload weights but not the normalisation they were trained with —
  a silent way to make live predictions disagree with training. Found while
  writing the example.
- **Changed (scope):** the repository no longer ships or references any trading
  strategy. `Experts/ForgeAI/` (13 EAs, several without a stop loss and with
  position accumulation up to hundreds of entries) was untracked from the MQL5
  repository with `git rm -r --cached` — the files stay on the author's disk, they
  are just no longer versioned — and a `.gitignore` now excludes
  `Experts/ForgeAI/`, `*.ex5` and `*.log`. `README.md`, `docs/getting-started.md`
  and the article point at `examples/` instead. Shipping those EAs next to a
  framework positioned on engineering rigour was a credibility problem: a reviewer
  reads "no SL, 300 positions per signal" and concludes the framework is
  grid-martingale tooling.

### Added
- `rl/KNNQLearning.mqh`: `CKNNQLearning`, a non-parametric continuous Q-Learning engine. Each state is stored as a prototype in a bounded memory (`max_capacity`, eviction by least-recently-used / least-visited), and the Q-values of an unseen state are interpolated from its `k` nearest neighbours with a selectable kernel (`KNN_KERNEL_INVERSE_DISTANCE`, `KNN_KERNEL_GAUSSIAN`, `KNN_KERNEL_UNIFORM`). `SelectAction` accepts a per-call policy override (`RL_POLICY_EPSILON_GREEDY`, `RL_POLICY_SOFTMAX`, `RL_POLICY_GREEDY`); `Update` applies a weighted Bellman TD step over the neighbours (`alpha`, `gamma`, `is_terminal`) and creates a new prototype when the closest neighbour is farther than the novelty threshold. Includes epsilon decay towards `epsilon_min` and binary `Save`/`Load` (`FAIQ` v1.00 header, dimension-checked on load). Exposed through `ForgeAI.mqh`.
- `tests/TestKNNQLearning.mq5`: 13 deterministic checks for the RL module — init validation, zero Q-values on empty memory, exact single-node interpolation, K/weight normalisation, greedy and softmax action selection, terminal vs bootstrapped targets, novelty-driven prototype creation, binary round-trip, LRU capacity cap and epsilon decay. No assertion depends on `MathRand()`. The body lives in `RunKNNQLearningSuite()`; define `FORGEAI_TEST_NO_ENTRY` before including the file to drive it from an EA harness.
- `utils/DatabaseManager.mqh`: `TradeMemory.Timeframe` column plus an idempotent `ALTER TABLE` migration for legacy databases, `LogTrade(ticket, symbol, timeframe, confidence, price)` (the previous 4-argument overload is preserved and forwards an empty timeframe), `GetAvgConfidence(symbol, timeframe = "", winners_only = false)` and `GetSymbolTimeframeStats(symbol, timeframe, total, winRate, profit, avgConf)`. Also removed the MQL4-era `#property strict`, which MQL5 ignores.
- `layers/Bidirectional.mqh`: `CBidirectionalLSTM` and `CBidirectionalGRU`, built on a shared `CBidirectionalBase` wrapper. Each direction is an independent `CLSTMLayer`/`CGRULayer` with its own weights, parameters and optimizer state; the wrapper only reverses the time axis on the input, re-orders the backward output to the original time order, concatenates `[forward_t | backward_t]`, and sums the two directions' input gradients on `Backward`. Output size is `2H` (`2H` last-state concat) or `T*2H` with `returnSequences`.
- `Audit09_Bidirectional.mq5`: suite for the new layers (23 checks).
- `tools/ci/run_audits.ps1`: CI runner. Stage 1 compiles every ForgeAI program through `metaeditor64.exe /compile` and fails unless each reports `0 errors, 0 warnings`; stage 2 optionally runs each suite through a terminal startup config and parses the harness summary. Writes `artifacts/ci/summary.json` and returns a non-zero exit code on any failure.
- `.github/workflows/forgeai-ci.yml`: static job (Python syntax, FSS schema, required docs) plus a Windows compile gate that activates when the repository variable `METAEDITOR_PATH` is set.
- `docs/ci.md`: how to run the gate locally and in CI, and why stage 2 refuses to run when another terminal instance is open.

### Fixed
- `utils/DatabaseManager.mqh`: the header had **no include guard**. Any program that included it twice, or that included it after `ForgeAI.mqh`, hit a redefinition error. It now uses `FORGEAI_DATABASEMANAGER_MQH`, and the stray `#property copyright` (a program property inside an include) was removed.
- `feedback/ChampionChallenger.mqh`: with `PROMOTE_BY_WINRATE` the challenger could **never** be promoted - the branch computed the Sharpe ratio, compared nothing, and left `promote = false`, so every evaluation rolled back to the champion. The win-rate criterion now measures the fraction of positive PnL samples, the Sharpe criterion treats an unmeasured champion as "no reference" instead of `0.0` (which made `ratio > 0` the only way to ever promote), and the dead `m_championSharpe = m_championSharpe;` self-assignment is gone. On promotion the champion's loss / win-rate / Sharpe are updated to the challenger's, so the next comparison is against the model that is actually live.
- `feedback/ReplayBuffer.mqh`: `SaveToFile`/`LoadFromFile` **dropped the anchor experiences** (and forced `isAnchor = false` on load), so anchored ground truth silently disappeared after a restart. Anchors are now written as an optional trailing block: readers ignore it when absent, so files written by older builds still load, and new files keep working with older readers that stop after the online block.
- `feedback/ReplayBuffer.mqh`, `rl/KNNQLearning.mqh`: removed vestigial `#include "../core/Tensor.mqh"`. Neither module uses `CTensor`; the dependency only existed to pull in legacy code.
- `feedback/ChampionChallenger.mqh`, `validation/WalkForwardEngine.mqh`, `feedback/AutoFeedback.mqh`: the guards used `CheckPointer(x) != POINTER_DYNAMIC`, which rejects a model declared on the stack (`CSequential model; ... Init(&model, ...)`) even though the caller keeps ownership and the pointer is perfectly valid. `Audit07_FinancialML` failed exactly there (13/14) the first time it was ever executed. Relaxed to `== POINTER_INVALID`, so heap and automatic objects are both accepted; ownership is still the caller's and ForgeAI never deletes a model it did not create.

### Changed
- `ForgeAI.mqh` is now an explicit module map: numbered sections, `FORGEAI_VERSION_MAJOR/MINOR/PATCH` + `FORGEAI_VERSION_STRING` as the single source of truth for the version, and a clearly separated `LEGACY` block for `CTensor`/`MatrixOps` (still included so old user code compiles, but documented as superseded by `vector`/`matrix`).
- `docs/ARCHITECTURE.md` added: scope, dependency direction, one-entry-point rule, naming and persistence conventions, and the list of what does **not** belong to the library.
- `docs/forgeai_studio_architecture.md` moved to `docs/roadmap/` with a scope banner, so the visual-builder product vision is no longer confused with the library contract.
- `tests/README.md` added: one canonical test tree, how to compile and run a suite, and the inventory of suites.

### Added
- `Scripts/ForgeAI_Audit/Audit10_Coverage.mq5`: **141 deterministic checks** for the modules that had no suite of their own - `CMinMaxNormalizer`, `CZScoreNormalizer`, `COutOfSampleScaler`, `DataUtils`, `CInferenceEngine`, `CReplayBuffer` (including the anchor round-trip that exposed the bug above), `CChampionChallenger`, `CDatabaseManager` (SQLite trade memory + agent state), `CPurgedKFold` (purge/embargo boundaries and fold partition), `CWalkForwardEngine`, the three LR schedulers, `CModelCheckpoint`, the financial/categorical metrics, and plain + encrypted persistence (right secret, wrong secret, wrong label, architecture mismatch).

### Verified
- Suite execution matrix on MT5 build 6230 (x64), 2026-12-03, EURUSD M15, all eleven programs compiled at 0 errors / 0 warnings immediately before the run: `Audit01` 70/70, `Audit02` 45/45, `Audit03` 90/90, `Audit04` 21/21, `Audit05` 9/9, `Audit06` 8/8, `Audit07` 14/14 (13/14 before the `POINTER_DYNAMIC` fix), `Audit08` 14/14, `Audit09` 23/23, `Audit10` 141/141, `Bench_Inference` 15/15. **450 checks, 0 failures.** The per-suite verdicts are appended by `AuditHarness.mqh` to `MQL5/Files/ForgeAI_Audit_Matrix.txt`, an append-only artifact a reviewer can regenerate and diff.
- `TestKNNQLearning`: **13/13 checks, 0 failures** (first real execution of the RL module).
- Not re-executed in this pass: `TestTensor` and `TestActivations` (no suite entry in the terminal program base after the swap workaround stopped being honoured; both compile with 0 errors / 0 warnings, and the four native activations are covered by `Audit01` section A3).
- `Bench_Inference` extended to **15/15 checks** with BiLSTM and BiGRU topologies (10x4 -> 2x16 -> 3). **Latencies are now published as three-run ranges, not single best values**: dense 1.20-1.58 µs, LayerNorm+Attention 2.26-2.76 µs, Conv1D 3.19-4.08 µs, LSTM 10.89-14.16 µs, GRU 11.26-13.54 µs, BiLSTM 21.78-25.30 µs, BiGRU 22.37-27.21 µs, training 27-43 ms for 3 epochs x 2,000 samples (MT5 build 6230, 16 cores). Three consecutive runs of the same binary on the same host spread by 20-32%, so the previous "differences under ~5% are noise" note in `docs/benchmarks.md` was wrong and has been replaced. A bidirectional pass costs ~2x its unidirectional counterpart, as expected from two independent stacks.
- `Audit09_Bidirectional`: **23/23 checks, 0 failures** on MT5 build 6230 (x64): shapes `2H` / `T*2H`, output finiteness, direction-halves wiring (`maxDiff = 0`), `dW` of both directions vs central differences (`relErr` `0.0`–`2e-7`), `dInput` vs central differences, `returnSequences` BPTT, BiLSTM sine-wave fit (`0.698805 → 0.000472`) and bit-exact binary persistence.
- Regression: `Audit01`–`Audit04` recompiled with 0 errors / 0 warnings; `Audit05`–`Audit08` syntax-checked clean after the `ForgeAI.mqh` include change.

### Notes
- The two test premises worth remembering: (1) reversed input does **not** swap output halves, because the two directions have independent weights — the wiring is verified against the inner layers instead; (2) weight-gradient checks must compare against a *gradient-weighted* loss (`sum(g[k]*out[k])`), not a plain output sum.
- `tools/ci/run_audits.ps1` and the workflow were authored but not executed in the authoring session (no shell tool available, terminal in use); their first real run is the acceptance test.

## [0.6.1] — 2026-12-01

### Fixed
- `CGRULayer::Forward`: the reset gate was computed and cached but **never applied** to the candidate state, which was taken from the un-gated projection. `r` had no influence on the output, so its analytic gradient was non-zero while the finite-difference gradient was exactly `0.0`. The candidate is now `h~ = tanh(W_h * [r ⊙ h_{t-1}; x_t] + b_h)`, matching the documented GRU and `Signature()`/`SaveWeights()` layout.
- `CGRULayer::Backward`: approximate BPTT replaced with the exact recurrence. The reset-gate delta now includes the cross-terms `sum_k dh_c_raw_k * W_h[k][j]`, and `dh_next` receives the contribution of all three gates (`W^T * deltas`) plus the correct `r` scaling of the candidate's recurrent input. Gradient check now agrees with finite differences to `relErr = 0.00000000`.
- `Audit05_Recurrent.mq5` did not compile (3 errors): `CSequential::Fit` called with 6 arguments (the matrix overload takes `batchSize, epochs, valFraction`), `matrix::GetRow` does not exist (now `matrix::Row`), and the version property. The suite is now compiled and run, and its 9 checks pass (a GRU sequence-learning test was added because the fix changes training dynamics).
- `Bench_Inference.mq5` did not compile (1 error): `CAttentionLayer(16, 10, 4, "attn")` passed 4 arguments to a 1-argument constructor, `CLayerNorm(4, "norm")` passed `4` as `eps`, and `outputVec` was read before initialisation.
- `#property version` in `Audit05`, `Audit06`, `Audit07` and `Bench_Inference` produced the MetaEditor warning "incompatible with MQL5 Market". All audit scripts now use `"1.00"` (the `xxx.yyy` form the Market requires); the semantic version of the library lives in README/CHANGELOG.

### Added
- `Bench_Inference.mq5`: environment header (terminal build, CPU cores, RAM, OpenCL availability) and a training-throughput measurement, so every published number is reproducible and attributed to hardware.
- `docs/benchmarks.md`: rewritten with measured values instead of placeholders.

### Verified
- `Audit05_Recurrent`: 9/9 checks, 0 failures (LSTM y GRU `dW` relErr `< 1e-8`, aprendizaje de secuencias con ambos recurrentes, persistencia binaria bit-exact).
- `Bench_Inference`: 11/11 checks on MT5 build 6230, x64, 16 cores (1.23 µs dense MLP, 10.82 µs LSTM, 11.69 µs GRU, 3.49 µs Conv1D, 2.22 µs LayerNorm+Attention, 28.1 ms for 3 epochs x 2000 samples).

### Changed
- GRU inference is ~10-30% slower than before the fix (one extra projection per timestep) because the reset gate is now actually applied. Correctness takes precedence over the previous micro-benchmark.

## [0.6.0] — 2026-11-29

### Added
- `LayerNorm.mqh`: `CLayerNorm` feature-wise normalisation with trainable `gamma`/`beta`.
- `AttentionLayer.mqh`: `CAttentionLayer` scaled 1D self-attention (`W_Q`, `W_K`, `W_V`, `W_O`).
- `Schedulers.mqh`: `CCosineAnnealingLR`, `CReduceLROnPlateau`, `CStepLR`.
- Gradient clipping (`CLIP_BY_VALUE`, `CLIP_BY_NORM`) in `CSequential::Fit`.
- Class weighting in `CCategoricalCrossEntropy` for imbalanced BUY / SELL / HOLD targets.
- `Audit08_v060.mq5`: suite for LayerNorm, Attention, schedulers, clipping and class weights.

## [0.5.0] — 2026-11-29
### Added
- `FinancialMetrics.mqh`: Dedicated Quantitative Financial ML metrics (`CSharpeRatio`, `CSortinoRatio`, `CMaxDrawdown`, `CProfitFactor`, `CExpectancy`, `CRecoveryFactor`).
- `WalkForwardEngine.mqh`: `CWalkForwardEngine` for time-series out-of-sample evaluation (sliding and expanding chronological windows) to prevent look-ahead bias and overfitting.
- `ChampionChallenger.mqh`: `CChampionChallenger` safeguard manager supporting model weight snapshots, rollbacks, and champion promotion criteria (Loss, WinRate, Sharpe).
- `Audit07_FinancialML.mq5`: Suite 7 verifying quantitative financial metrics, walk-forward splits, and model promotion/rollback.
- `CLSTMLayer`: Long Short-Term Memory recurrent layer with full BPTT (Backpropagation Through Time) gradient calculation across input sequence windows. Supports returnSequences = true/false and forget gate bias initialization.
- `CGRULayer`: Gated Recurrent Unit recurrent layer with reset/update gates and reduced parameter footprint.
- `CConv1DLayer`: 1D sliding-window temporal convolution layer with stride and VALID/SAME padding support.
- `CMaxPool1DLayer`: 1D temporal max pooling layer for sequence downsampling with max index gradient routing.
- `CModel`: Functional API for building non-sequential, multi-input and multi-output Directed Acyclic Graph (DAG) deep learning models.
- `ForgeAI_MultiClass_Production_EA.mq5`: Production multi-class trading EA (BUY / SELL / HOLD) integrating `CLSTMLayer`, `CSoftmaxLayer`, `CCategoricalCrossEntropy`, `CInferenceEngine` (< 2us tick latency), and `CReplayBuffer`.
- `Audit05_Recurrent` and `Audit06_ConvAndFunctional` test suites verifying gradients against finite-difference checks.

## [0.4.2] — 2026-11-29
### Added
- `CSoftmaxLayer`: softmax output layer with the full Jacobian-vector product in
  `Backward` (`dL/dz_i = y_i * (g_i - sum_j g_j y_j)`), so it composes correctly
  with any loss instead of the fused-only `AF_SOFTMAX` path inside `CDenseLayer`.
- `CCategoricalCrossEntropy`: multi-class cross-entropy with label-mass
  normalisation and an epsilon-clamped logarithm.
- `CCategoricalAccuracy`: argmax accuracy for multi-class heads. `CAccuracy` is
  unchanged (binary/elementwise, equivalent to Keras binary accuracy).
- `CSequential::SetTemporalSplit()` / `TemporalSplit()`: chronological
  train/validation partition (validation always takes the last samples) to avoid
  look-ahead leakage on time series.

### Fixed
- `CDenseLayer::Forward`: a non-finite pre-activation (NaN/Inf feature or
  overflow) is now sanitised to 0.0 with a single warning per layer instead of
  propagating NaN into the prediction signal.
- `CReplayBuffer::GetBalancedMatrices`: the stratum of a closed trade used
  `pnl > 0 || label >= 0.5`, so a losing SELL (label 1.0 = "price went up") was
  counted as a winner and the SELL_LOSS stratum stayed empty. The stratum now
  follows `pnl` when available and the direction-relative label otherwise.
- `DataUtils::ShuffleIndices`: an undimensioned index array raised
  "array out of range"; the destination is now sized defensively.
- `#property version` uses `"0.42"` (the `xxx.yyy` form the MQL5 Market
  requires); the semantic version of this release is 0.4.2.

### Verified
- Audit suites `ForgeAI_Audit` (Audit01..Audit04): 226 checks, 0 failures.
  Includes finite-difference gradient checks, closed-form optimiser checks,
  OLS/IRLS/Newton external cross-checks, persistence and encryption tests, and a
  latency/throughput benchmark.

## [0.4.1] — 2026-11-19
### Fixed
- `CFiniteDifferenceChecker::CheckGradientSingle` re-evaluaba solo la raiz del grafo: el gradiente
  numerico era incorrecto en grafos de mas de un nivel. Se agrega `CTapeGraph::Forward()`.
- `CReplayBuffer`: `GetMatrices`/`GetBalancedMatrices`/`GetMixedMatrices` usaban `m_buffer[0]` como
  referencia de tamano de features y podian provocar "array out of range" con experiencias de distinta
  dimension. Ahora se descartan las entradas incompatibles y se acota `anchorRatio` a (0, 0.90].
- `LoadFromFile` valida `count` y `featSize` antes de reservar memoria.
- `CAdamW::Update` ponia los pesos a 0 cuando un paso producia NaN/Inf; ahora el peso conserva su valor.
  `CAdam` aplica la misma guarda (antes propagaba NaN).
- `CAutoFeedback`: `% m_saveInterval` con intervalo 0 abortaba el programa; `entryPrice` usaba ASK
  tambien para ventas; el rollback comparaba perdidas sin proteger `baseLoss ~ 0`; se descartan
  features con dimension distinta a la entrada del modelo.
- `CreateWindows`/`TrainValSplit`/`Normalizer::Fit` con series vacias o ventana mayor que la serie.
- `MSE`, `MAE`, `BCE`, `Accuracy`, `RSquared` con vectores vacios o de distinto tamano.
- `CDropoutLayer::Backward` podia reutilizar la mascara de una pasada de inferencia.
- `CDenseLayer` valida la forma de entrada/salida en `Forward`/`Backward` (aviso unico).

### Added
- `CSequential::EvaluateMetric()`, `MetricName()`, `Verbose()`, `OutputSize()`; la metrica compilada
  aparece en la linea de epoch cuando hay validacion.
- `CTensor::Sum()`, `Mean()`, `CopyFrom()`; `Add`/`FromArray` devuelven `bool`.
- Accesores `IsFitted()/Min()/Max()/Mean()/Std()` en los normalizadores y `InputSize()` en `CDenseLayer`.

### Changed
- Mensajes de journal sin emojis (la pestana Experts del terminal no los representa).

## [0.1.0-alpha] — 2025-01-01
### Added
- Initial release
- CTensor class (1-D and 2-D)
- CMatrixOps (forward/backward matrix helpers)
- CActivations: Linear, ReLU, Leaky ReLU, Sigmoid, Tanh, ELU, Softmax
- CDenseLayer (fully connected)
- CDropoutLayer (inverted dropout)
- CSequential model
- CAdam, CSGD, CRMSProp optimizers
- CMSE, CMAE, CBinaryCrossEntropy losses
- CAccuracy, CRSquared metrics
- CEarlyStopping, CModelCheckpoint callbacks
- CMinMaxNormalizer, CZScoreNormalizer
- CreateWindows utility for sliding-window feature engineering
- SimpleSignalEA example
- Unit tests for Tensor and Activations
