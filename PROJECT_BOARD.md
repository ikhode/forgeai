# ForgeAI Master Project Management Board

**Native Machine Learning Infrastructure for MQL5**
*Living Execution & Kanban Tracker across Sprints 1–13*

---

## Executive Summary & Board Overview

| Metric | Count |
|---|---|
| **Total Sprints** | 14 Sprints |
| **Completed Tasks** | 41 Tasks `[x]` |
| **In Progress Tasks** | 0 Tasks `[/]` |
| **Testing Tasks** | 0 Tasks `[?]` |
| **Backlog Tasks** | 2 Tasks `[ ]` |
| **Total Audit Checks (author's record)** | **300 / 300 passed** (registro histórico del autor, no reproducido en este repositorio) + `Bench_Inference` 15/15 (registro histórico) |
| **Audit scripts compiling clean (author's record)** | **9 / 9**, 0 errors, 0 warnings each (registro histórico, no reproducido aquí) |

> **Estado de las cifras.** Ninguna cifra de checks de esta tabla se ha reproducido en este repositorio. Son registros históricos del autor, anteriores a la versión 0.9.0-rc1. Para una cifra vigente hay que ejecutar `tools/ci/run_audits.ps1` en MetaTrader 5 y tomar `summary.json` y las líneas `AUDIT SUMMARY` de esa ejecución.
>
> **Metrics correction (2026-12-01, historical).** The previous summary claimed 31 completed
> tasks, 7 backlog tasks and 278 audit checks. Recounting the board itself gives
> 29 completed + 1 backlog before Sprint 12, and `Audit05_Recurrent` really runs
> **9** checks (not 10), so the suite total is **277** (70 + 45 + 90 + 21 + 9 + 10
> + 12 + 20). These are the author's recorded figures from that date, not results reproduced here.

---

## Kanban Columns

- `[x]` **Done**: Fully implemented, compiled, audited, and documented.
- `[/]` **In Progress**: Active execution in progress.
- `[?]` **Testing**: Implementation complete, undergoing verification and stress testing.
- `[ ]` **Backlog**: Queued for upcoming sprint cycles.

---

## SPRINT 1 — Audit & Verification (Fase 0)

> **Objective:** Establish single source of truth across code, README, website, and roadmap.

- `[x]` **TASK-101: Codebase Audit & Module Inventory**
- `[x]` **TASK-102: Create `FEATURE_STATUS.md` Truth Matrix**
- `[x]` **TASK-103: Synchronize README & Web Claims**

---

## SPRINT 2 — Core Stability & Architecture (Fase 1)

> **Objective:** Absolute mathematical stability, zero NaN/Inf leakage, defensive parameter guards.

- `[x]` **TASK-201: Defensive Memory Bounds & Index Guards in `CTensor`**
- `[x]` **TASK-202: Numerical Stability Guards in `MathOps.mqh`**
- `[x]` **TASK-203: Zero-Allocation Tensor Pool for Hot-Path Inference**

---

## SPRINT 3 — Testing & Verification Suites (Fase 2)

> **Objective:** Comprehensive xUnit-style test harness verifying gradient backprop against finite differences.

- `[x]` **TASK-301: Core Numerics & Loss Test Suite (`Audit01_Core.mq5`)**
- `[x]` **TASK-302: Recurrent Layers BPTT Suite (`Audit05_Recurrent.mq5`)**
  - **Evidence:** compiles 0 errors / 0 warnings; **9/9 checks pass** (LSTM `dW` relErr `1e-8`, GRU `dW` relErr `< 1e-8`, LSTM and GRU sine-wave sequence learning, binary persistence bit-exact).
  - **Note:** before v0.6.1 this script did not compile at all (3 errors), so the row was previously unverified. Repairing it exposed a real GRU defect (TASK-1202).
- `[x]` **TASK-303: Conv1D & Functional DAG Model Suite (`Audit06_ConvAndFunctional.mq5`)**
  - **Evidence:** recompiled 0 errors / 0 warnings after the v0.6.1 GRU fix; 10/10 checks.

---

## SPRINT 4 — Performance & Benchmarking (Fase 7)

> **Objective:** Measure and document microsecond-level tick latency and retraining throughput.

- `[x]` **TASK-401: Benchmark Suite (`Bench_Inference.mq5`)**
  - **Evidence:** 11/11 checks. Measures 5 inference topologies plus training throughput, and prints the hardware it ran on. Compiles 0 errors / 0 warnings.
- `[x]` **TASK-402: Hardware & Build Benchmark Matrix (`docs/benchmarks.md`)**
  - **Evidence:** rebuilt with **measured** values (1.234 µs dense / 10.818 µs LSTM / 11.685 µs GRU / 3.494 µs Conv1D / 2.223 µs LayerNorm+Attention; 28.1 ms for 3 epochs x 2,000 samples) on MT5 build 6230, x64, 16 cores, 16 GB RAM. The previous table contained unmeasured placeholder figures.

---

## SPRINT 5 — Developer Experience & Quickstart (Fase 3 & 4)

> **Objective:** Enable new MQL5 developers to deploy their first model in under 10 minutes.

- `[x]` **TASK-501: Multi-Class Production EA Example** — originally `ForgeAI_MultiClass_Production_EA.mq5`, superseded in 0.7.0 by `examples/MultiClassLSTM_EA.mq5` (same pipeline, mandatory SL/TP, one position, model + scaler persistence, and a guard that disables trading when the model does not beat the majority-class baseline).
- `[x]` **TASK-502: Automated Release Zip Packager Script (`build_release.ps1`)**
- `[x]` **TASK-503: Step-by-Step 10-Minute Quickstart Tutorial (`docs/getting-started.md`)**

---

## SPRINT 6 — Financial ML & Quantitative Toolbox (Fase 5)

> **Objective:** Build industry-standard financial machine learning tools natively inside MQL5.

- `[x]` **TASK-601: Quantitative Financial Metrics (`FinancialMetrics.mqh`)**
- `[x]` **TASK-602: Time-Series Out-of-Sample Walk-Forward Engine (`WalkForwardEngine.mqh`)**
- `[x]` **TASK-603: Financial ML Audit Suite (`Audit07_FinancialML.mq5`)**

---

## SPRINT 7 — Model Builder & Developer UI (Fase 6)

> **Objective:** Visual drag-and-drop web builder generating clean MQL5 code with JSON import/export.

- `[x]` **TASK-701: Visual Architecture Graph Builder in Website (`website/`)**
- `[x]` **TASK-702: Automatic MQL5 Code Generator from JSON Architecture Schema**

---

## SPRINT 8 — Releases, CI/CD & Distribution (Fase 8)

> **Objective:** Official semantic version releases with automated GitHub asset deployment.

- `[x]` **TASK-801: Version Alignment (`v0.6.0`)** — current release `v0.6.1`.
- `[x]` **TASK-802: Community Distribution Script (`deploy_community.ps1` & `build_release.ps1`)**

---

## SPRINT 9 — Open Source Community & Governance (Fase 11)

> **Objective:** Community guidelines, issue templates, and contributor onboarding.

- `[x]` **TASK-901: Contribution Guidelines (`CONTRIBUTING.md`)**
- `[x]` **TASK-902: Issue Templates & Security Policy (`SECURITY.md`)**

---

## SPRINT 10 — Brand, Showcase & Technical Marketing (Fase 12)

> **Objective:** High-visibility technical tutorials, visual demos, and MQL5 articles.

- `[ ]` **TASK-1001: Animated Visual GIF Demos of Terminal Retraining**
  - **Blocked:** no binary asset pipeline in this repository; the README references `docs/demo.gif`, which must be recorded from a live terminal session.
- `[x]` **TASK-1002: Technical Article for MQL5.com CodeBase (`docs/mql5_article_draft.md`)**

---

## SPRINT 11 — Advanced ML & Research Roadmap (Fase 13)

> **Objective:** Next-generation architecture components after core stabilization.

- `[x]` **TASK-1101: Layer Normalization (`CLayerNorm`)**
  - **Priority:** P1
  - **Status:** Done `[x]` (Verified in `Audit08_v060.mq5`)
- `[x]` **TASK-1102: Multi-Head / 1D Self-Attention Layer (`CAttentionLayer`)**
  - **Priority:** P1
  - **Status:** Done `[x]` (Verified in `Audit08_v060.mq5`)
- `[x]` **TASK-1103: Learning Rate Schedulers (`Schedulers.mqh`)**
  - **Priority:** P1
  - **Status:** Done `[x]` (Verified in `Audit08_v060.mq5`)
- `[x]` **TASK-1104: Gradient Clipping (`CLIP_BY_VALUE`, `CLIP_BY_NORM`)**
  - **Priority:** P1
  - **Status:** Done `[x]` (Verified in `Audit08_v060.mq5`)
- `[x]` **TASK-1105: Class Weighting in `CCategoricalCrossEntropy`**
  - **Priority:** P1
  - **Status:** Done `[x]` (Verified in `Audit08_v060.mq5`)

---

## SPRINT 12 — Reproducibility & Defect Herding (v0.6.1)

> **Objective:** Make every published claim reproducible from a clean terminal: scripts must compile, suites must run, and numbers must be measured.

- `[x]` **TASK-1201: Repair & Run `Audit05_Recurrent.mq5`**
  - **Status:** Done `[x]` — `Fit(X,Y,16,50,0.0,false)` called a 5-argument overload with 6 arguments; `matrix::GetRow` does not exist (now `matrix::Row`); `#property version` was Market-incompatible.
  - **Evidence:** 0 errors, 0 warnings, 9/9 checks pass (a GRU sequence-learning test was added because the fix changes training dynamics).
- `[x]` **TASK-1202: `CGRULayer` Reset Gate & BPTT Correctness**
  - **Status:** Done `[x]` — the reset gate was computed and never applied (the candidate used the un-gated projection), so `r` had zero influence on the output and its finite-difference gradient was `0.0` while the analytic gradient was `0.0042`. Backward was also missing the cross-terms through `W_r`/`W_z`/`W_h` and the `r` scaling of the candidate's recurrent input.
  - **Evidence:** `Audit05` GRU gradient check goes from `FAIL relErr=1.0` (before the forward fix) and `FAIL relErr=2.5e-2` (forward fixed, backward still approximate) to **`PASS relErr=0.00000000`**.
  - **Cost:** GRU inference is ~10–30% slower (`9.06 µs` → `11.69 µs`) because the gate is now actually applied. Correctness over micro-benchmarks.
- `[x]` **TASK-1203: Repair `Bench_Inference.mq5` & Measure Everything**
  - **Status:** Done `[x]` — `CAttentionLayer(16,10,4,"attn")` passed 4 arguments to a 1-argument constructor, `CLayerNorm(4,"norm")` passed `4` as `eps`, `outputVec` was read before initialisation.
  - **Evidence:** 0 errors, 0 warnings, 11/11 checks; adds a hardware header and a training-throughput measurement.
- `[x]` **TASK-1204: Documentation Truth-Sync (`README`, `CHANGELOG`, `FEATURE_STATUS`, `archivos.md`, `docs/benchmarks.md`)**
  - **Status:** Done `[x]` — version badge 0.5.0 → 0.6.1, "six suites" → eight (Audit08 was missing from the README table), 246 → 277 checks, broken `docs/audit_logs/v0.5.0.txt` link removed, benchmark placeholders replaced with measured values, `archivos.md` catalogue brought from v0.5.0 to v0.6.0 (LayerNorm, Attention, Schedulers, FinancialMetrics, WalkForward, ChampionChallenger, Bench harness were all undocumented).

---

## SPRINT 13 — v0.9.0 Planned Work (Fase 14)

> **Objective:** Mirror `ROADMAP.md` "Version 0.9.0 (Planned)" inside the master board so the backlog is tracked in one place.

- `[ ]` **TASK-1301: OpenCL Acceleration Exploration**
  - **Priority:** P2 — optional GPU matrix buffers for large training batches. `TERMINAL_OPENCL_SUPPORT` reports `no` on the reference machine.
- `[x]` **TASK-1302: Bidirectional Recurrent Layers (`CBidirectionalLSTM`, `CBidirectionalGRU`)**
  - **Priority:** P1 — depends on the v0.6.1 GRU correctness fix (done).
  - **Status:** Done `[x]` — `layers/Bidirectional.mqh` adds `CBidirectionalBase` plus the two wrappers. They do not duplicate gate math: each direction is a real `CLSTMLayer`/`CGRULayer` instance with its own weights, and the wrapper only reverses the time axis on input/output and sums the two input gradients. `OutputSize()` is `2H`, or `T*2H` with `returnSequences`. Weights and optimizer state serialise forward-then-backward, so `CSequential::SaveWeights`/`LoadWeights` keep working (signature `bilstm:bidir:...`).
  - **Evidence:** `Audit09_Bidirectional.mq5` compiles 0 errors / 0 warnings and runs **23/23 checks** (BiLSTM/BiGRU forward shape and finiteness, direction-halves wiring, `dW` for *both* directions against finite differences — `relErr` from `0.0` to `2e-7` — `dInput` against finite differences, `returnSequences` shape `T*2H` plus its BPTT, sine-wave learning `0.698805 → 0.000472`, binary persistence bit-exact).
  - **Cost:** a bidirectional pass costs two full recurrent passes; nothing is shared between directions by design.
- `[x]` **TASK-1303: Automated CI Benchmarking (MetaEditor CLI runner for the suites)**
  - **Priority:** P1 — the suites now compile, so a Windows runner can gate regressions; README still has no CI badge.
  - **Status:** Done `[x]` — `tools/ci/run_audits.ps1` compiles every ForgeAI program with `metaeditor64.exe /compile` (auto-discovers `Scripts/ForgeAI_Audit`, `tests/`, `examples/`), fails unless each report reads `0 errors, 0 warnings`, and writes per-program logs plus `artifacts/ci/summary.json`. Stage 2 optionally drives each suite through a terminal `[StartUp] Script=` config, waits for the harness `AUDIT SUMMARY` line and stores the log per suite; it refuses to run when another `terminal64.exe` instance owns the config. `.github/workflows/forgeai-ci.yml` runs a static job (Python syntax, `fss_schema.json`, required docs) on Ubuntu and the compile gate on `windows-latest` when the repository variable `METAEDITOR_PATH` is set. `docs/ci.md` documents both stages and the single-instance limitation.
  - **Evidence:** runner and workflow added; the compile gate is the same gate used manually in this session (all nine suites reported 0 errors / 0 warnings). Stage 2 and the workflow could not be executed from this session (no shell tool available, and the terminal is in use by the user), so their first real run is pending.
- `[x]` **TASK-1304: PyTorch / NumPy Weight Bridge (`tools/bridge/forgeai_weight_bridge.py`)**
  - **Status:** Done `[x]` — Bridge script for exporting PyTorch/NumPy trained weights to binary `.bin` and `.meta` files for instant execution in MQL5 without DLLs.
- `[x]` **TASK-1305: Benchmark the Bidirectional Layers**
  - **Status:** Done `[x]` — `Bench_Inference.mq5` gains BiLSTM and BiGRU topologies (10x4 -> 2x16 -> 3), so the harness now covers every layer type the library ships and the run count is 15 checks.
  - **Evidence:** 15/15 checks, 0 failures (MT5 build 6230, 16 cores, OpenCL `no`). Measured: dense 1.201 µs, LSTM 10.887 µs, GRU 11.258 µs, Conv1D 3.191 µs, LayerNorm+Attention 2.260 µs, BiLSTM 21.776 µs, BiGRU 22.368 µs, training 26.7 ms. Tables synced in `docs/benchmarks.md` and `README.md`.
  - **Note:** bidirectional cost is ~2x the single-direction layer by construction; there is no shared-weight shortcut.

---

## SPRINT 14 — v0.8.0 Kernel, Plugins & Promotion Integrity

> **Objective:** Give the framework a cross-cutting layer so modules stop duplicating
> identity, logging and validation, expose a stable extension surface for community
> plugins, and fix the promotion logic that could promote a worse model.

- `[x]` **TASK-1306: `core/Kernel.mqh` (layer 0)**
  - **Status:** Done `[x]` — `CForgeAIDiagnostics` (levels, per-code throttle, circular history, counters), `SForgeAIIdentity` (`Key()`, FNV-1a `Seed()`, `TimeframeName()`), `ForgeAI_BuildArtifactName`/`ForgeAI_ApplySeed`/`ForgeAI_SameSpace`, `SForgeAICheck`/`ForgeAI_Check`, `ForgeAI_InRange`/`ForgeAI_Finite`/`ForgeAI_SanitizeToken`. Depends only on `core/MathOps.mqh`, so it cannot create include cycles.
  - **Evidence:** `tests/TestKernel.mq5` compiles 0 errors / 0 warnings and covers identity, seed stability, artifact naming, throttle behaviour and validation helpers.
- `[x]` **TASK-1307: Community plugin API**
  - **Status:** Done `[x]` — `IForgeAIPlugin`, `IForgeAIFeatureProvider`, `SForgeAIPluginContext` and `CForgeAIPluginRegistry` (register by pointer, attach by `Priority()`/`Name()`, detach in reverse, capacity `FORGEAI_KERNEL_MAX_PLUGINS`, duplicate registration rejected). The registry never owns or deletes plugins; the context carries borrowed pointers only.
  - **Evidence:** `tests/TestKernel.mq5` (register/attach/detach, duplicate rejection, `CountByKind`, `Summary`).
- `[x]` **TASK-1308: `CChampionChallenger` v2**
  - **Status:** Done `[x]` — `Init()` resumes the persisted champion (real rollback after a restart) and `InitOverride()` keeps the v1 behaviour; verified loads; explicit metric presence (`m_hasChampion*`); `PROMOTE_BY_WINRATE` redefined as `ModelAccuracy()` on the holdout instead of PnL win-rate; dead `WinRate()` helper removed.
  - **Evidence:** `tests/TestKernel.mq5` (promotion/rejection, invalid-holdout rejection, champion resume) and `Audit07_FinancialML` still green.
- `[x]` **TASK-1309: `CRuntimeOptimizer` hardening**
  - **Status:** Done `[x]` — `ValidateDefinition()`, `AddParam()` validation (unique non-empty name, finite bounds, `min < max`, `step > 0`), `m_championValid` so an unmeasured champion is replaced deterministically, promotion threshold fixed for fitness ≤ 0 (absolute margin instead of a multiplier that lowered the bar), new accessors and `Reset()`, duplicated legacy accessors removed.
  - **Evidence:** `tests/TestKernel.mq5` (duplicate parameter rejected, `Reset()` keeps the definition and clears the champion).
- `[x]` **TASK-1310: MCP server aligned with the tree**
  - **Status:** Done `[x]` — version `0.8.0` from a single constant, layer/optimizer/metric lists corrected against the real classes (including `CMaxPool1DLayer` and `CBidirectionalLSTM`/`CBidirectionalGRU`), a missing comma and a duplicated list line in `handle_validate_fss` fixed, `kernel`/`capabilities`/`champion_challenger` blocks added, and the "zero allocation" claim replaced with "allocation-light".
  - **Evidence:** `python -m py_compile` clean.

- `[x]` **TASK-1311: Plugin documentation and reference consumer**
  - **Status:** Done `[x]` — `docs/plugins.md` states the contract (interfaces, attach order, ownership, schema safety, limits, PR checklist) and `examples/PluginFeatureDemo.mq5` proves it with a stateful `IForgeAIFeatureProvider`: duplicate registration rejected, `AttachAll` with a real context, `baseFeatures + FeatureCount()` validated against `CSequential::InputSize()`, ordered `DetachAll`.
  - **Evidence:** both compile at 0 errors / 0 warnings in the Stage 1 gate.
- `[x]` **TASK-1312: `tests/TestFeedback.mq5`**
  - **Status:** Done `[x]` — champion persisted → live weights moved → new model instance → `Init()` resumes the persisted champion (bit-exact), `InitOverride()` replaces it, invalid holdout rejected without counting, `RollbackToChampion()` restores. Plus `RegisterTrade` validation and `GetPnLHistory`.
  - **Evidence:** compiles 0/0 in Stage 1. Runtime execution of `tests/` is still manual (see TASK-1314).
- `[x]` **TASK-1313: Version consistency gate**
  - **Status:** Done `[x]` — `tools/ci/check_version.py` compares `ForgeAI.mqh` against the README badge, newest CHANGELOG heading, `SECURITY.md` and the MCP constant; wired as Stage 0 of `run_audits.ps1`.
  - **Evidence:** `VERSION GATE: OK (0.8.0 coherente en 4 declaraciones)` inside the full gate run.
- `[x]` **TASK-1315: `CReplayBuffer` audit + `tests/TestReplayBuffer.mq5`**
  - **Status:** Done `[x]` — found and fixed a silent learning freeze: `GetBalancedMatrices()` trained on the **oldest** `minCategory` samples per stratum, so once the ring buffer saturated the newest trades never reached `Fit()`. It now takes the most recent per stratum, and `GetMixedMatrices()` walks anchors newest-first instead of always reusing index 0.
  - **Evidence:** ejecutado de verdad (terminal cerrado, `.ex5` desplegado en `MQL5\Scripts\ForgeAI_Tests\`, `[StartUp] Script=...`): `== TestReplayBuffer: PASS (0 fallos) ==`, `== TestFeedback: PASS (0 fallos) ==`, `== TestKernel: PASS (0 fallos) ==`, `== PluginFeatureDemo: PASS (0 fallos) ==`. La primera ejecución destapó un segundo defecto real: `SetCapacity()` conservaba las filas **antiguas** al reducir la capacidad; corregido. Gate completo 24/24 OK.
- `[x]` **TASK-1316: `AddParam()` leia `isInt` antes de escribirlo (AUDIT-12)**
  - **Status:** Done `[x]` — `AddParam()` llamaba a `ClampValue()` (que consulta `isInt` para decidir si redondea) antes de asignar `isInt`. Como `ArrayResize` no inicializa los elementos nuevos de un array de structs, el byte heredado podia leerse como `true`: un `currentVal` de 0.5 se redondeaba a 1.0 y dos instancias identicas divergian (`first parameter keeps its current value`, `same input, same counters`). Ahora se escriben los seis campos (`name`, `minVal`, `maxVal`, `stepVal`, `isInt`, `currentVal`) antes de clampar, y `Audit12` gano cinco checks del contrato mixto entero/decimal.
  - **Evidence:** `Audit12_RuntimeOptimizer` **72/72 en tres ejecuciones consecutivas** (2026-12-05, MT5 build 6230 x64); tras el cambio se re-ejecutaron `Audit01` (70/0/1), `Audit07` (14/0) y `Audit10` (141/0). Total del gate: 613 checks, 0 fallos.
- `[x]` **TASK-1317: `Init()` no limpiaba la definicion -> fallo de init 32767**
  - **Status:** Done `[x]` — MT5 vuelve a llamar a `OnInit()` SIN reconstruir los globales
    (cambio de timeframe/simbolo, recompilacion, cambio de inputs). `CRuntimeOptimizer::Init()`
    reiniciaba contadores pero no `m_paramDefs`, asi que el segundo `OnInit()` registraba los
    mismos nombres, `AddParam()` los veia como duplicados y el EA abortaba con
    `INIT_PARAMETERS_INCORRECT` (32767) en cada cambio de periodo. Ahora `Init()` parte de una
    definicion vacia; `Reset()` sigue conservandola a proposito. El EA ademas nombra el
    parametro rechazado en vez de fallar en silencio.
  - **Evidence:** sonda en el terminal (`PROBE after re-Init: Periodo=0 count=3` antes, `1`
    despues; `INIT_PARAMETERS_INCORRECT=32767`); `Audit12` 76/76 con cuatro checks nuevos;
    backtest en el Strategy Tester de `MomentumFlipEA_ForgeAI` en BTCUSD M1 (la configuracion
    que fallaba): inicializa, 20 promociones del optimizador y cierra con `AutoOpt RESUMEN`.
- `[x]` **TASK-1318: volumen de apertura fuera de `VOLUME_STEP`/`VOLUME_MIN` (EA de referencia)**
  - **Status:** Done `[x]` — `CalcularLotes()` deducia los decimales de `SYMBOL_VOLUME_STEP` con una
    escalera por umbrales (`>= 0.1 -> 1 decimal`), incorrecta para pasos que no son potencia de
    diez: con `step = 0.25` el `0.75` legal salia `0.8` y con `step = 2.5` el `7.5` salia `8.0`
    (el broker responde `10014 Invalid volume`). Ademas la rama `equidad <= 0` devolvia el
    `SYMBOL_VOLUME_MIN` crudo, sin paso ni `NormalizeDouble`, y los fallbacks inventados
    (`0.01`/`100.0`/`0.01`) podian enviar un tamano no permitido. Ahora `NormalizarVolumen()`
    lee `VOLUME_MIN/MAX/STEP` del simbolo, baja al multiplo, sube al primer multiplo legal si
    queda bajo el minimo, recorta al maximo y devuelve `0.0` si no hay valor legal;
    `AbrirPosicion()` re-valida el volumen justo antes de `trade.Buy/Sell`.
  - **Evidence:** sonda comparando logica vieja vs nueva en 15 configuraciones de broker
    (`step` 0.01/0.1/0.25/0.5/2.5, minimo no multiplo del paso, tamano cero/negativo, limites
    ausentes): `PROBE SUMMARY passed=15 failed=0`, con cuatro volumenes **ILEGALES** en la
    logica anterior y todos legales en la nueva. Limites reales verificados en el terminal
    (BTCUSD min 0.01 / max 80 / step 0.01; BTGUSD min 0.01 / max 22 / step 0.01). EA recompilado
    0 errores / 0 advertencias y recargado en los graficos en vivo del usuario
    (`Inicializado con éxito` en BTCUSD,M6 y BTGUSD,M6 tras cada recompilacion).
  - **Pendiente de evidencia:** ninguna entrada real nueva se ha observado aun con el binario
    corregido (las posiciones abiertas son anteriores); el siguiente `Abierta ... vol=` del
    journal es la comprobacion definitiva.
- `[x]` **TASK-1319: HUD mostraba informacion no medida (y tipado del proyecto)**
  - **Status:** Done `[x]` — `UpdateHUD()` publicaba `0.0%` como si fuera una probabilidad cuando
    la inferencia no estaba disponible, dejaba en pantalla la telemetria de la pasada anterior si
    no habia snapshot, etiquetaba como `INACTIVO (Modo Tradicional)` un modelo configurado pero
    sin congelar, informaba `Cierre IA` solo con `USE_AI_EXIT_FILTER` e imprimia
    `Estado: EJECUTANDO` fijo aunque el trading estuviera deshabilitado. Ahora: `n/d` con motivo,
    `sin datos` explicito, tres estados ML distintos, estado de cierre compuesto con las dos
    entradas y footer derivado de `TERMINAL_TRADE_ALLOWED`/`MQL_TRADE_ALLOWED`. Los textos por
    defecto de `CForgeHUDDashboard` pasaron de numeros plausibles (`$0.00`, `Abiertas: 0/0`,
    `EJECUTANDO`) a `---`.
  - **Evidence:** auditoria automatica de los 55 `StringFormat`/`PrintFormat` del EA: 0 desajustes
    reales de especificador vs argumento; revision del tipado (sin `float`, sin `int` para tickets,
    horas ni volumenes, sin `(int)` sobre importes/precios/volumen, tickets `ulong` con `%I64u`,
    `GetInteger()` a `long`, contadores `int` con `%d`). EA recompilado 0/0 y recargado en vivo en
    BTCUSD,M6 y BTGUSD,M6 (`Inicializado con éxito`).
  - **Incidente:** el primer parche del HUD se anclo al `SMarket mkt;` equivocado
    (`EvaluarCierreProactivoIA`) y reemplazo ~630 lineas. Se reconstruyo desde
    `MQL5\Files\Temp\chk.mq5` (copia del 09:45), se reparo el doble encoding de 17 lineas y se
    re-aplicaron los tres cambios posteriores (fallback `slMult`, normalizacion de volumen, HUD
    veraz). Verificacion: compilacion 0 errores / 0 advertencias y marcadores presentes.
- `[x]` **TASK-1320: el HUD y el journal describian el mismo hecho con valores distintos**
  - **Status:** Done `[x]` — el panel y el journal son dos vistas del mismo estado, pero se
    producian por separado: `CierreIA=SOLO-CIERRE` en el journal frente a `SOLO-CONFIRMACION` en
    el HUD para las mismas dos entradas, `ML: OFF` frente a `DESACTIVADO`, la fila `AutoOpt`
    omitia `SL_ATR` (el multiplicador que fija el stop real) y publicaba `Bnd` con dos decimales
    frente a tres en `RESUMEN`, y `Cerradas:` contaba solo los cierres que ordena el EA, nunca
    las salidas por SL/TP que ejecuta el broker.
  - **Fix:** `TextoEstadoML()`, `TextoEstadoCierreIA()`, `TextoEstadoChampChall()` y
    `TextoEstadoAutoOpt()` son la unica fuente de esas etiquetas y las usan `OnInit`, las filas
    del HUD y el footer. El footer pasa a `Salidas: <historico> (EA: <ea>)`: el primer numero
    se recalcula en `OnInit` con `ContarSalidasHistorial()` (deals `OUT/OUT_BY/INOUT` del
    simbolo y magic) y se incrementa en `OnTradeTransaction`, asi que incluye las salidas por
    SL/TP. Se anadieron al journal tres eventos que solo existian en pantalla (cierre proactivo
    IA, flip de la posicion opuesta, promocion Champion/Challenger) y el aviso
    `Riesgo insuficiente` queda limitado a una linea por vela en vez de una por reintento.
  - **Evidence:** journal en vivo tras recargar (12:22:13 BTCUSD,M3 / 12:22:16 BTGUSD,M3):
    `[MomentumFlipEA ForgeAI v2.50] Inicializado con éxito | Magic=20250215 | ML=ACTIVO |
    Champ/Chall=Prom #0 (Rej: 0) | CierreIA=PROACTIVO | SL=ATR` — misma palabra y mismo valor
    que el footer del HUD (`ML: ACTIVO`, `Cierre IA: PROACTIVO`, `Champ/Chall: Prom #0 (Rej: 0)`)
    y que el `RESUMEN` de `AutoOpt` (`Periodo=14 Banda=0.000 SL_ATR=2.00` frente a
    `Per:14 Bnd:0.000 SL:2.00 Up:0`). EA recompilado 0 errores / 0 advertencias.

- `[ ]` **TASK-1314: Run `tests/` in CI, not only compile them**
  - **Priority:** P2 — the gate compiles every program under `tests/`, but the `== PASS/FAIL ==` line is only produced when the script runs, and MetaTrader cannot start a second instance. Deploy the `.ex5` to `MQL5/Scripts/ForgeAI_Tests/`, drive them with `[StartUp] Script=...` and grep the journal, reusing the Stage 2 machinery and its `BLOCKED` detection.
  - **Blocking:** needs a dedicated/portable terminal (or the user's terminal closed), same limitation as Stage 2.

---

## SPRINT 15 — LLM & Agent Developer Ecosystem (Fase 15)

> **Objective:** Empower LLMs (Cursor, Claude, Gemini, AutoGen) with MCP tools, FSS JSON schema validation, and Agent Skills to autonomously design and compile ForgeAI EAs.

- `[x]` **TASK-1401: ForgeAI Strategy Specification (FSS) JSON Schema (`schemas/fss_schema.json`)**
  - **Status:** Done `[x]` — Declarative schema for strategy metadata, indicators, neural layer shapes, loss/optimizer functions, and risk guards.
- `[x]` **TASK-1402: Agent Skill Package for MQL5 & ForgeAI (`skills/forgeai_mql5_skill.md`)**
  - **Status:** Done `[x]` — Pre-packaged rules, layer specifications, memory management practices, and `CInferenceEngine` allocation-light patterns for AI agents.
- `[x]` **TASK-1403: Production-Ready MCP Server (`tools/mcp/forgeai_mcp_server.py`)**
  - **Status:** Done `[x]` — Native JSON-RPC stdio MCP server exposing `forgeai_validate_fss`, `forgeai_generate_ea`, `mql5_compile`, and `forgeai_inspect_model`.
- `[x]` **TASK-1404: Architecture Documentation & MCP Setup Guide (`docs/llm_agent_integration.md` & `tools/mcp/README.md`)**
  - **Status:** Done `[x]` — Complete developer guide for Cursor, Claude Desktop, and VS Code integration.

---

## Standing rules for new work on this board

1. A task is only `[x]` when the artefact **compiles with 0 errors and 0 warnings**
   and its evidence line names the script that proves it.
2. Published numbers must come from a run that also prints its hardware.
3. If a suite cannot be run, say so in the task instead of quoting the previous
   run's totals.
