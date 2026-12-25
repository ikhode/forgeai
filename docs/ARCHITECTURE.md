# ForgeAI â€” Architecture and Scope

This document is the contract. If a change does not fit here, either the change
or this document is wrong.

## 1. What ForgeAI is

ForgeAI is a **small, dependency-free deep-learning stack written in pure MQL5**
that runs inside MetaTrader 5: it builds small models, trains them (or
fine-tunes them online), validates them without time-series leakage, and
executes them in `OnTick()` through an allocation-light frozen path.

It is **not** a research framework, a Python replacement, or a strategy that
makes money by itself. It targets dense, 1D-convolutional, recurrent
(LSTM/GRU, bidirectional) and single-head attention models on CPU.

## 2. One entry point

```mql5
#include <ForgeAI/ForgeAI.mqh>
```

`ForgeAI.mqh` is the only supported entry point. Its include order **is** the
module map. Do not include submodules from user code: the dependency direction
below assumes the aggregate is loaded first.

Rules:

- Every header has an include guard named `FORGEAI_<MODULE>_MQH`, unique in the
  tree. Duplicate or missing guards are defects.
- A module may include **only** modules below itself in this document.
- The version lives in `ForgeAI.mqh` (`FORGEAI_VERSION_*`). `README.md` and
  `CHANGELOG.md` must match it; nothing else hardcodes a version.

## 3. Module map

| Layer | Directory | Contents | Depends on |
|---|---|---|---|
| 0. Kernel | `core/` | `Kernel` (artifact identity + deterministic seeds, diagnostics bus with per-code throttling, validation checks, plugin contracts) | `MathOps` only |
| 1. Core | `core/` | `MathOps` (guards, stable softmax, RNG), `Activations`, `Initializers`, `Serialization` + `SecureIO` (binary and authenticated model I/O: SHA-256 counter-mode keystream + tag), `AutoDiff` (tape + finite-difference checker) | - |
| 2. Layers | `layers/` | `BaseLayer`, `Dense`, `Dropout`, `Softmax`, `LSTM`, `GRU`, `Conv1D`/`MaxPool1D`, `LayerNorm`, `Attention`, `Bidirectional` | core, optimizers (base class only) |
| 3. Models | `models/` | `Sequential` (stack, training loop, persistence), `Model` (functional DAG) | layers, losses, metrics, callbacks |
| 4. Optimizers | `optimizers/` | `BaseOptimizer`, `SGD`, `Adam`, `AdamW`, `RMSProp`, `Schedulers` | core |
| 5. Objective | `losses/`, `metrics/` | `MSE`, `MAE`, `BCE`, `CCE` (class weights); `Accuracy`, `CategoricalAccuracy`, `RSquared`, `FinancialMetrics` | core |
| 6. Training aids | `callbacks/` | `EarlyStopping`, `ModelCheckpoint` | models |
| 7. Validation and optimization | `validation/`, `optimization/`, `utils/` | `PurgedKFold` (purge + embargo), `WalkForwardEngine`, `FeatureImportance`, `RuntimeOptimizer` (walk-forward IS/OOS + champion/challenger over an `IStrategySimulator`), `Normalizer`, `DataPipeline`, `DataUtils`, `HUDDashboard` | core, models, metrics |
| 8. Inference | `inference/` | `CInferenceEngine` (frozen forward, allocation-light: shapes validated once in `Freeze()`, layers may still resize their own scratch buffers) | models |
| 9. Online feedback | `feedback/` | `ReplayBuffer`, `AutoFeedback`, `ChampionChallenger` | models, metrics |
| 10. RL | `rl/` | `KNNQLearning` (non-parametric continuous Q-learning) | core |
| 11. Persistence | `utils/` | `DatabaseManager` (SQLite trade memory + agent state) | â€” |
| 12. Legacy | `core/` | `Tensor` (`CTensor`), `MatrixOps` (`MatVecMul`, `OuterAdd`) | â€” |

## 4. Legacy code

`core/Tensor.mqh` and `core/MatrixOps.mqh` predate MQL5's native `vector` and
`matrix` types. Nothing in the framework uses them; they are kept only so that
old user code still compiles, and they are included **last** in the entry point.
New code must use `vector`/`matrix`. Do not add features to them.

`utils/AutoUpdater.mqh` is not part of the library (it prints an installation
command) and is not included by the entry point. Release tooling lives in
`install.ps1` / `install.sh`.

## 5. Conventions

- **Data representation:** MQL5 native `vector` for activations and gradients,
  `matrix` for batches and weight matrices. `matrix.Row(i)` is the sample access
  pattern.
- **Errors over exceptions:** every public method returns `bool` or a neutral
  value (`0.0`, zeroed buffer) instead of producing NaN. Non-finite inputs are
  sanitized at layer boundaries and reported once per layer, never per tick.
- **Determinism:** all randomness goes through `MathRand()` after
  `ForgeAI_SetSeed()`. Initializers and shuffles must be reproducible.
- **Seeds from identity:** `ForgeAI_ApplySeed()` (kernel) derives the RNG seed from
  `SForgeAIIdentity`, so the same symbol/timeframe/magic/schema always produces
  the same run. Use it instead of hardcoding a seed in a strategy.
- **Persistence:** binary format v2 (plain) and v3 (authenticated: SHA-256 counter-mode keystream + tag). v3 protects model files from casual copying and corruption; it is not a defence against a decompiled `.ex5`, and the header comment in `core/SecureIO.mqh` says so.
  Both carry an architecture signature; a mismatch must leave the model intact.
- **Naming:** `C` prefix for classes, `ENUM_` for enums, `m_` for members,
  `FAI_` for free functions in `core/`.
- **Replay buffer semantics:** `Clear()` clears **only** the online experiences.
  The anchors are ground-truth anti-collapse memory, so they are reset explicitly
  with `ClearAnchors()` or, for a full reset, `Clear(true)`. A routine that cycles
  the online buffer must never be able to erase the anchors by accident.
- **Language:** code comments and identifiers in English. Trading-facing log
  messages may be Spanish, matching the existing EAs.

## 6. Extension points (0.8.0)

The kernel (`core/Kernel.mqh`) is what makes a third-party module possible
without editing the library:

- **Plugins are registered, never owned.** A host builds a
  `CForgeAIPluginContext` (identity + borrowed pointers to diagnostics, model,
  feedback and host services), registers `IForgeAIPlugin*` implementations in a
  `CForgeAIPluginRegistry` and calls `AttachAll(ctx)`; the registry attaches in
  `Priority()` then `Name()` order and detaches in reverse. The registry never
  deletes a plugin, and capacity is bounded (`FORGEAI_KERNEL_MAX_PLUGINS`).
- **Feature providers declare their schema.** `IForgeAIFeatureProvider` exposes
  `FeatureSchema()`, `FeatureCount()` and `ComputeFeatures(vector&)`. The host
  must reject a provider whose count does not match `CSequential::InputSize()`,
  because a silent mismatch trains the model on shifted columns.
- **Diagnostics are optional.** Modules accept a `CForgeAIDiagnostics*` and stay
  silent when it is `NULL`. Use `Throttled()` for anything that can fire per
  tick; a per-tick log line is a defect, not a style issue.
- **Artifacts are named by identity, not by hand.** `SForgeAIIdentity` +
  `ForgeAI_BuildArtifactName()` produce the file name and `ForgeAI_ApplySeed()`
  makes training reproducible. Plugins that persist state must use the same
  identity so their files cannot collide with the model's.
- **Adding a layer is additive:** subclass `CBaseLayer`, add one `#include` to
  `ForgeAI.mqh`, add one audit check. `CSequential` must not change.
- **A plugin must not** open trades, call terminal/account APIs, take ownership
  of a pointer it did not create, or include a module above its own layer.

## 7. Testing

Two kinds of programs, one canonical tree:

- `MQL5/Scripts/ForgeAI_Audit/AuditNN_*.mq5` â€” suites driven by
  `AuditHarness.mqh`, which writes `MQL5/Files/ForgeAI_Audit_Log.txt` and a
  summary line (`AUDIT SUMMARY [...] passed=N failed=M`). This summary line is
  the CI contract.
- `MQL5/Include/ForgeAI/tests/*.mq5` â€” self-contained suites for modules that
  are easier to test in isolation (`TestKernel`, `TestFeedback`, `TestReplayBuffer`,
  `TestKNNQLearning`, `TestActivations`, `TestTensor`). `Bench_Inference` lives only in
  `Scripts/ForgeAI_Audit/` (the former `tests/` alias was removed).
  `TestReplayBuffer.mq5` pins the replay-buffer order and anchor contract, and
  `ArticleSnippetCheck.mq5` compiles and runs every snippet of the published article.

A change is complete when, at minimum:

1. every program under `Scripts/ForgeAI_Audit/`, `Include/ForgeAI/tests/` and
   `Include/ForgeAI/examples/` compiles with **0 errors, 0 warnings**;
2. the suites that touch the changed module report **0 failures**.

`tools/ci/run_audits.ps1` automates both stages.

## 8. What does not belong to the library

`website/`, `tools/`, `schemas/`, `artifacts/`, brand assets and installation
scripts are product/tooling material that happens to live in this repository.
They must never become a dependency of an `.mqh` file. Product direction is in
`docs/roadmap/`; it is not a specification of the library API.
