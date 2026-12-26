# ForgeAI — Feature Status Matrix

**Source of Truth for ForgeAI Capabilities**
*Last updated: 2026-12-11 — Version 0.9.0-rc1 (author's recorded matrix: 644 checks, 13 suites + Bench_Inference, version gate green; the artifact is not in this repository and these figures are not reproduced here)*

---

## Status Legend
- 🟢 **Verified & Audited** (Implemented, covered by audit suite, math/numerics tested)
- 🟡 **Implemented, Pending Extended Testing** (Functional code exists, needs more stress tests)
- 🟠 **Experimental** (Code available for testing, API subject to minor changes)
- 🔴 **Incomplete / Planned** (Tracked in roadmap)

---

## 1. Core & Architecture

| Feature | Status | Evidence / Test Suite | Notes |
|---|---|---|---|
| `CTensor` (1D & 2D shape tracking) | 🟢 | `Audit01_Core` | Bounds safety, return 0.0 on invalid index |
| `MathOps` (SafeDiv, SafeSoftmax, GELU, Swish) | 🟢 | `Audit01_Core` | Overflow/underflow protected |
| `AutoDiff` (Tape & Graph backprop) | 🟢 | `Audit01_Core` | Finite difference validated |
| `SecureIO` (v3 Persistence) | 🟢 | `Audit03_Prod`, `Audit10_Coverage` | SHA-256 counter-mode keystream + HMAC-like authentication tag, atomic writes. **Not AES.** The key derives from a secret compiled into the `.ex5`, so it defends against casual copying/reading of model files, not against someone who decompiles the executable. Stated plainly in `core/SecureIO.mqh`. |
| `Kernel` — `SForgeAIIdentity` (artifact naming + deterministic seeds) | 🟢 | `tests/TestKernel` | `Key()`, `TimeframeName()`, FNV-1a `Seed()`, `ForgeAI_BuildArtifactName()`, `ForgeAI_ApplySeed()`, `ForgeAI_SameSpace()` |
| `Kernel` — `CForgeAIDiagnostics` | 🟢 | `tests/TestKernel` | Levels TRACE→FATAL, per-code throttling, circular history, counters, `Summary()`. Optional: modules stay silent with a `NULL` bus |
| `Kernel` — plugin API (`IForgeAIPlugin`, `IForgeAIFeatureProvider`, `CForgeAIPluginRegistry`) | 🟢 | `tests/TestKernel`, `examples/PluginFeatureDemo` | Register → attach by `Priority()`/`Name()` → detach in reverse; borrowed pointers only, bounded capacity (32). Exercised end-to-end by a stateful feature provider that validates its `FeatureCount()` against `CSequential::InputSize()`. Contract: `docs/plugins.md` |
| `Kernel` — validation helpers (`SForgeAICheck`, `ForgeAI_InRange`, `ForgeAI_Finite`, `ForgeAI_SanitizeToken`) | 🟢 | `tests/TestKernel` | Used by `OnInit` blocks of the shipped EAs |

---

## 2. Neural Network Layers

| Layer | Status | Evidence / Test Suite | Notes |
|---|---|---|---|
| `CDenseLayer` (Dense / Linear) | 🟢 | `Audit01`, `Audit02` | Gradient checks passed, NaN sanitization included |
| `CSoftmaxLayer` | 🟢 | `Audit01`, `Audit03` | Full Jacobian vector product implemented |
| `CDropoutLayer` | 🟢 | `Audit02` | Inverted dropout scaling validated |
| `CLSTMLayer` | 🟢 | `Audit05_Recurrent` | Full BPTT gradient checks passed |
| `CGRULayer` | 🟢 | `Audit05_Recurrent` | Reset/update gates with BPTT. **v0.6.1:** the reset gate was computed but never applied in `Forward`, and `Backward` used an approximate recurrence; both fixed, gradient now matches finite differences to `relErr < 1e-8` |
| `CConv1DLayer` | 🟢 | `Audit06_ConvAndFunctional` | Stride and VALID/SAME padding validated |
| `CMaxPool1DLayer` | 🟢 | `Audit06_ConvAndFunctional` | Max index gradient routing validated |
| `CConv2DLayer` | 🟢 | `Audit13_Vision2D` | 2D convolution, SAME/VALID, stride, multichannel; `dW`/`db` vs finite differences `relErr = 0` |
| `CMaxPool2DLayer` | 🟢 | `Audit13_Vision2D` | 2D max pooling with argMax gradient routing; non-square inputs validated |
| `CFlattenLayer` | 🟢 | `Audit13_Vision2D` | 2D/3D to 1D transition; gradient pass-through validated |
| `CChartImageExtractor` | 🟢 | `Audit13_Vision2D` | Chart framebuffer BMP to RGB [0,1]; validated live on GOLD,M1 |
| `CLayerNorm` | 🟢 | `Audit08_v060` | Feature-wise Layer Normalization ($\gamma, \beta$) |
| `CAttentionLayer` | 🟢 | `Audit08_v060` | 1D Temporal Self-Attention ($W_Q, W_K, W_V, W_O$) |
| `CBidirectionalLSTM` | 🟢 | `Audit09_Bidirectional` | Two independent LSTM directions (2H output, or T×2H with `returnSequences`). Wrapper only reverses time and recombines gradients; gate math reuses `CLSTMLayer` |
| `CBidirectionalGRU` | 🟢 | `Audit09_Bidirectional` | Same wrapper over `CGRULayer`; both directions' `dW` match finite differences (`relErr < 1e-6`) |

---

## 3. Models & Architecture Types

| Model API | Status | Evidence / Test Suite | Notes |
|---|---|---|---|
| `CSequential` | 🟢 | `Audit02`, `Audit03`, `Audit08` | Stacked linear/recurrent/conv/attention models |
| `CModel` (Functional DAG) | 🟢 | `Audit06_ConvAndFunctional` | Multi-input / multi-output DAG support |

---

## 4. Optimizers & Losses

| Component | Status | Evidence / Test Suite | Notes |
|---|---|---|---|
| `SGD` (+ Momentum) | 🟢 | `Audit01_Core` | Convex quadratic convergence verified |
| `Adam` | 🟢 | `Audit01_Core` | Bias-corrected 1st & 2nd moments verified |
| `AdamW` | 🟢 | `Audit01_Core` | Decoupled weight decay verified |
| `RMSProp` | 🟢 | `Audit01_Core` | Moving average gradient scaling verified |
| `Schedulers` (Cosine, Plateau, Step) | 🟢 | `Audit08_v060` | Dynamic learning rate schedulers |
| `Gradient Clipping` | 🟢 | `Audit08_v060` | CLIP_BY_VALUE and CLIP_BY_NORM bounds |
| `MSE` / `MAE` | 🟢 | `Audit01_Core` | Exact closed-form match |
| `BinaryCrossEntropy` | 🟢 | `Audit01_Core` | Epsilon-clamped logarithm |
| `CategoricalCrossEntropy` | 🟢 | `Audit03`, `Audit08` | Label-mass normalized & class weighted CCE |

---

## 5. Metrics & Financial Quantitative ML

| Component | Status | Evidence / Test Suite | Notes |
|---|---|---|---|
| `Accuracy` / `CategoricalAccuracy` | 🟢 | `Audit01`, `Audit03` | Binary & argmax multi-class accuracy |
| `RSquared` | 🟢 | `Audit02_Models` | Regression R² calculation |
| `CSharpeRatio` | 🟢 | `Audit07_FinancialML` | Annualized Sharpe Ratio |
| `CSortinoRatio` | 🟢 | `Audit07_FinancialML` | Downside risk-adjusted ratio |
| `CMaxDrawdown` | 🟢 | `Audit07_FinancialML` | Peak-to-trough percentage and absolute DD |
| `CProfitFactor` | 🟢 | `Audit07_FinancialML` | Gross Profit / Gross Loss ratio |
| `CExpectancy` | 🟢 | `Audit07_FinancialML` | Expected profit per trade |
| `CRecoveryFactor` | 🟢 | `Audit07_FinancialML` | Net Profit / Max Drawdown |

---

## 6. Validation & Time Series Tooling

| Component | Status | Evidence / Test Suite | Notes |
|---|---|---|---|
| `CPurgedKFold` | 🟢 | `Audit03_Prod` | Purged CV + embargo to prevent leakage |
| `CFeatureImportance` | 🟢 | `Audit03_Prod` | Permutation feature importance |
| `CWalkForwardEngine` | 🟢 | `Audit07_FinancialML` | Sliding & expanding window OOS splits |
| `CRuntimeOptimizer` | 🟢 | `Audit12_RuntimeOptimizer` | Grid / random / genetic search over RAM, champion-challenger promotion with an **absolute** margin (`champion + max(eps,|champion|)·improvement`, so a negative metric never lowers the bar), guard clauses that do not count as an optimization, `Reset()` keeps the last accepted parameters |
| `Normalizer` (MinMax, ZScore) | 🟢 | `Audit03_Prod` | Out-of-sample scaler protection |

---

## 7. Inference & Hot Path Execution

| Component | Status | Evidence / Test Suite | Notes |
|---|---|---|---|
| `CInferenceEngine` | 🟢 | `Audit03_Prod`, `Audit10_Coverage`, `Bench_Inference` | Frozen prediction path: no gradient bookkeeping and no dropout. Allocation-light, not provably allocation-free. Measured 1.20–1.58 µs for a dense 20-64-32-3 model and 21.8–27.2 µs for BiGRU on the reference host; see `docs/benchmarks.md` for the three-run range. |

---

## 8. Continual & Reinforcement Learning

| Component | Status | Evidence / Test Suite | Notes |
|---|---|---|---|
| `CReplayBuffer` | 🟢 | `Audit03_Prod`, `Audit10_Coverage`, `TestReplayBuffer` | Stratified sampling, FixMatch & anchor grounding. **Contract:** `Clear()` clears the online buffer only; anchors are anti-collapse ground-truth memory and are reset explicitly with `ClearAnchors()` or `Clear(true)`. |
| `CAutoFeedback` | 🟢 | `Audit03_Prod` | Online learning loop with loss degradation rollback |
| `CChampionChallenger` | 🟢 | `Audit07_FinancialML` | Model promotion manager & atomic rollback |
| `CKNNQLearning` | 🟢 | `TestKNNQLearning` | Non-parametric continuous Q-Learning engine (KNN kernel interpolation, Bellman TD update, binary persistence) |

---

## 9. Audit Suites & Verification

> Figuras por suite: registro histórico del autor (última ejecución registrada 2026-12-05 en MetaTrader 5, build 6230). No están reproducidas en este repositorio y no son resultados actuales. La única cifra vigente es la de 13 suites + benchmark; para comprobar los conteos hay que ejecutar `tools/ci/run_audits.ps1` en MetaTrader 5.

| Suite | Status | Total Checks | Results |
|---|---|---|---|
| `Audit01_Core` | 🟢 | 70 | 70 passed, 0 failed, 1 warning (intentional: documented NaN edge case) |
| `Audit02_Models` | 🟢 | 45 | 45 passed, 0 failed |
| `Audit03_Prod` | 🟢 | 90 | 90 passed, 0 failed |
| `Audit04_External` | 🟢 | 21 | 21 passed, 0 failed (OLS / IRLS / Newton cross-check) |
| `Audit05_Recurrent` | 🟢 | 9 | 9 passed, 0 failed (LSTM/GRU BPTT gradients, sequence learning, persistence) |
| `Audit06_ConvAndFunctional` | 🟢 | 8 | 8 passed, 0 failed (Conv1D / DAG model) |
| `Audit07_FinancialML` | 🟢 | 14 | 14 passed, 0 failed (financial metrics, walk-forward, champion/challenger) |
| `Audit08_v060` | 🟢 | 14 | 14 passed, 0 failed (LayerNorm, attention, schedulers, clipping, class weights) |
| `Audit09_Bidirectional` | 🟢 | 23 | 23 passed, 0 failed (BiLSTM/BiGRU shapes, both-direction gradients, dInput, persistence) |
| `Audit10_Coverage` | 🟢 | 141 | 141 passed, 0 failed (normalizers, OOS scaler, data utils, inference, replay buffer, champion/challenger, SQLite, purged CV, walk-forward, schedulers, checkpoint, metrics, plain + encrypted persistence) |
| `Audit11_Database` | 🟢 | 91 | 91 passed, 0 failed (trade memory lifecycle, per-symbol / per-timeframe statistics, legacy `ALTER TABLE` migration, quote escaping, key/value state, close semantics, session persistence) |
| `Audit12_RuntimeOptimizer` | 🟢 | 76 | 76 passed, 0 failed on 2026-12-05 (chart-driven, autonomous runner and the Strategy Tester on the symbol/timeframe that used to fail). Three real defects were found by this suite. (1) `SParamSet::CopyFrom()` called `ArrayCopy` into an unsized array and returned a stale `currentVal`; fixed by resizing before copying. (2) `CRuntimeOptimizer::AddParam()` wrote `isInt` *after* `ClampValue()`, which reads it to decide whether to round: `ArrayResize` does not zero-initialise new struct elements, so an inherited non-zero byte made a decimal parameter read as an integer and `0.5` was rounded to `1.0` non-deterministically. (3) `Init()` did not clear the parameter definition, so the second `OnInit()` that MetaTrader runs on a timeframe/symbol change (globals are not recreated) re-registered the same names, `AddParam()` saw them as duplicates and the EA aborted with `INIT_PARAMETERS_INCORRECT` (32767); `Init()` now starts from an empty definition while `Reset()` keeps it on purpose. |
| `Bench_Inference` | 🟢 | 15 | 15 passed, 0 failed (latency + throughput assertions) |
| **TOTAL** | 🟡 | **644** | Registro histórico del autor, no reproducido en este repositorio: 644 (629 in the thirteen suites + 15 in `Bench_Inference`) |

### Reference EA (`MomentumFlipEA_ForgeAI.mq5`, deployed — not distributed)

`MomentumFlipEA_ForgeAI.mq5` lives in `MQL5/Experts/` and is the author's
strategy, so it is not shipped with the framework. The rows below are what was
verified against it, because a framework claim is only worth what its real
consumer does.

| Item | Status | Evidence |
|---|---|---|
| Compile gate (deployed EA) | 🟢 | 0 errors / 0 warnings (MT5 build 6230 x64) after every change in this round |
| Module coverage through the EA | 🟢 | Smoke backtest with **every** module enabled (`Profiles/Tester/MomentumFlipEA_ForgeAI.set`): champion/challenger artifact round-trip, SQLite trade memory, runtime optimizer (5 promotions / 18 rollbacks), proactive AI exit, staggering, dynamic normalizer |
| Fail-closed policy | 🟢 | No computable loss per lot -> lot `0.0` -> entry refused; no tick / no ATR -> spread filter refuses; no ATR -> risk distance `0.0` -> entry refused with HUD message. No invented fallback values remain in the sizing and filtering paths |
| Data integrity | 🟢 | The trade memory stores `trade.ResultPrice()` (actual fill), never the requested price; realised P&L is written only by `OnTradeTransaction` from the real deal, not estimated before the close |
| `InpNivel` semantics | 🟢 | Documented as the **neutral axis of the Momentum indicator** (not a price). `OnInit` rejects `InpNivel <= 0` in `MODO_NIVEL` and warns when the value is far from the 100 axis. Input name unchanged (renaming would break saved `.set` files) |
| Champion/Challenger fires in a real test | 🟢 | The threshold was a `#define` that needed ~11 months of GOLD H1 trading to be crossed (6 months = 54 closed trades but only **22 accepted samples**: 59 % are discarded by the certainty filter). It is now the input `InpMinMuestrasCC` (default **20** since 0.8.1; it was 40, which needed ~11 months of gold to ever be reached), the guard uses instance state instead of a function `static`, and a promotion is journaled instead of only drawn on the HUD. Verified: `evals=3 prom=3` in the same 6-month window with the input at 20; repeatable once the tester starts from a clean state (see the reproducibility row). Note that the promotions do not yet reach the trading path measurably |
| Backtest reproducibility | 🟢 | Three causes found and fixed in the EA: `GetTickCount()` wall-clock throttles on the feedback scan, the proactive AI exit and the staggering (now `EnfriamientoCumplido()`, which always passes in the tester); the tester loading the previous run's weights (now always pre-trains); and the agent sandbox keeping replay buffer / champion / SQLite (now deleted at `OnInit` in the tester only). Verified: three consecutive runs of the same config give −1626.67, 119 trades, PF 0.6000, DD 17.64 %, every metric identical. Before the fix the same config gave −970.38, −2153.12, −330.15, −1210.70, −600.00, −1626.67, −136.16 and −300.49 |
| Stop distance inside the search | 🟡 | `SL_ATR` (ATR units, 0-6) is searched only because the RAM simulator now models the stop, and `OPTIM_SEARCH_SL_ATR=false` removes it from the search. The first ablation (none −1210.70 / two params −1111.65 / three params −970.38) was measured on contaminated state and is **withdrawn**. The optimizer is not inert: a clean run journals 19 promotions and closes with `efectivo: Periodo=31 Banda=0.200 SL_ATR=3.50` against the user default `14 / 0.000 / 2.00`, the SL audit line shows the promoted multiplier on real orders, and Champion/Challenger reports `evals=22 prom=3`. Still unexplained and reported as an observation, not a conclusion: in this 3-month window switching `ENABLE_RUNTIME_OPTIMIZER` off does not change the final P&L |

> The smoke run is a functional test, not evidence of profitability: GOLD H1,
> 2026.11.01-2026.12.01, deposit 10 000, 1-minute OHLC, 22 trades, +180.34,
> PF 1.1846, max DD 3.24 % balance / 3.97 % equity, Sharpe 1.5061. One month is
> far too short for statistical claims, and the champion/challenger does not
> evaluate in it even at the shipped default (`InpMinMuestrasCC = 20` vs 8
> samples in a month, 22 in six: it needs roughly three months).

> **Every number above comes from one contiguous execution on 2026-12-05**,
> MetaTrader 5 build 6230 x64, all thirteen programs compiled with
> 0 errors / 0 warnings immediately before the run. The evidence is a single
> append-only artifact, `MQL5/Files/ForgeAI_Audit_Matrix.txt`, which
> `AuditHarness.mqh` writes one line per suite (suite name, passed/failed/warn,
> build, timestamp). A reviewer can re-run any suite and compare its line.
>
> **Corrections made during the 0.7.0 publication audit.** Three claims in this
> file were wrong and are now fixed rather than quietly deleted:
>
> 1. `SecureIO` was described as *AES-encrypted*. It is a SHA-256 counter-mode
>    keystream with an HMAC-like tag. The implementation was never AES; the
>    documentation was.
> 2. The suite total was stated as 300 from partially recorded runs. `Audit06`
>    actually runs 8 checks (not 10), `Audit07` 14 (not 12), `Audit08` 14 (not
>    20), and `Audit10` (141 checks) did not exist in the total at all.
> 3. The inference figure was stated as a single "< 2.0 µs". Dense inference
>    spans 1.20–1.58 µs across three runs, and recurrent models are far slower.
>    See `docs/benchmarks.md`.
>
> `tests/TestKNNQLearning.mq5` (13 checks), `tests/TestReplayBuffer.mq5` (34),
> `tests/TestFeedback.mq5`, `tests/TestKernel.mq5`, `TestActivations` and
> `TestTensor` are **not** included in the 644 because they are `tests/`
> programs rather than `AuditHarness` suites; each was executed separately and
> separately: KNNQLearning 13/13 on its first run, ReplayBuffer 34/34 including
> the `Clear()` contract.

---

## 10. LLM & Agent Developer Ecosystem

| Component | Status | Evidence / Location | Notes |
|---|---|---|---|
| FSS Strategy Schema | 🟢 | `schemas/fss_schema.json` | JSON Schema for strategy declaration and code emission |
| Agent Skill Package | 🟢 | `skills/forgeai_mql5_skill.md` | Pre-packaged prompt skill for AI coding assistants |
| Model Context Protocol (MCP) | 🟢 | `tools/mcp/forgeai_mcp_server.py` | Native stdio JSON-RPC MCP server with MetaEditor compiler bridge & indicator generator |
| PyTorch / NumPy Weight Bridge | 🟢 | `tools/bridge/forgeai_weight_bridge.py` | Binary .bin weight exporter/inspector for Python transfer learning |
| Agent Architecture Guide | 🟢 | `docs/llm_agent_integration.md` | Architecture and setup guide for Cursor, Claude & VS Code |

---

## 11. Continuous Integration

| Component | Status | Evidence / Location | Notes |
|---|---|---|---|
| Compile gate (0 errors / 0 warnings) | 🟢 | `tools/ci/run_audits.ps1` | Auto-discovers `Scripts/ForgeAI_Audit`, `tests/`, `examples/`; writes `artifacts/ci/summary.json`; non-zero exit on any failure |
| GitHub Actions workflow | 🟡 | `.github/workflows/forgeai-ci.yml` | Authored and valid, but **no run has ever started a step**: the account is under a billing hold — `The job was not started because your account is locked due to a billing issue.` (run 47512711228, verified with `gh run view`). External blocker, documented in `docs/ci.md` |
| Local equivalent of the CI gate | 🟡 | `tools/ci/run_audits.ps1 -SkipRun` | Registro histórico del autor, no reproducido en este repositorio. 2026-12-14: version gate OK (0.9.0-rc1 coherent in 4 declarations), 27 programs compiled `0 errors, 0 warnings` (14 audit programs + 8 unique in tests/ + 5 in examples/), `artifacts/ci/summary.json` written, exit code 0 |
| Suite execution in CI (stage 2) | 🟢 | `tools/ci/run_audits.ps1` / `run_tests.ps1` | Autonomous run on 2026-12-05 with MetaTrader closed: **13/13 suites executed by the runner, 593 checks at that moment; Audit12 later grew from 67 to 76 checks and Audit13 now reports 27, so the author's last recorded matrix total is 644, 0 failures, `CI RESULT: OK`** (registro histórico, no reproducido en este repositorio). Requires an exclusive terminal; the runner now terminates the instance each suite actually started (PIDs snapshot) and reports a single `BLOCKED` row when MT5 is already open |

---

## 12. Reinforcement Learning

| Component | Status | Evidence / Test Suite | Notes |
|---|---|---|---|
| `CKNNQLearning` | 🟢 | `tests/TestKNNQLearning.mq5` | Non-parametric continuous Q-Learning: prototype memory with LRU / least-visited eviction, KNN kernel interpolation (inverse distance, Gaussian, uniform), ε-greedy / softmax / greedy policies, weighted Bellman TD update with novelty threshold, binary `Save`/`Load`. Compiles with 0 errors / 0 warnings and the 13-check suite runs **13/13** (first full execution 2026-12-05, MT5 build 6230 x64) |
| `CDatabaseManager` per-symbol / per-timeframe statistics | 🟢 | `Audit11_Database` | `TradeMemory.Timeframe` column, idempotent `ALTER TABLE` migration (legacy rows survive), `LogTrade(..., timeframe, ...)` overloads, `GetAvgConfidence(symbol, timeframe, winners_only)` and `GetSymbolTimeframeStats(...)`. Dedicated suite: 91 checks, 0 failures |
