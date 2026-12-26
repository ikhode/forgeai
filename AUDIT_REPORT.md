# ForgeAI — Production Readiness Audit

**Date:** 2026-11-29
**Framework version audited:** 0.4.2 (`#property version "0.42"`)
**Platform:** MetaTrader 5 build 6230, x64 target, MetaEditor 5
**Suites:** `MQL5/Scripts/ForgeAI_Audit/Audit01_Core`, `Audit02_Models`, `Audit03_Prod`, `Audit04_External`
**Log:** `MQL5/Files/ForgeAI_Audit_Log.txt`

> **Scope of this document.** Everything below is the audit of **v0.4.2** (dense
> MLPs only). Sections that say "recurrent, convolutional and the functional API
> do not exist" describe that snapshot, not the current library. v0.5.0 added
> LSTM/GRU/Conv1D/the DAG model and v0.6.0 added LayerNorm, self-attention,
> schedulers, gradient clipping and class weighting. **Read the v0.6.1 appendix
> at the end of this file for the current state and for the two defects that the
> repaired suites exposed.**
>
> **Status by date (read this first).**
> - **v0.4.2 audit (2026-11-29):** sections 1–7 describe that snapshot only.
> - **Last full MT5 execution recorded in this document (2026-12-05, build 6230):**
>   617 checks — 602 across the twelve suites that existed then, plus 15 in
>   `Bench_Inference` — 0 failures, 1 warning (softmax overflow-safe). This is a
>   historical record. It does not describe the current HEAD.
> - **Current HEAD (0.9.0-rc1):** the repository contains thirteen suites
>   (`Audit01`–`Audit13`) plus `Bench_Inference`. They have not been executed on
>   MT5 from this repository, so this document states no current pass count. The
>   CI-only run of 593 checks predated nine later checks.
> - The 644-check matrix cited in `README.md` is the author's recorded artifact,
>   which is not versioned here. This document does not reproduce it.
> 0.9.0-rc1 unifies kernel capabilities, MCP tool definitions, and allocation-light hotpath inference.

---

## 1. Verdict

**ForgeAI 0.4.2 is ready for production use inside MetaTrader 5 for the
functionality it actually implements.**

- 226 automated checks executed, **0 failures**, 1 documented warning.
- Backpropagation verified against finite differences (max relative error
  `2.2e-8` on a 3-4-1 MLP).
- Optimizers verified against closed-form solutions of a convex quadratic.
- Models verified against **independent references implemented outside the
  framework** (normal equations, IRLS/Newton, hand-coded backprop): agreement to
  machine precision.
- Persistence verified byte-exact, corruption-proof, architecture-checked, and
  authenticated/encrypted.
- Hot-path inference measured at ~2.2 us per forward pass, i.e. usable inside
  `OnTick` without a measurable latency budget impact.
- 4 real defects were found and fixed during the audit; documentation that
  claimed non-existent features was corrected.

It is **not** a drop-in replacement for PyTorch/Keras in scope: dense MLPs,
dropout, softmax, the listed optimizers/losses/metrics and time-series
validation tooling exist; recurrent, convolutional and functional-API features
do not. Those are now labelled "planned" in the README.

---

## 2. What was audited

Surface: ~50 `.mqh` files across `core/`, `layers/`, `models/`, `optimizers/`,
`losses/`, `metrics/`, `callbacks/`, `validation/`, `utils/`, `inference/`,
`feedback/`, `examples/`, `tests/`.

Method:

1. Static review of every public module and the umbrella header.
2. Compilation of the whole framework through four test programs (0 errors,
   0 warnings).
3. Behavioural tests: closed-form comparisons, finite-difference gradients,
   analytical optima, end-to-end learning tasks, adversarial/degenerate inputs.
4. Cross-checks against algorithms implemented in the test scripts themselves
   (never by calling framework code), so agreement cannot be self-fulfilling.
5. Performance measurement with `GetMicrosecondCount()`.

---

## 3. Defects found and fixed

| # | Defect | Severity | Fix |
|---|---|---|---|
| 1 | `CDenseLayer::Forward` propagated NaN/Inf when a feature or the inner product overflowed; prediction became NaN silently | High (live trading) | `SanitizeVector` on the pre-activation, one warning per layer |
| 2 | `CReplayBuffer::GetBalancedMatrices` classified a losing SELL as a winner (`pnl > 0 || label >= 0.5`), returning 12 rows instead of 8 and leaving `SELL_LOSS` empty | High (learning signal) | Stratum decided by `pnl`, else by direction-relative label |
| 3 | `DataUtils::ShuffleIndices` raised "array out of range" on an undimensioned array | Medium (crash) | Defensive `ArrayResize` |
| 4 | No multi-class training path: no softmax output layer with a correct Jacobian, no categorical cross-entropy, no argmax accuracy | High (capability gap) | Added `CSoftmaxLayer`, `CCategoricalCrossEntropy`, `CCategoricalAccuracy` |
| 5 | `Fit` always shuffled, so time-series validation saw future samples | High (leakage) | `SetTemporalSplit(true)` keeps a chronological partition |
| 6 | README advertised LSTM, Conv1D, Functional API and a Sharpe metric that do not exist; version badge said 0.1.0-alpha | Medium (trust) | README rewritten to the real feature set, version 0.4.2 |
| 7 | `#property version "0.4.2"` breaks MQL5 Market rules | Low (publishing) | `"0.42"` with semantic version documented |

Documented limitation (not a defect): `AF_SOFTMAX` inside `CDenseLayer` uses the
elementwise derivative `y*(1-y)`, correct only when fused with cross-entropy.
The audit reports it as a WARN and points to `CSoftmaxLayer` as the correct
route; `Audit01` section B4 quantifies it (`maxRelErr = 1.0` for softmax+MSE,
the expected textbook mismatch).

---

## 4. Numerical evidence

### 4.1 Core numerics (Audit01, 70 checks)

| Check | Result |
|---|---|
| `SafeSoftmax(1,2,3)` | 0.090030573170 / 0.244728471055 / 0.665240955775, sum = 1 |
| overflow-safe softmax with 1000-scale inputs | finite, same probabilities |
| `SafeLogSumExp(1,2,3)` | 3.407605964444 (analytic) |
| GELU(1) | 0.841191990608 vs exact 0.8413447 (tanh approximation) |
| Swish, LeakyReLU, ELU | exact to 1e-12 |
| `SafeDiv(1,0)`, `SafeClamp(NaN)`, `SanitizeValue(NaN)` | bounded, no NaN |
| RNG normal sample | mean -0.0043, std 1.0007, P(\|z\|>3) = 0.33% |
| MSE/MAE/BCE vs closed form | exact |
| dMSE, dBCE, dMAE vs finite differences | exact to 1e-12 |
| Full backprop, 3-4-1 tanh+sigmoid+BCE | max relative error **2.1661e-8** |

### 4.2 Optimizers (Audit01, section C)

Objective `0.5*((w1-1)^2 + 10*(w2+2)^2)`:

| Optimizer | w1 | w2 | f_min |
|---|---|---|---|
| SGD | 0.999999998771 | -2.000000000000 | 0 |
| Momentum SGD | converged | converged | 0 (>1e6x reduction) |
| Adam | 1.000000000004 | -1.999999999991 | 0 |
| Adam @ lr=0.5 | stable | stable | 0 |
| AdamW (wd=0) | 1.000000000002 | -1.999999999995 | 0 |
| RMSProp | converged | converged | < 1e-3 |

Plus: Adam first step on a unit gradient = -0.099999999 (bias correction
correct); AdamW decoupled decay over 10 steps = 0.598736939238 vs analytic
`(1-lr*wd)^10`; gradient clipping keeps weights finite and the step bounded.

### 4.3 End-to-end learning (Audit02, 45 checks)

| Task | Metric |
|---|---|
| XOR 2-8-1 | loss 3.118e-5, accuracy 100% |
| Linear regression vs OLS | bias 1.500000, w1 2.000000, w2 -3.000000, R² 1.0 |
| sin(x) approximation | R² 0.99995871, MSE 2.055e-5 |
| Two moons 2-16-16-1 | accuracy 100%, BCE 1.434e-5 |
| 3-class one-vs-rest | accuracy 100% |
| Autoencoder 8-3-8 | reconstruction MSE 0.00705862 |
| Overfit-one-batch (capacity) | loss 0.00996614 |
| Reproducibility, fixed seed | identical loss 0.204586118301 |
| Dropout 0.5 | 49.2% zeros, mean 1.016 (inverted scaling) |
| Online `TrainStep` | 1.0 -> ~0 in one sample |
| Shape guards, NaN input, `Build(0)`, empty dataset | rejected, no crash |

### 4.4 Persistence, inference, pipeline (Audit03, 90 checks)

- Save/load round trip: predictions bit-exact; training continues afterwards.
- Wrong architecture, missing file, corrupt file: refused, model untouched.
- Secure storage: no plain-text header, wrong secret/label rejected, tampered
  ciphertext rejected, correct pair restores exactly.
- `CInferenceEngine`: `PredictFast` matches `Predict` exactly; rejects wrong
  shapes; refuses an unbuilt model.
- `CReplayBuffer`: circular eviction, 2-per-stratum balancing (8 rows),
  anchors, mixing, persistence, feature-size filtering.
- Normalizers: min-max and z-score round trips exact, constant series safe,
  OOS scaler variance `(n-1)/n` by design.
- `CPurgedKFold`: no fold overlap, every sample tested once, purge and embargo
  respected, uniqueness weighting 0.7500 vs 1.5000, weights normalised to N.
- Permutation importance: informative feature ranks first (5.282749 vs 0).
- Multi-class: softmax+CCE accuracy 100%, loss 0.00121065, Jacobian vs finite
  differences max error **1.9e-11**.
- Chronological split: validation loss equals the loss on the last 20 samples
  exactly.

### 4.5 External cross-checks (Audit04, 21 checks)

References implemented inside the test script with matrix inversion and Newton
steps, i.e. independent of the framework's gradient-descent path:

| Test | Reference | Agreement |
|---|---|---|
| F1 OLS, n=400, d=3 | normal equations `(X'X)^-1 X'y` via Gauss-Jordan | max\|dW\| < 1e-15, max\|dp\| < 1e-10, R² 0.99994243 |
| F2 Logistic regression, n=300 | IRLS / Newton-Raphson to the MLE | max\|dW\| < 1e-15, mean \|dp\| < 1e-8 |
| F3 Multinomial logistic, K=3 | full Newton on the softmax Hessian (9 params) | accuracy 0.6567 vs 0.6467, mean \|dp\| 0.0156 |
| F4 MLP 2-3-1, 500 full-batch steps | hand-coded forward/backward, weights copied from the framework's initialisation | identical weights (max\|dW\| = 0) and identical loss 0.000972133246 |

F4 is the strongest single result: a completely separate implementation of the
chain rule, fed the same initial weights, reproduces the framework's weights and
loss exactly.

### 4.6 Financial ML & Safeguards (Audit07)

- Quantitative metrics verified: Profit Factor (exact 4.5), Expectancy (exact 58.333), Max Drawdown Pct/Abs (exact 4.545% / 50.0), Recovery Factor (exact 7.0).
- Sharpe Ratio and Sortino Ratio: valid finite values on non-zero variance series.
- `CWalkForwardEngine`: non-overlapping sliding windows, 5 splits generated on 200 samples with zero leakage between train [0..99] and OOS test [100..119].
- `CChampionChallenger`: model weight snapshotting, evaluation against validation set, atomic rollbacks on loss degradation, and promotion tracking.

---

## 5. Performance (Audit03, section E13)

Model 20-64-32-1, x64 build:

| Metric | Value |
|---|---|
| `Predict` | 2.232 us/call = 448,089 calls/s |
| `CInferenceEngine::PredictFast` | 1.776 us/call |
| Training | 43.0 ms for 3 epochs x 2000 samples = 139,473 samples/s |

For a 1-second `OnTick` budget a single forward pass consumes ~0.0002% of the
tick; a 10,000-sample retrain takes under a second. This is comfortably inside
the usable range for per-tick inference and daily/weekly retraining.

---

## 6. Constraints to respect when deploying

1. **Do not use `AF_SOFTMAX` in `CDenseLayer` unless the loss is fused
   cross-entropy.** Use `CSoftmaxLayer` for any other combination.
2. **`CAccuracy` is binary/elementwise.** For multi-class use
   `CCategoricalAccuracy`.
3. **`Fit` shuffles by default.** For market series call
   `SetTemporalSplit(true)` or use `CPurgedKFold`; otherwise validation leaks
   future data.
4. **Fit scalers on the training window only** (`COutOfSampleScaler`).
5. **Recurrent, convolutional and attention layers exist since v0.5+/v0.6+ but
   are audited by separate suites** (`Audit05`, `Audit06`, `Audit08`). Sequences
   still have to be shaped as windows (`CreateWindows`), and the correctness of
   their BPTT is only as good as those suites prove: the GRU recurrence was wrong
   until v0.6.1 (see the appendix, defect 1).



6. **No GPU path.** Training is CPU-only; keep models small (thousands of
   parameters) for practical retrain times.
7. **Not a profitability guarantee.** The audit proves numerical correctness and
   robustness, not alpha. A validated model still needs out-of-sample testing,
   a stop loss and position sizing.

---

## 7. Reproducing the audit

```
1. Open MQL5/Scripts/ForgeAI_Audit/Audit0X_*.mq5 in MetaEditor and compile
   (0 errors, 0 warnings expected).
2. Run each script on any chart.
3. Read MQL5/Files/ForgeAI_Audit_Log.txt (rewritten by each run).
4. The last line must read:
   AUDIT SUMMARY [...] passed=N failed=0 warnings=W => OK
```

Expected totals: Audit01 70/0/1, Audit02 45/0/0, Audit03 90/0/0,
Audit04 21/0/0, Audit05 9/0/0, Audit06 10/0/0, Audit07 12/0/0,
Audit08 20/0/0, Bench_Inference 11/0/0.

---

## 8. Recommendation

Ship 0.4.2 as a **dense-MLP framework for MQL5** with the constraints above
documented. Before adding new capability, keep the four suites in CI-style use:
they already cover the numerics, the optimizers, persistence, encryption, the
time-series pipeline and the inference hot path, and they caught four real
defects that a code review alone did not.

---

## Appendix — v0.6.1 verification (2026-12-01)

The suites `Audit05_Recurrent` and `Bench_Inference` were **not compilable** as
shipped, so the recurrent-layer rows of `FEATURE_STATUS.md` were citing a script
that could not run. Repairing them and running them produced two real defects.

### Defect 1 — `CGRULayer`: the reset gate never reached the output (High)

`Forward` computed `r_t`, cached it, built `z_cand = [r ⊙ h_{t-1}; x_t]` and then
**discarded it**, taking the candidate from the projection of the *un-gated*
`[h_{t-1}; x_t]`:

```cpp
// before
double h_c = MathTanh(raw[2 * H + k]);   // r computed above, never used
```

Consequences:

- The reset gate had exactly zero influence on the output, so `∂L/∂W_r` was
  `0.0` numerically while `Backward` still produced a non-zero analytic value.
  `Audit05` reported `ana=0.00421236 num=0.00000000 relErr=1.0`.
- `Backward` also used an approximate recurrence: the `r` delta was computed
  per-unit (`dh_c_raw * prev_h * r * (1-r)`) without the cross-terms
  `Σ_k dh_c_raw_k · W_h[k][j]`, and `dh_next` ignored the dependence of
  `h_{t-1}` on all three gate pre-activations.

Fix: apply the gate in `Forward` (`h~ = tanh(W_h·[r ⊙ h_{t-1}; x_t] + b_h)`),
compute the reset delta through `dz_cand = W_h^T · dh_c_raw`, and rebuild
`dh_next` as `(1 - z)·dh_t + W^T·deltas`, correcting the candidate's recurrent
input by the `r` factor.

Result on `Audit05` section B:

| Stage | Analytic | Numeric | relErr |
|---|---|---|---|
| Shipped code (no gate) | 0.00421236 | 0.00000000 | 1.00000000 |
| Forward fixed, backward still approximate | 0.00484711 | 0.00460965 | 2.5e-2 |
| **Both fixed (v0.6.1)** | **0.00460965** | **0.00460965** | **0.00000000** |

Cost: GRU inference moved from 9.06 µs to 11.69 µs per call, because the
candidate now requires its own gated projection. The previous number was
measuring a broken forward pass.

### Defect 2 — `Bench_Inference.mq5` did not compile (Medium)

`CAttentionLayer(16, 10, 4, "attn")` passed four arguments to a
`CAttentionLayer(string name)` constructor, `CLayerNorm(4, "norm")` passed `4`
as the `eps` argument, and `outputVec` was read before being written. The harness
now also prints the hardware it ran on and measures training throughput.

### Numeric evidence after the repair

| Check | Result |
|---|---|
| LSTM `dW` vs finite differences | relErr `1e-8` |
| GRU `dW` vs finite differences | relErr `< 1e-8` |
| LSTM sine-wave sequence learning | loss `0.333063 → 0.000083` |
| GRU sine-wave sequence learning | loss `0.312015 → 0.000211` |
| LSTM binary persistence | bit-exact, `diff = 0` |
| Dense MLP inference | 1.234 µs / 810,504 preds/s |
| LSTM inference | 10.818 µs / 92,439 preds/s |
| GRU inference | 11.685 µs / 85,578 preds/s |
| Conv1D inference | 3.494 µs / 286,213 preds/s |
| LayerNorm + Attention inference | 2.223 µs / 449,762 preds/s |
| Training (3 epochs x 2,000 samples) | 28.1 ms / 213,508 samples/s |

Hardware: MT5 build 6230, x64, 16 CPU cores, 16 GB RAM,
`TERMINAL_OPENCL_SUPPORT = no`.

> **Latency figures above are one historical run, kept for provenance.** They are
> superseded by `docs/benchmarks.md`, which publishes three runs side by side and
> a min–max range per architecture, because three runs of the same binary on the
> same host spread by 20–32%. Quote the range, not these point values.

### Defect 3 — `CRuntimeOptimizer::AddParam()` read `isInt` before writing it (High)

`AddParam()` appended a new `SParamDefinition`, then called `ClampValue()`, and only
afterwards assigned `isInt`:

```cpp
// before
m_paramDefs[idx].name    = name;
m_paramDefs[idx].minVal  = minVal;
m_paramDefs[idx].maxVal  = maxVal;
m_paramDefs[idx].stepVal = stepVal;
m_paramDefs[idx].currentVal = ClampValue(idx, currentVal);  // reads isInt
m_paramDefs[idx].isInt   = isInt;                            // too late
```

`ArrayResize` does not zero-initialise the new elements of an array of structs, so
`ClampValue()` read whatever byte was in that slot. When it happened to be non-zero
the parameter was treated as an integer and `MathRound()` turned the accepted
`currentVal = 0.5` into `1.0`.

Consequences:

- The accepted value depended on residual memory, so two optimizers built from the
  same calls could disagree: `Audit12` failed intermittently with
  `first parameter keeps its current value | got=1.0 want=0.5` and
  `same input, same counters` (2 failures in some runs, 0 in others, same binary).
- In production the live parameter set could start from a rounded value that the
  caller never configured, which is silent because `AddParam()` still returns `true`.

Fix: write all six fields (`name`, `minVal`, `maxVal`, `stepVal`, `isInt`,
`currentVal`) before calling `ClampValue()`, so the clamp never reads uninitialised
memory. `Audit12` gained five checks for the mixed integer/decimal contract
(`isInt does not leak into the next parameter`, `the integer parameter keeps its
exact value`), and three consecutive runs now report **72/72, 0 failures**.

### Defect 4 — `CRuntimeOptimizer::Init()` kept the old definition (High)

`Init()` reset the counters and the algorithm but left `m_paramDefs` and `m_paramCount`
untouched. MetaTrader re-runs `OnInit()` **without recreating global objects** when the
chart timeframe or symbol changes, when the program is recompiled or when the inputs
change, so the second `OnInit()` of a consumer added the same parameter names again:

```cpp
// consumer (MomentumFlipEA_ForgeAI), second OnInit after a timeframe change
opt.Init(...);                                   // definition NOT cleared
opt.AddParam("Periodo", 5, 35, 1, 14, true);    // -> false (duplicate name)
// -> paramsOk == false -> return INIT_PARAMETERS_INCORRECT (32767)
```

The terminal reported only `initializing of MomentumFlipEA_ForgeAI (BTCUSD,M1) failed
with code 32767 (incorrect parameters)`, with no clue about which parameter was
rejected. Reproduced with a probe script on the live terminal:

```
CODES: INIT_SUCCEEDED=0 INIT_FAILED=1 INIT_PARAMETERS_INCORRECT=32767
PROBE first init: Periodo=1 Banda=1 SL_ATR=1 count=3
PROBE after re-Init: Periodo=0 Banda=0 count=3      <- defect
```

Fix: `Init()` now starts from an empty definition (`m_paramCount = 0`, arrays freed,
metrics cleared). `Reset()` deliberately still keeps the definition — it clears the
measurement, not the parameters, which `Audit12` section G pins. The consumer also
reports the offending parameter instead of failing silently:

```
[MomentumFlipEA] AddParam(Periodo) rechazado: valor=40.000 rango=[5,35] paso=1
```

Evidence: `Audit12` gained four checks (`a second Init() accepts the same parameter
name again`, `a second Init() resets the parameter count`, `re-init returns the champion
set`, `re-init keeps the configured value`) and now runs **76/76**; the probe prints
`PROBE after re-Init: Periodo=1 Banda=1 count=2`; and a Strategy Tester run of the EA on
the symbol/timeframe that used to fail (BTCUSD M1) initialises, optimises (20 promotions)
and finishes with the `AutoOpt RESUMEN` line.

**Totals of the 2026-12-05 re-execution (historical):** 617 checks (602 across the twelve audit suites)
plus `Bench_Inference`, 0 failures — `Audit01` 70, `Audit02` 45, `Audit03` 90,
`Audit04` 21, `Audit05` 9, `Audit06` 8, `Audit07` 14, `Audit08` 14, `Audit09` 23,
`Audit10` 141, `Audit11` 91, `Audit12` 76, `Bench_Inference` 15. Every program compiled with 0 errors and
0 warnings immediately before the run. The earlier "277 checks across eight
scripts" figure in this report was incomplete: `Audit09` and `Audit10` did not
exist when it was written. See `FEATURE_STATUS.md` and
`MQL5/Files/ForgeAI_Audit_Matrix.txt`.
