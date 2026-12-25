<p align="center">
  <img src="docs/logo.svg" alt="ForgeAI Logo" width="480">
</p>
<h1 align="center">ForgeAI</h1>

> **Not the only project called ForgeAI.** Several unrelated projects on GitHub
> share this name (an AI gateway, a code agent, a CLI). This repository is the
> **MQL5 / MetaTrader 5** one: a deep learning library that runs entirely inside
> the terminal. If you arrived here looking for a Python or web tool, you are in
> the wrong place. The canonical URL is https://github.com/ikhode/forgeai and the
> only supported entry point is `#include <ForgeAI/ForgeAI.mqh>`.


<p align="center">
  <b>Train and run neural networks inside MetaTrader 5. Pure MQL5 at runtime. No DLLs. No Python at runtime.</b>
</p>
<p align="center">
  <img src="https://img.shields.io/badge/version-0.9.0--rc1-orange" alt="version">
  <img src="https://img.shields.io/badge/build-6410%20x64-green" alt="build">
  <img src="https://img.shields.io/badge/license-AGPL--3.0--only%20%7C%20Commercial-blue" alt="license">
  <img src="https://img.shields.io/badge/platform-MetaTrader%205-purple" alt="platform">
  <a href="https://github.com/sponsors/ikhode"><img src="https://img.shields.io/badge/Sponsor-GitHub-ea4aaa?logo=github" alt="Sponsor ikhode"></a>
  <a href="https://github.com/ikhode/forgeai/actions/workflows/forgeai-ci.yml"><img src="https://github.com/ikhode/forgeai/actions/workflows/forgeai-ci.yml/badge.svg" alt="ForgeAI CI"></a>
</p>
<p align="center">
  🌐 <b><a href="https://forgeai-blc.pages.dev">Official Portal & Docs</a></b> | 💖 <b><a href="https://github.com/sponsors/ikhode">Sponsor on GitHub</a></b> | 🤖 <b><a href="https://forgeai-blc.pages.dev/mcp-server">Remote MCP Server</a></b> | 📖 <b><a href="https://github.com/ikhode/forgeai/wiki">GitHub Wiki</a></b>
</p>
---

## ⚡ 1-Second Installation (Cross-Platform)

Automated one-line installation across Windows, Linux, macOS, Wine, and CrossOver. Automatically detects all MetaTrader 5 data folders on your computer and installs/updates ForgeAI:

### 🪟 Windows (PowerShell)
```powershell
irm https://raw.githubusercontent.com/ikhode/forgeai/main/install.ps1 | iex
```

### 🐧 Linux / 🍏 macOS / Wine / CrossOver / Git Bash (Bash)
```bash
curl -fsSL https://raw.githubusercontent.com/ikhode/forgeai/main/install.sh | bash
```

---

## Why ForgeAI?

MetaTrader 5 can run ONNX models natively, and for many projects the best workflow is still **train in Python, export to ONNX, run in MT5**. If that works for you, use it. ForgeAI exists for the cases where it doesn't.

| You need...                                              | Python + ONNX                      | ForgeAI                          |
| -------------------------------------------------------- | ---------------------------------- | -------------------------------- |
| State-of-the-art architectures, large models, GPU training | **Best choice**                    | Not the goal                     |
| Mature ecosystem (PyTorch, TF, scikit-learn)             | **Best choice**                    | No                               |
| **Retrain or fine-tune inside the terminal** (online learning, walk-forward on the VPS) | Needs an external pipeline         | **Built in**                     |
| **Zero external dependencies** (no Python, no DLL, no runtime on the VPS) | Model is self-contained, but training stack is not | **Single `.mqh` include**        |
| **Fully auditable source** you can read, step through and modify | Opaque runtime                     | **Plain MQL5**                   |
| **Authenticated model files** (SHA-256 keystream + tag, **not AES**; see [SECURITY.md](SECURITY.md)) | Manual | **Built in (persistence v3)** |
| Leakage-aware validation for time series                 | You build it                       | **Purged K-Fold + embargo included** |

**In short:** ForgeAI is for traders and developers who want a small, transparent, dependency-free learning stack that lives entirely inside MetaTrader, including the training loop.

> **Honest scope:** ForgeAI targets small to medium models (dense, LSTM/GRU, 1D conv) on CPU. It will not replace PyTorch for large-scale research, and no framework makes a strategy profitable by itself.

## Where things live

| Path | Purpose |
|---|---|
| `ForgeAI.mqh` | The only supported entry point; its include order is the module map. |
| `core/Kernel.mqh` | Layer 0: artifact identity, diagnostics bus, validation checks and the plugin contracts (`IForgeAIPlugin`, `IForgeAIFeatureProvider`, `CForgeAIPluginRegistry`). |
| `core/ layers/ models/ optimizers/ losses/ metrics/` | The library itself. |
| `validation/ inference/ feedback/ rl/ utils/` | Optional layers: leakage-aware validation, hot-path inference, online learning, RL, persistence. |
| `models/GradientBoosting.mqh` | Native gradient boosting (`CGBDTModel`): histogram CART trees trained and served in pure MQL5, plus the `.fgb` / `.fgb.txt` interchange format and the XGBoost/LightGBM importer in `tools/bridge/`. |
| `docs/ARCHITECTURE.md` | The contract: scope, dependency direction, conventions, what must not enter the library. |
| `docs/plugins.md` | Contract and lifecycle for community plugins: interfaces, attach/detach order, ownership rules, schema safety, PR checklist. |
| `examples/PluginFeatureDemo.mq5` | Reference consumer of the plugin API (script, never trades). |
| `Scripts/ForgeAI_Audit/` | Canonical source of the test tree (`Audit01`-`Audit13`, `Bench_Inference`, `AuditHarness.mqh`). The installer deploys it to `MQL5/Scripts/ForgeAI_Audit/`, because MetaTrader only runs programs from `MQL5/Scripts`. |
| `examples/` | Official example EAs, including `MultiClassLSTM_EA.mq5` — the full pipeline from the article. |
| `ROADMAP.md` | Product vision (ForgeAI Studio). Not a library specification. |

Every module ships with a suite, and every change must keep
`Scripts/ForgeAI_Audit/`, `tests/` and `examples/` at **0 errors, 0 warnings**.
The framework is `ForgeAI.mqh` plus the module folders plus `examples/` and
`tests/`. No trading strategy is distributed with it.

 
---

## Features

- **Keras-like APIs:** `CSequential` and `CModel` (functional, multi-input / multi-output DAG) with unified `Save()` and `Load()` persistence
- **Layers:** Dense, LSTM, GRU, Bidirectional LSTM/GRU, Conv1D, MaxPool1D, Conv2D, MaxPool2D, Flatten, LayerNorm, 1D Self-Attention, Dropout, Softmax
- **Vision:** `CChartImageExtractor` (chart framebuffer BMP -> normalized RGB tensor) + native 2D CNN pipeline
- **Full backpropagation**, including BPTT for recurrent layers, written entirely in MQL5
- **Optimizers:** SGD (+momentum), Adam, AdamW, RMSProp
- **Losses & metrics:** MSE, MAE, binary / categorical cross-entropy, accuracy, categorical accuracy, R²
- **Gradient boosting (`CGBDTModel`):** native XGBoost-style GBDT — histogram CART trees, L2 / binary logistic / multiclass softmax objectives, `learning_rate`, `subsample`, `lambda`, `gamma`, deterministic seeds; `.fgb` binary and `.fgb.txt` text persistence; and a Python bridge (`tools/bridge/forgeai_xgboost_bridge.py`) that imports trained XGBoost / LightGBM models with no ONNX and no DLL. Offline leaf refit (`RefitLeaves` / `RefitLeavesWindow`) re-estimates leaf values with a leave-one-tree-out Newton step and a LightGBM-style `decay`, keeping the split structure frozen; `MomentumFlipEA_ForgeAI.mq5` exposes it as the opt-in `ML_ARCH_GBDT = 4` architecture.
- **Heterogeneous panel (`ML_ARCH_ENSEMBLE = 5`):** the reference EA can also run a
  committee of different architectures -Dense MLP, BiLSTM, BiGRU and the native GBDT- each
  trained independently on the same samples, publishing a single `P(favor)` that is the mean
  (or median) of every member's probability, so the EA thresholds stay valid. Members without
  memory consume the most recent slice of the wide `T * g_featDim` input; the purged and
  walk-forward validations report the accuracy of the blend, making it comparable with each
  architecture on its own. Artifacts are persisted per member and loaded all-or-nothing.

- **Financial Quantitative Metrics:** Sharpe Ratio, Sortino Ratio, Max Drawdown (Pct/Abs), Profit Factor, Expectancy, Recovery Factor
- **Numerical guards** for live trading (NaN/Inf containment)
- **Validation for time series:** `CPurgedKFold` (purge + embargo), `CWalkForwardEngine` (expanding & sliding OOS splits), permutation feature importance, out-of-sample scalers
- **Persistence:** binary v2 (plain), plus authenticated v3 (SHA-256 counter-mode keystream + tag, atomic writes). Protects model files from casual copying; not a defence against a decompiled `.ex5`.
- **`CInferenceEngine`:** frozen, allocation-light hot path for tick-by-tick prediction
- **Replay buffer & Continual Learning:** `CAutoFeedback` with FixMatch confidence filtering, anchor grounding, and `CChampionChallenger` rollback safeguards against degradation
- **Kernel layer (0.8.0):** `CForgeAIDiagnostics` structured log bus with per-code throttling, `SForgeAIIdentity` for artifact naming and deterministic seeds, validation helpers, and a plugin API (`CForgeAIPluginRegistry` + `IForgeAIPlugin` / `IForgeAIFeatureProvider`) so community modules attach without touching the core
  Roadmap items (OpenCL acceleration, AutoML, more layers) are tracked in [ROADMAP.md](ROADMAP.md).

---

## Quickstart (5 minutes)

**1. Install**

Download or clone ForgeAI into your terminal's data folder:

```
MQL5/Include/ForgeAI/        <- the library
MQL5/Scripts/ForgeAI_Audit/  <- the audit suites
MQL5/Include/ForgeAI/examples/  <- example EAs (copy to MQL5/Experts/ to compile as an EA)
```

(In MetaEditor: *File → Open Data Folder*.)

**2. Verify the install**

Compile and run `Scripts/ForgeAI_Audit/Audit01_Core.mq5`. Expected: all checks pass, log written to `MQL5/Files/ForgeAI_Audit_Log.txt`.

**3. Build, train, predict**

```cpp
#include <ForgeAI/ForgeAI.mqh>
 
// 1. Define the model: LSTM -> Dense -> Softmax (BUY / SELL / HOLD)
CSequential model;
model.Add(new CLSTMLayer(16, 10, 4, false, INIT_GLOROT_UNIFORM, "lstm1"));
model.Add(new CDenseLayer(16, AF_RELU,   INIT_GLOROT_UNIFORM, "dense1"));
model.Add(new CDenseLayer(3,  AF_LINEAR, INIT_GLOROT_UNIFORM, "logits"));
model.Add(new CSoftmaxLayer("softmax"));
 
// 2. Compile
CAdam                    optimizer(0.005);
CCategoricalCrossEntropy loss;
CCategoricalAccuracy     metric;
model.Compile(&optimizer, &loss, &metric);
model.Build(40);   // 10 timesteps x 4 features
 
// 3. Freeze for fast inference
CInferenceEngine engine;
engine.Freeze(&model);
 
vector probs;
engine.PredictFastVector(X_live, probs);   // probs[0]=BUY, [1]=SELL, [2]=HOLD
```

Full working example: [`examples/MultiClassLSTM_EA.mq5`](examples/MultiClassLSTM_EA.mq5) — the complete pipeline from the article (features, purge-gap split, out-of-sample scaling, LSTM, frozen inference, model + scaler persistence) as a runnable EA with a mandatory stop loss and take profit.

That example also demonstrates the discipline the library is built around: it evaluates the trained model against the majority-class baseline on unseen bars and **refuses to trade** if it does not beat it. With default settings on EURUSD H1 it does not beat the baseline, and it takes zero trades. That is the intended behaviour, not a bug.
<!-- Verified 2026-12-03: examples/MultiClassLSTM_EA.mq5 compiles 0 errors / 0 warnings; Strategy Tester run EURUSD H1 2026.11.01-2026.12.01 => accuracy 44.47% vs baseline 45.57% (edge -1.09 pp), 0 trades. -->
 
---

## Validation you can reproduce

Trust in a numerical library comes from checks, not claims. ForgeAI ships thirteen audit suites plus a benchmark harness that you can run yourself in MetaEditor:

| Suite                       | What it checks                                                        |
| --------------------------- | --------------------------------------------------------------------- |
| `Audit01_Core`              | numerics, activations, losses, gradient checks, optimizers            |
| `Audit02_Models`            | XOR, OLS, sin(x), moons, one-vs-rest, autoencoder, callbacks, metrics |
| `Audit03_Prod`              | persistence, encryption, inference engine, replay buffer, purged CV   |
| `Audit04_External`          | closed-form and IRLS/Newton solutions, hand-coded backprop cross-checks |
| `Audit05_Recurrent`         | LSTM / GRU gradients vs finite differences                            |
| `Audit06_ConvAndFunctional` | Conv1D, MaxPool1D, functional DAG forward / backward                  |
| `Audit13_Vision2D` | Conv2D, MaxPool2D, Flatten, CNN training, Save/Load, chart extractor (27 checks) |
| `Audit07_FinancialML`       | Sharpe, Sortino, MaxDD, Profit Factor, Walk-Forward & Champion/Challenger |
| `Audit08_v060`              | LayerNorm, self-attention, LR schedulers, gradient clipping, class weights |
| `Audit09_Bidirectional`     | BiLSTM / BiGRU shapes, both-direction gradients, `returnSequences` BPTT    |
| `Audit10_Coverage`          | normalizers, OOS scaler, data utils, inference, replay buffer, SQLite, purged CV, walk-forward, schedulers, checkpoints, encrypted persistence |
| `Audit11_Database`          | SQLite trade memory: open/close lifecycle, per-symbol and per-timeframe statistics, legacy migration, quote escaping |
| `Audit12_RuntimeOptimizer`  | runtime parameter search: AddParam validation, guard clauses, promotion margin, Reset() semantics |
| `Bench_Inference`           | frozen inference latency / throughput assertions                        |

<!-- CI: .github/workflows/forgeai-ci.yml runs the MetaEditor compile gate on a Windows runner when the repository variable METAEDITOR_PATH is set. Local usage: tools/ci/run_audits.ps1 (see docs/ci.md). -->
Last recorded matrix (the author's run, MT5 build 6410 x64, artifact dated 2026-12-14): **644 checks — 629 in the thirteen audit suites plus 15 in `Bench_Inference` — 0 recorded failures, 1 documented warning (overflow-safe softmax).** **This repository does not reproduce that figure:** the artifact `MQL5/Files/ForgeAI_Audit_Matrix.txt` is not versioned, and compiling and running the suites requires MetaTrader 5 on Windows. Run `tools/ci/run_audits.ps1` and the suites in your own terminal to produce a current matrix.

Per-suite (same recorded run): `Audit01` 70, `Audit02` 45, `Audit03` 90, `Audit04` 21, `Audit05` 9, `Audit06` 8, `Audit07` 14, `Audit08` 14, `Audit09` 23, `Audit10` 141, `Audit11` 91, `Audit12` 76, `Audit13` 27, `Bench_Inference` 15. `tests/TestKNNQLearning` adds 13 more (verified separately, 13/13) but is not an `AuditHarness` suite, so it is not counted in the 644.

> **On the 0.8.0 release:** that matrix was measured on the 0.7.0 numerics, and 0.8.0 does not change them — same layers, optimizers, losses, metrics and artifact schema, so existing weights and replay buffers still load. 0.8.0 adds the kernel layer (identity, diagnostics, plugins), rewrites the champion/challenger promotion rules and hardens the runtime optimizer; `tests/TestKernel.mq5` covers the new contracts. Every program in the tree was recompiled at 0 errors / 0 warnings after the change.

Benchmarks are published as three-run ranges, not best cases: see [docs/benchmarks.md](docs/benchmarks.md).

Reproduce the compile gate yourself (fails unless every program is clean):

```powershell
powershell -ExecutionPolicy Bypass -File tools\ci\run_audits.ps1 -SkipRun
```

## Benchmarks

<!-- Numbers measured with Bench_Inference v0.7.0 on 2026-12-02; see docs/benchmarks.md for the run context. -->

Measured with `CInferenceEngine` (10,000 calls after warm-up) on MT5 build 6230 (historical run; the current compile gate runs on build 6410),
x64, 16 CPU cores, 16 GB RAM, OpenCL unavailable. Full context and caveats:
[`docs/benchmarks.md`](docs/benchmarks.md).

| Architecture                       | Input     | Mean latency | Throughput      |
| ---------------------------------- | --------- | -----------: | --------------: |
| Dense MLP 20-64-32-3 + Softmax      | 20        | **1.201 µs** | 832,501 preds/s |
| LSTM 10x4 -> 16 -> 3               | 40 (10x4) | **10.887 µs**| 91,851 preds/s  |
| GRU 10x4 -> 16 -> 3                | 40 (10x4) | **11.258 µs**| 88,829 preds/s  |
| Conv1D 10x4 -> 8 filters -> 3      | 40 (10x4) | **3.191 µs** | 313,411 preds/s |
| LayerNorm + Self-Attention -> 3    | 40 (10x4) | **2.260 µs** | 442,576 preds/s |
| BiLSTM 10x4 -> 2x16 -> 3           | 40 (10x4) | **21.776 µs**| 45,922 preds/s  |
| BiGRU 10x4 -> 2x16 -> 3            | 40 (10x4) | **22.368 µs**| 44,706 preds/s  |

| Training (measured)                | Workload                 | Result            |
| ---------------------------------- | ------------------------ | ----------------- |
| `CSequential::Fit` (Adam, dense)    | 3 epochs x 2,000 samples | **26.7 ms**       |
| Throughput                          |                          | 224,391 samples/s |

Reproduce with `Scripts/ForgeAI_Audit/Bench_Inference.mq5`.
 
---

## 🤖 LLM & AI Agent Ecosystem (MCP Server & Agent Skills)

ForgeAI provides native tools and schemas for developers programming with **LLMs (Cursor, Claude Code, Gemini CLI, AutoGen, CrewAI)**:

- **Remote Cloudflare MCP Server**: Production MCP endpoint live at `https://forgeai-blc.pages.dev/mcp-server` for zero-setup AI tools.
- **Model Context Protocol (MCP Server)**: Exposes seven tools: strategy validation (`forgeai_validate_fss`), EA code generation (`forgeai_generate_ea`), system info (`forgeai_get_system_info`), architecture analysis (`forgeai_inspect_architecture`), framework install (`forgeai_install_framework`), MetaEditor compilation (`mql5_compile`) and model inspection (`forgeai_inspect_model`).
- **ForgeAI Strategy Specification (FSS JSON)**: [`schemas/fss_schema.json`](schemas/fss_schema.json) - Declarative strategy schema preventing code syntax hallucinations.
- **Agent Skill**: [`skills/forgeai_mql5_skill.md`](skills/forgeai_mql5_skill.md) - Pre-packaged prompt skill for AI coding assistants.
- **Integration Guide**: [`docs/llm_agent_integration.md`](docs/llm_agent_integration.md) & [`tools/mcp/README.md`](tools/mcp/README.md).

---

## A note on trading

ForgeAI is a **machine learning library**, not a trading strategy. Models trained on market data overfit easily, and past performance does not predict future results. The included examples demonstrate the API and the validation tooling; they are not investment advice.

## Contributing

Contributions are welcome, especially:

- new layers (BatchNorm, LayerNorm, attention)
- documentation and tutorials
- benchmarks on different hardware
- bug reports with a minimal reproducing script
  See [CONTRIBUTING.md](CONTRIBUTING.md) and the issues labeled [`good first issue`](../../labels/good%20first%20issue).

## Community

- Discussion and questions: [GitHub Discussions](../../discussions)
- MQL5 community: [MQL5 Article & CodeBase Draft](docs/mql5_article_draft.md)
## License & Copyright

ForgeAI uses a dual-licensing model.

### Open Source License

**GNU Affero General Public License v3.0 only (AGPL-3.0-only).**

ForgeAI may be used, modified, and distributed for personal, academic, research, community, and commercial purposes under AGPL-3.0-only, subject to its terms and conditions.

AGPL-3.0-only is not a non-commercial license. Its copyleft and source-availability requirements apply as specified in the license.

See `LICENSE` for the complete license text.

### Commercial License

Organizations and developers requiring alternative permissions for proprietary, closed-source products may inquire about a separate commercial licensing agreement.

Potential applications include:

- Proprietary Expert Advisors, indicators, and scripts.
- Commercial MQL5 products.
- Broker and institutional trading platforms.
- Enterprise and OEM integrations.
- Proprietary trading infrastructure.

Commercial permissions are granted only through a separate written agreement and are limited to the rights the licensor is authorized to grant.

See `LICENSE-COMMERCIAL.md` for details.

### Copyright and Contributions

Original project material is subject to the copyright of its respective authors. Community contributions remain the property of their respective contributors unless a separate written assignment provides otherwise.

See:

- `COPYRIGHT` — Copyright and ownership policy.
- `CONTRIBUTING.md` — Contribution process and Contributor License Agreement.
- `NOTICE` — Copyright and licensing summary.

**Repository:** [https://github.com/ikhode/forgeai](https://github.com/ikhode/forgeai)
