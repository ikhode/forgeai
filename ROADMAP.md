# ForgeAI Public & Master Roadmap

This document outlines the development roadmap, feature additions, and platform enhancements for **ForgeAI** — the native Deep Learning framework and AI development ecosystem for MetaTrader 5 (MQL5).

---

## 🎯 Current Version: v0.9.0-rc1 (unified persistence, allocation-light hotpath inference)

- [x] **Dense MLPs**: Glorot/He init, 8 activations (`AF_RELU`, `AF_SIGMOID`, `AF_TANH`, `AF_LEAKY_RELU`, `AF_ELU`, `AF_SELU`, `AF_SWISH`, `AF_LINEAR`).
- [x] **Recurrent Layers**: `CLSTMLayer` and `CGRULayer` with full Backpropagation Through Time (BPTT). *(v0.6.1: the GRU reset gate was not applied in `Forward` and its BPTT omitted the cross-terms through the gate weights; both fixed and now verified against finite differences.)*
- [x] **1D Convolutions**: `CConv1DLayer` and `CMaxPool1DLayer` temporal sequence feature extractors.
- [x] **Layer Normalization**: `CLayerNorm` feature-wise normalization for deep recurrent and dense networks.
- [x] **Self-Attention Mechanism**: `CAttentionLayer` 1D Temporal Self-Attention layer with scaled dot-product scores.
- [x] **Functional API**: Multi-input / multi-output DAG computation graph (`CModel`).
- [x] **Inference Engine**: `CInferenceEngine` for allocation-light tick predictions in `OnTick()` (measured 1.2 µs dense, 10.9-11.3 µs LSTM/GRU, 21.8-22.4 µs bidirectional; see `docs/benchmarks.md`).
- [x] **Learning Rate Schedulers**: `CCosineAnnealingLR`, `CReduceLROnPlateau`, and `CStepLR`.
- [x] **Gradient Clipping**: `CLIP_BY_VALUE` and `CLIP_BY_NORM` gradient clipping bounds in `CSequential::Fit`.
- [x] **Class Weighting**: Weighted loss in `CCategoricalCrossEntropy` for handling class imbalances (BUY / SELL / HOLD).
- [x] **Leak-Free Validation**: `CPurgedKFold` (purging & embargoing for time-series) and permutation `CFeatureImportance`.
- [x] **Persistence & Security**: Binary v2 + authenticated v3 model IO (`SecureIO`: SHA-256 counter-mode keystream + tag, atomic writes; not AES).
- [x] **Cross-cutting Kernel (v0.8.0)**: `core/Kernel.mqh` — artifact identity with deterministic seeds (`SForgeAIIdentity`, `ForgeAI_BuildArtifactName`, `ForgeAI_ApplySeed`), diagnostic bus with per-code throttling (`CForgeAIDiagnostics`), validation helpers and the community plugin API (`IForgeAIPlugin`, `IForgeAIFeatureProvider`, `CForgeAIPluginRegistry`).
- [x] **Champion/Challenger v2 (v0.8.0)**: `Init()` resumes the persisted champion, loads are verified, metric presence is explicit, and `PROMOTE_BY_WINRATE` now measures model accuracy on the holdout instead of PnL win-rate.
- [x] **Runtime optimizer hardening (v0.8.0)**: parameter definitions validated, unmeasured champions replaced deterministically, and the promotion threshold fixed for non-positive fitness.
- [x] **Online Feedback**: `CReplayBuffer` & `CAutoFeedback` closed-loop weight updates without model collapse.

---

## 🚀 Version 0.9.0 — Performance & Core Ecosystem (Planned)

- [ ] **OpenCL Acceleration Exploration**: Optional GPU/OpenCL matrix buffer acceleration for large-scale training batches.
- [x] **Bidirectional Recurrent Layers**: `CBidirectionalLSTM` and `CBidirectionalGRU` (`layers/Bidirectional.mqh`, verified by `Audit09_Bidirectional`, 23/23 checks).
- [x] **Automated CI Benchmarking**: `tools/ci/run_audits.ps1` compile gate (0 errors / 0 warnings) plus `.github/workflows/forgeai-ci.yml`; see `docs/ci.md`.
- [ ] **PyTorch / NumPy Weight Bridge**: Utility scripts to inspect and import/export binary model weight matrices.

---

## 🎨 Version 1.0.0 — ForgeAI Studio: Native MQL5 AI Playground

Transforming ForgeAI into an end-to-end visual strategy development environment, neural network builder, and Expert Advisor generator.

### 🧱 1. ForgeAI Strategy Specification (FSS)
- [ ] **FSS Intermediary Schema**: Structured JSON specification bridging Visual Graphs, Neural Models, Indicators, Risk Rules, and MQL5 Code Generators.
- [ ] **Schema Validator & Parser**: Client/server validation of strategy nodes before code compilation.

### 🖥️ 2. Módulo A — EA Visual Builder (React Flow)
- [ ] **Node-Based Flow Canvas**: Connect Market Data ➔ Technical Indicators ➔ ForgeAI Model ➔ Trading Logic ➔ Risk Management.
- [ ] **Parametric Node Configuration**: Drag-and-drop indicator parameters, SL/TP rules, and position sizing.

### 🧠 3. Módulo B — Neural Model Builder
- [ ] **Visual Layer Graph**: Drag-and-drop Dense, LSTM, GRU, Conv1D, LayerNorm, Attention, Softmax layers.
- [ ] **Dynamic Shape Inspector**: Calculates tensor shapes, parameter counts, and validates layer incompatibilities in real-time.

### 📝 4. Módulo C — MQL5 Playground (Monaco Editor)
- [ ] **Monaco IDE Integration**: MQL5 syntax highlighting, autocompletion for ForgeAI API, error checking, and `.mq5` export.

### 🔗 5. Módulo D — MT5 Execution Bridge & Local Agent
- [ ] **Windows Local Agent**: Lightweight agent connecting Studio to local MetaEditor for CLI compilation (`metaeditor.exe /compile`).
- [ ] **Strategy Tester Integration**: Automated backtesting, equity curve rendering, Profit Factor, Sharpe, and Drawdown analytics.

### 🤖 6. Módulo E — AI Strategy Assistant
- [ ] **Prompt-to-FSS Generator**: Natural language prompt translation into validated FSS strategy specifications and MQL5 code.

---

## 🤝 Community & Contributions

We welcome community feedback and contributions! Feel free to pick up an open issue or suggest a feature on [GitHub](https://github.com/ikhode/forgeai).
