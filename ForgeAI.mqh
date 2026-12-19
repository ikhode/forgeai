//+------------------------------------------------------------------+
//|                                                       ForgeAI.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai        |
//|                                          License: AGPL-3.0-only / Commercial |
//+------------------------------------------------------------------+
//  PUBLIC API: this header is the ONLY supported entry point.
//  Include it and nothing else:
//      #include <ForgeAI/ForgeAI.mqh>
//  The layout of this file is the module map; docs/ARCHITECTURE.md
//  explains what belongs to the library and what does not.
//
//  Scope: small and medium CPU models (dense, 1D conv, LSTM/GRU,
//  attention) trained or fine-tuned inside MetaTrader 5, with no DLL
//  and no Python at runtime. It is not a research framework.
//+------------------------------------------------------------------+
#ifndef FORGEAI_MAIN_MQH
#define FORGEAI_MAIN_MQH

//--- Version: single source of truth (README/CHANGELOG must match)
#define FORGEAI_VERSION_MAJOR  0
#define FORGEAI_VERSION_MINOR  9
#define FORGEAI_VERSION_PATCH  0
#define FORGEAI_VERSION_STRING "0.9.0-rc1"
//--- Perfil de capacidades que los consumidores (EA, MCP) pueden publicar
#define FORGEAI_CAPABILITIES   "kernel+plugins+diagnostics+identity+champion_v2+vision_2d"

//--- 1. Core numerics: math guards, activations, tensors, autodiff
#include "core/MathOps.mqh"
#include "core/Kernel.mqh"          // contratos transversales: identidad, diagnostico, plugins
#include "core/Activations.mqh"
#include "core/Initializers.mqh"
#include "core/Serialization.mqh"      // pulls core/SecureIO.mqh
#include "core/AutoDiff.mqh"

//--- 2. Layers (all implement CBaseLayer)
#include "layers/BaseLayer.mqh"
#include "layers/DenseLayer.mqh"
#include "layers/DropoutLayer.mqh"
#include "layers/SoftmaxLayer.mqh"
#include "layers/LSTMLayer.mqh"
#include "layers/GRULayer.mqh"
#include "layers/Conv1DLayer.mqh"
#include "layers/Conv2DLayer.mqh"
#include "layers/MaxPool2DLayer.mqh"
#include "layers/FlattenLayer.mqh"
#include "layers/LayerNorm.mqh"
#include "layers/AttentionLayer.mqh"
#include "layers/Bidirectional.mqh"

//--- 2b. Vision Utilities
#include "utils/ChartImageExtractor.mqh"

//--- 3. Models: sequential stack + functional DAG
#include "models/Sequential.mqh"
#include "models/Model.mqh"
//--- 3b. GBDT nativo (estilo XGBoost/LightGBM) + puente Python
#include "models/GradientBoosting.mqh"

//--- 4. Optimizers and learning-rate schedulers
#include "optimizers/BaseOptimizer.mqh"
#include "optimizers/SGD.mqh"
#include "optimizers/Adam.mqh"
#include "optimizers/AdamW.mqh"
#include "optimizers/RMSProp.mqh"
#include "optimizers/Schedulers.mqh"

//--- 5. Losses and metrics
#include "losses/BaseLoss.mqh"
#include "losses/MSE.mqh"
#include "losses/MAE.mqh"
#include "losses/BinaryCrossEntropy.mqh"
#include "losses/CategoricalCrossEntropy.mqh"
#include "metrics/BaseMetric.mqh"
#include "metrics/Accuracy.mqh"
#include "metrics/CategoricalAccuracy.mqh"
#include "metrics/RSquared.mqh"
#include "metrics/FinancialMetrics.mqh"

//--- 6. Training callbacks
#include "callbacks/BaseCallback.mqh"
#include "callbacks/EarlyStopping.mqh"
#include "callbacks/ModelCheckpoint.mqh"

//--- 7. Validation and data preparation (leakage-aware)
#include "validation/PurgedCV.mqh"
#include "validation/FeatureImportance.mqh"
#include "validation/WalkForwardEngine.mqh"
#include "optimization/RuntimeOptimizer.mqh"
#include "utils/DataUtils.mqh"
#include "utils/Normalizer.mqh"
#include "utils/DataPipeline.mqh"
#include "features/FeatureFactory.mqh"
#include "features/TickBars.mqh"
#include "experimental/FeatureEvolution.mqh"
#include "utils/HUDDashboard.mqh"

//--- 8. Inference hot path for OnTick()
#include "inference/InferenceEngine.mqh"

//--- 9. Online feedback and anti-collapse (champion/challenger)
#include "feedback/ReplayBuffer.mqh"
#include "feedback/AutoFeedback.mqh"
#include "feedback/ChampionChallenger.mqh"

//--- 10. Reinforcement learning (non-parametric continuous Q-learning)
#include "rl/KNNQLearning.mqh"

//--- 11. Optional persistence: SQLite trade memory + agent state
#include "utils/DatabaseManager.mqh"

//--- 12. LEGACY: kept so existing user code still compiles.
//        Neither module is used by the framework itself; prefer the
//        native MQL5 vector/matrix types. See docs/ARCHITECTURE.md.
#include "core/Tensor.mqh"       // CTensor (superseded by vector/matrix)
#include "core/MatrixOps.mqh"    // MatVecMul/OuterAdd (superseded by matrix ops)

#endif // FORGEAI_MAIN_MQH
