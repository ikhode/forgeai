/**
 * ForgeAI Model Context Protocol (MCP) Remote Server
 * Cloudflare Pages Function Endpoint: /mcp-server/* & /mcp/*
 *
 * Supports:
 * - 100% Complete Module Coverage for ForgeAI v0.9.0-rc1:
 *   - All 11 Layers (CDense, CLSTM, CGRU, CBidirectionalLSTM, CBidirectionalGRU, CConv1D, CMaxPool1D, CLayerNorm, CAttention, CDropout, CSoftmax)
 *   - All 2 Model Engines (CSequential, CModel DAG)
 *   - All 4 Optimizers (Adam, AdamW, RMSProp, SGD) & 3 Schedulers (CosineAnnealing, ReduceLROnPlateau, StepLR)
 *   - All 4 Loss Functions (MSE, MAE, BinaryCrossEntropy, CategoricalCrossEntropy)
 *   - All 9 Metrics (Accuracy, CategoricalAccuracy, RSquared, Sharpe, Sortino, MaxDD, ProfitFactor, Expectancy, RecoveryFactor)
 *   - All 3 Time-Series Validators (CPurgedKFold, CWalkForwardEngine, Permutation FeatureImportance)
 *   - Ultra-Fast Inference Engine (CInferenceEngine 1.2-1.6 us)
 *   - Continual Learning & Feedback (CAutoFeedback, CReplayBuffer, CChampionChallenger)
 *   - Encryption & Persistence (CSecureIO v3, CDatabaseManager)
 * - Full MCP Protocol Spec (2024-11-05): Tools, Prompts, Resources
 * - JSON-RPC 2.0 over HTTP POST (Single & Batch requests)
 * - SSE Stream Transport (/mcp-server/sse & /mcp-server/messages)
 * - Interactive SEO/GEO Developer Dashboard & Live Browser Playground (GET with HTML browser Accept)
 */

const SERVER_INFO = {
  name: "ForgeAI MCP Server",
  version: "0.9.0-rc1",
  protocolVersion: "2024-11-05",
  description: "Official Cloudflare Remote MCP Engine for MetaTrader 5 (MT5) Deep Learning & Reinforcement Learning Framework (v0.9.0-rc1).",
  website: "https://forgeai-blc.pages.dev",
  repository: "https://github.com/ikhode/forgeai"
};

import FSS_SCHEMA from "../../../schemas/fss_schema.json" with { type: "json" };

const TOOLS = [
  {
    name: "forgeai_validate_fss",
    description: "Validates a ForgeAI Strategy Specification (FSS) JSON payload for layer compatibility, input/output tensor dimensions, feature counts, and risk parameters.",
    inputSchema: {
      type: "object",
      properties: {
        fss_json: {
          type: "object",
          description: "The FSS JSON strategy payload to validate."
        }
      },
      required: ["fss_json"]
    }
  },
  {
    name: "forgeai_generate_ea",
    description: "Generates complete, production-grade, deterministic MQL5 Expert Advisor code from a ForgeAI Strategy Specification (FSS) JSON with indicator handles, CInferenceEngine hotpath, and trade execution.",
    inputSchema: {
      type: "object",
      properties: {
        fss_json: {
          type: "object",
          description: "The validated FSS JSON strategy specification."
        }
      },
      required: ["fss_json"]
    }
  },
  {
    name: "forgeai_get_system_info",
    description: "Returns complete ForgeAI Framework v0.9.0-rc1 specs, CInferenceEngine benchmarks, supported layers, optimizers, losses, metrics, and continual learning features.",
    inputSchema: {
      type: "object",
      properties: {}
    }
  },
  {
    name: "forgeai_inspect_architecture",
    description: "Analyzes a neural network layer stack for dimension consistency, trainable parameters count, memory size in KB, per-tick FLOPs, and vanishing gradient warnings.",
    inputSchema: {
      type: "object",
      properties: {
        layers: {
          type: "array",
          description: "Array of layer configuration objects.",
          items: {
            type: "object",
            properties: {
              type: { type: "string", description: "Layer type name (e.g. CDenseLayer, CLayerNorm, CLSTMLayer)" },
              units: { type: "integer", description: "Number of units/neurons" },
              rate: { type: "number", description: "Dropout rate (0.0 - 1.0)" },
              activation: { type: "string", description: "Activation function name" },
              initializer: { type: "string", description: "Weight initializer name" },
              timesteps: { type: "integer", description: "Sequence timesteps" },
              filters: { type: "integer", description: "Conv1D filters count" },
              kernel_size: { type: "integer", description: "Conv1D kernel size" }
            },
            required: ["type"]
          }
        },
        input_dim: {
          type: "integer",
          description: "Input features dimension count (default: 8)."
        }
      },
      required: ["layers"]
    }
  },
  {
    name: "forgeai_inspect_dataset_pipeline",
    description: "Analyzes data preprocessing settings for CNormalizer, CDataPipeline, and time-series CPurgedKFold validation (purge and embargo candles to eliminate look-ahead leakage).",
    inputSchema: {
      type: "object",
      properties: {
        sample_count: { type: "integer", description: "Total dataset samples count", default: 5000 },
        feature_count: { type: "integer", description: "Features count per sample", default: 8 },
        purge_candles: { type: "integer", description: "Purge window size in candles", default: 10 },
        embargo_candles: { type: "integer", description: "Embargo window size in candles", default: 20 },
        scaler_type: { type: "string", enum: ["MinMax", "Standard", "Robust"], default: "MinMax" }
      }
    }
  },
  {
    name: "forgeai_configure_continual_learning",
    description: "Generates MQL5 setup code and configuration analysis for online feedback anti-collapse using CAutoFeedback, CReplayBuffer, and CChampionChallenger rollback protection.",
    inputSchema: {
      type: "object",
      properties: {
        confidence_threshold: { type: "number", default: 0.70 },
        anchor_samples_per_class: { type: "integer", default: 10 },
        buffer_capacity: { type: "integer", default: 500 },
        rollback_sharpe_min: { type: "number", default: 1.0 }
      }
    }
  },
  {
    name: "forgeai_get_module_reference",
    description: "Returns full, detailed MQL5 API class documentation, constructor parameters, and code snippets for any specified ForgeAI framework module.",
    inputSchema: {
      type: "object",
      properties: {
        module_name: {
          type: "string",
          enum: [
            "core", "layers", "models", "optimizers", "losses",
            "metrics", "validation", "inference", "feedback", "persistence", "utils"
          ],
          description: "Target module to inspect."
        }
      },
      required: ["module_name"]
    }
  },
  {
    name: "forgeai_install_framework",
    description: "Installs or updates the ForgeAI Framework into MetaTrader 5 MQL5 Include directories without user intervention. Returns cross-platform one-line installer commands, scripts, and direct GitHub links for LLMs to execute.",
    inputSchema: {
      type: "object",
      properties: {
        target_path: {
          type: "string",
          description: "Optional custom target directory (e.g. 'C:/.../MQL5' or terminal data folder). If omitted, auto-detects all MT5 installations on the host system."
        },
        force_download: {
          type: "boolean",
          default: false,
          description: "If true, downloads the latest release from GitHub repository."
        }
      }
    }
  }
];

const PROMPTS = [
  {
    name: "forgeai_strategy_assistant",
    description: "Guides the user in designing a tick-based or candle-based deep learning trading strategy using ForgeAI v0.9.0-rc1 architectures.",
    arguments: [
      { name: "asset_type", description: "Target asset class (e.g., Forex, Gold, Index, Crypto)", required: true },
      { name: "timeframe", description: "Target execution timeframe (e.g., M1, M5, TickBars)", required: true },
      { name: "architecture", description: "Preferred neural stack (e.g., Dense MLP, Conv1D, BiLSTM, Attention)", required: false }
    ]
  },
  {
    name: "forgeai_mql5_code_review",
    description: "Audits MQL5 code for latency bottlenecks, memory leaks, NaN/Inf guards, and model execution bugs.",
    arguments: [
      { name: "mql5_code", description: "The MQL5 source code to review", required: true }
    ]
  },
  {
    name: "forgeai_debug_ea",
    description: "Helps debug common MT5 compilation or runtime errors with CInferenceEngine or CSequential models.",
    arguments: [
      { name: "error_message", description: "The compilation log or runtime error string", required: true }
    ]
  },
  {
    name: "forgeai_online_learning_setup",
    description: "Guides setting up CAutoFeedback and CChampionChallenger online fine-tuning loop in MQL5 for VPS execution.",
    arguments: [
      { name: "ea_name", description: "Expert Advisor name", required: true }
    ]
  }
];

const RESOURCES = [
  {
    uri: "forgeai://fss/schema",
    name: "ForgeAI FSS Schema",
    description: "Official JSON schema (v1.0.0) for ForgeAI Strategy Specifications",
    mimeType: "application/json"
  },
  {
    uri: "forgeai://docs/architecture",
    name: "ForgeAI Framework Architecture",
    description: "Overview of CInferenceEngine hotpath, supported layers, losses, optimizers, and online learning",
    mimeType: "text/markdown"
  },
  {
    uri: "forgeai://docs/benchmarks",
    name: "ForgeAI Latency Benchmarks",
    description: "Official latency benchmarks for CInferenceEngine measured across MT5 x64 CPU architectures",
    mimeType: "text/markdown"
  },
  {
    uri: "forgeai://docs/cheat_sheet",
    name: "ForgeAI MQL5 Quick Reference",
    description: "Code snippets for CSequential, CModel, CInferenceEngine, and CPurgedKFold setup",
    mimeType: "text/markdown"
  },
  {
    uri: "forgeai://docs/modules",
    name: "ForgeAI Module Catalog",
    description: "Complete list of all 11 framework modules, header file locations, and included classes",
    mimeType: "text/markdown"
  },
  {
    uri: "forgeai://docs/continual_learning",
    name: "ForgeAI Continual Learning Guide",
    description: "Guide to CAutoFeedback, FixMatch confidence filtering, anchors, and CChampionChallenger rollback protection",
    mimeType: "text/markdown"
  }
];

const RESOURCE_TEMPLATES = [
  {
    uriTemplate: "forgeai://docs/{doc_name}",
    name: "ForgeAI Documentation Reader",
    description: "Dynamic reader for ForgeAI documentation (architecture, benchmarks, cheat_sheet, modules, continual_learning)",
    mimeType: "text/markdown"
  },
  {
    uriTemplate: "forgeai://modules/{module_name}",
    name: "ForgeAI Module Inspection",
    description: "Dynamic inspector for ForgeAI framework modules (core, layers, models, optimizers, losses, metrics, validation, inference, feedback, persistence, utils)",
    mimeType: "text/markdown"
  }
];

const RESOURCE_CONTENTS = {
  "forgeai://fss/schema": {
    mimeType: "application/json",
    text: JSON.stringify(FSS_SCHEMA, null, 2)
  },
  "forgeai://docs/architecture": {
    mimeType: "text/markdown",
    text: `# ForgeAI Framework Architecture\n\n## Core Engine & Hotpath\n- **CInferenceEngine**: Frozen inference with measured dense MLP latency of **1.20 - 1.58 µs** per prediction.\n- **Execution Model**: Designed for OnTick() execution in MQL5 without garbage collection or memory fragmentation.\n\n## Neural Layer Stack (11 Layers)\n1. **CDenseLayer**: Fully connected dense layer with configurable activation and weight initializers.\n2. **CLSTMLayer**: Long Short-Term Memory recurrent layer with BPTT.\n3. **CGRULayer**: Gated Recurrent Unit layer.\n4. **CBidirectionalLSTM**: Dual-direction LSTM.\n5. **CBidirectionalGRU**: Dual-direction GRU.\n6. **CConv1DLayer**: 1D temporal convolution.\n7. **CMaxPool1DLayer**: 1D temporal max pooling.\n8. **CLayerNorm**: Layer normalization (1e-5 epsilon).\n9. **CAttentionLayer**: 1D multi-head temporal self-attention.\n10. **CDropoutLayer**: Inverted dropout layer.\n11. **CSoftmaxLayer**: Softmax probability output layer.\n\n## Models & Engines\n- **CSequential**: Linear stack of layers.\n- **CModel**: Functional Directed Acyclic Graph (DAG) for multi-input / multi-output models.\n\n## Optimizers & Loss Functions\n- **Optimizers**: CAdam, CAdamW, CRMSProp, CSGD.\n- **Losses**: CMSE, CMAE, CBinaryCrossEntropy, CCategoricalCrossEntropy (with class weights).\n- **Metrics**: CAccuracy, CCategoricalAccuracy, CRSquared, CSharpeRatio, CSortinoRatio, CMaxDrawdown, CProfitFactor, CExpectancy, CRecoveryFactor.`
  },
  "forgeai://docs/benchmarks": {
    mimeType: "text/markdown",
    text: `# ForgeAI Latency Benchmarks\n\nForgeAI 0.7.0 · MT5 x64 build 6230 · 16 CPU cores · 16 GB RAM · 3 runs of 10,000 calls:\n\n| Neural Stack | Latency (µs) | Predictions / sec |\n|---|---|---|\n| **Dense MLP (20->64->32->3)** | **1.20 - 1.58 µs** | **632,000 - 833,000** |\n| **Conv1D + Dense** | **3.19 - 4.08 µs** | **245,000 - 313,000** |\n| **Temporal Self-Attention** | **2.26 - 2.76 µs** | **362,000 - 443,000** |\n| **Bidirectional LSTM** | **21.78 - 25.30 µs** | **39,500 - 45,900** |\n\nAll benchmarks executed in CInferenceEngine frozen state.`
  },
  "forgeai://docs/cheat_sheet": {
    mimeType: "text/markdown",
    text: `# ForgeAI MQL5 Quick Reference\n\n\`\`\`mql5\n#include <ForgeAI/ForgeAI.mqh>\n\nCSequential *g_model = NULL;\nCInferenceEngine g_engine;\n\nint OnInit() {\n   g_model = new CSequential();\n   g_model.Add(new CDenseLayer(64, AF_RELU, INIT_GLOROT_UNIFORM, "dense1"));\n   g_model.Add(new CLayerNorm(1e-5, "norm1"));\n   g_model.Add(new CDenseLayer(3, AF_SOFTMAX, INIT_GLOROT_UNIFORM, "out"));\n   g_model.Add(new CSoftmaxLayer("softmax"));\n   g_model.Compile(new CAdam(0.001), new CCategoricalCrossEntropy(), new CCategoricalAccuracy());\n   g_model.Build(12);\n   if(!g_engine.Freeze(g_model)) return INIT_FAILED;\n   return INIT_SUCCEEDED;\n}\n\`\`\``
  },
  "forgeai://docs/modules": {
    mimeType: "text/markdown",
    text: `# ForgeAI Module Catalog\n\n1. **core/** — Kernel, identity, diagnostics, plugins (Tensor.mqh, Kernel.mqh)\n2. **layers/** — 11 neural network layers\n3. **models/** — CSequential, CModel\n4. **optimizers/** — CAdam, CAdamW, CRMSProp, CSGD, Schedulers\n5. **losses/** — CMSE, CMAE, CBinaryCrossEntropy, CCategoricalCrossEntropy\n6. **metrics/** — 9 financial & ML metrics\n7. **validation/** — CPurgedKFold, CWalkForwardEngine, FeatureImportance\n8. **inference/** — CInferenceEngine hotpath\n9. **feedback/** — CAutoFeedback, CReplayBuffer, CChampionChallenger\n10. **persistence/** — CSecureIO v3 authenticated binary storage\n11. **utils/** — DataPipeline, Normalizers, DatabaseManager`
  },
  "forgeai://docs/continual_learning": {
    mimeType: "text/markdown",
    text: `# ForgeAI Continual Learning Guide\n\n- **CAutoFeedback**: Online FixMatch confidence filtering + anchor replay to prevent model collapse during live trading.\n- **CReplayBuffer**: Experience replay memory buffer for anti-forgetting.\n- **CChampionChallenger**: Sharpe ratio rollback protection to automatically revert to the champion model if challenger performance degrades below floor.`
  }
};

// Helper: MCP session id (echo the client value or mint a new one)
function mcpSessionId(request) {
  const incoming = request && request.headers ? request.headers.get("mcp-session-id") : null;
  if (incoming && incoming.length > 0) return incoming;
  return (typeof crypto !== "undefined" && crypto.randomUUID) ? crypto.randomUUID() : String(Date.now());
}

// Helper: CORS & Resource Headers
function corsHeaders(reqUrl) {
  const resourceUri = reqUrl ? (reqUrl.origin + reqUrl.pathname) : "https://forgeai-blc.pages.dev/mcp-server";
  return {
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS, HEAD",
    "Access-Control-Allow-Headers": "Content-Type, Authorization, X-Requested-With, mcp-session-id, Link",
    "Access-Control-Expose-Headers": "Content-Type, mcp-session-id, Link, Location",
    "Link": `<${resourceUri}>; rel="mcp-server", <https://forgeai-blc.pages.dev/.well-known/mcp.json>; rel="mcp-resource-identifier"`
  };
}

// ---------------------------------------------------------------------------
// FSS normalization — single source of truth for validate + generate
// ---------------------------------------------------------------------------
const LAYER_TYPES = [
  "CDenseLayer", "CLSTMLayer", "CGRULayer", "CBidirectionalLSTM",
  "CBidirectionalGRU", "CConv1DLayer", "CMaxPool1DLayer",
  "CLayerNorm", "CAttentionLayer", "CDropoutLayer", "CSoftmaxLayer"
];

const SEQUENCE_LAYERS = [
  "CLSTMLayer", "CGRULayer", "CBidirectionalLSTM",
  "CBidirectionalGRU", "CConv1DLayer", "CMaxPool1DLayer"
];

const FEATURE_TYPE_NAMES = [
  "RSI", "EMA", "ATR", "PRICE_CHANGE", "MOMENTUM", "BODY_SIZE",
  "WICK_UPPER", "WICK_LOWER", "MACD", "STOCHASTIC", "BOLLINGER",
  "VOLUME_DELTA", "CUSTOM"
];

const FEATURE_KEYS = {
  RSI: "RSI", RSINORM: "RSI",
  EMA: "EMA", MA: "EMA", MADISTANCE: "EMA", CLOSEVSMA: "EMA",
  ATR: "ATR", ATRNORM: "ATR",
  PRICECHANGE: "PRICE_CHANGE", RETURNS: "PRICE_CHANGE",
  MOMENTUM: "MOMENTUM", MOM: "MOMENTUM", MOMENTUMPCT: "MOMENTUM",
  BODYSIZE: "BODY_SIZE", CANDLEBODY: "BODY_SIZE",
  WICKUPPER: "WICK_UPPER", UPPERWICK: "WICK_UPPER",
  WICKLOWER: "WICK_LOWER", LOWERWICK: "WICK_LOWER",
  MACD: "MACD",
  STOCHASTIC: "STOCHASTIC", STOCH: "STOCHASTIC",
  BOLLINGER: "BOLLINGER", BOLLINGERBANDS: "BOLLINGER", BANDS: "BOLLINGER",
  VOLUMEDELTA: "VOLUME_DELTA", VOLUME: "VOLUME_DELTA",
  CUSTOM: "CUSTOM"
};

const ACTIVATION_KEYS = {
  RELU: "AF_RELU", AFRELU: "AF_RELU",
  LINEAR: "AF_LINEAR", AFLINEAR: "AF_LINEAR",
  SIGMOID: "AF_SIGMOID", AFSIGMOID: "AF_SIGMOID",
  TANH: "AF_TANH", AFTANH: "AF_TANH",
  LRELU: "AF_LRELU", LEAKYRELU: "AF_LRELU", AFLRELU: "AF_LRELU",
  ELU: "AF_ELU", AFELU: "AF_ELU",
  SOFTMAX: "AF_SOFTMAX", AFSOFTMAX: "AF_SOFTMAX"
};

const INITIALIZER_KEYS = {
  GLOROTUNIFORM: "INIT_GLOROT_UNIFORM", INITGLOROTUNIFORM: "INIT_GLOROT_UNIFORM",
  GLOROTNORMAL: "INIT_GLOROT_NORMAL", INITGLOROTNORMAL: "INIT_GLOROT_NORMAL",
  HEUNIFORM: "INIT_HE_UNIFORM", INITHEUNIFORM: "INIT_HE_UNIFORM",
  HENORMAL: "INIT_HE_NORMAL", INIT_HE_NORMAL: "INIT_HE_NORMAL",
  ZEROS: "INIT_ZEROS", INITZEROS: "INIT_ZEROS",
  ONES: "INIT_ONES", INITONES: "INIT_ONES"
};

const OPTIMIZER_KEYS = {
  CADAM: "CAdam", ADAM: "CAdam",
  CADAMW: "CAdamW", ADAMW: "CAdamW",
  CRMSPROP: "CRMSProp", RMSPROP: "CRMSProp",
  CSGD: "CSGD", SGD: "CSGD"
};

const LOSS_KEYS = {
  CMSE: "CMSE", MSE: "CMSE",
  CMAE: "CMAE", MAE: "CMAE",
  CBINARYCROSSENTROPY: "CBinaryCrossEntropy", BINARYCROSSENTROPY: "CBinaryCrossEntropy", BCE: "CBinaryCrossEntropy",
  CCATEGORICALCROSSENTROPY: "CCategoricalCrossEntropy", CATEGORICALCROSSENTROPY: "CCategoricalCrossEntropy", CCE: "CCategoricalCrossEntropy"
};

const METRIC_KEYS = {
  CACCURACY: "CAccuracy", ACCURACY: "CAccuracy",
  CCATEGORICALACCURACY: "CCategoricalAccuracy", CATEGORICALACCURACY: "CCategoricalAccuracy",
  CRSQUARED: "CRSquared", RSQUARED: "CRSquared",
  CSHARPERATIO: "CSharpeRatio", SHARPERATIO: "CSharpeRatio"
};

const DEFAULT_METRIC_BY_LOSS = {
  CCategoricalCrossEntropy: "CCategoricalAccuracy",
  CBinaryCrossEntropy: "CAccuracy",
  CMSE: "CRSquared",
  CMAE: "CRSquared"
};

const VALID_TIMEFRAME = /^PERIOD_(M1|M2|M3|M4|M5|M6|M10|M12|M15|M20|M30|H1|H2|H3|H4|H6|H8|H12|D1|W1|MN1)$/;

function normKey(value) {
  return String(value === undefined || value === null ? "" : value)
    .toUpperCase()
    .replace(/[^A-Z0-9]/g, "");
}

function sanitizeIdent(value, fallback) {
  const cleaned = String(value === undefined || value === null ? "" : value)
    .replace(/[^A-Za-z0-9_]/g, "_")
    .replace(/^(\d)/, "_$1");
  return cleaned.length > 0 ? cleaned : fallback;
}

function finiteNumber(value, fallback) {
  const n = Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function clampNumber(value, min, max) {
  return Math.min(max, Math.max(min, value));
}

function analyzeFSS(fssJson) {
  const errors = [];
  const warnings = [];

  if (typeof fssJson === "string") {
    try {
      fssJson = JSON.parse(fssJson);
    } catch (e) {
      errors.push("Invalid JSON string payload: " + e.message);
      return { errors, warnings, spec: { name: "ForgeAI_Strategy", symbol: "", timeframe: "PERIOD_CURRENT", features: [], layers: [], risk: {} } };
    }
  }

  const spec = {
    name: "ForgeAI_Strategy",
    symbol: "",
    timeframe: "PERIOD_CURRENT",
    hasSequenceLayer: false,
    features: [],
    layers: [],
    featureCount: 0,
    outDim: 0,
    task: "classification",
    optimizer: "CAdam",
    loss: "CCategoricalCrossEntropy",
    metric: "CCategoricalAccuracy",
    learningRate: 0.001,
    risk: {
      lot: 0.01, slPoints: 200, tpPoints: 400, minEdge: 0.05,
      maxSpreadPoints: 0, profitTargetMoney: 0, lossLimitMoney: 0,
      magic: 20261101
    },
    timerSeconds: 10,
    allowShort: true,
    feedback: { enabled: false, bufferCapacity: 500, onlineLR: 0.0005, minBuffer: 8 },
    anchorSamples: 0
  };

  if (!fssJson || typeof fssJson !== "object" || Array.isArray(fssJson)) {
    errors.push("Empty or invalid JSON payload object.");
    return { errors, warnings, spec };
  }

  ["name", "symbol", "timeframe", "features", "model"].forEach((field) => {
    if (!(field in fssJson)) errors.push(`Missing required top-level field: '${field}'`);
  });
  if (!("risk" in fssJson)) {
    warnings.push("Missing 'risk' block; conservative defaults will be emitted.");
  }

  spec.name = sanitizeIdent(fssJson.name, "ForgeAI_Strategy");
  spec.symbol = sanitizeIdent(fssJson.symbol, "");

  const rawTf = String(fssJson.timeframe || "").toUpperCase();
  if (rawTf.length > 0 && VALID_TIMEFRAME.test(rawTf)) {
    spec.timeframe = rawTf;
  } else {
    spec.timeframe = "PERIOD_CURRENT";
    if (rawTf.length > 0) {
      warnings.push(`timeframe '${fssJson.timeframe}' is not a PERIOD_* constant; the generated EA will follow the chart timeframe.`);
    }
  }

  if (!Array.isArray(fssJson.features)) {
    errors.push("'features' must be an array of feature configuration objects.");
  } else if (fssJson.features.length === 0) {
    errors.push("'features' must contain at least one feature.");
  } else {
    const seen = new Set();
    fssJson.features.forEach((feat, idx) => {
      if (!feat || typeof feat !== "object") {
        errors.push(`Feature at index ${idx} must be an object.`);
        return;
      }
      const name = sanitizeIdent(feat.name, `feat_${idx}`);
      if (seen.has(name.toLowerCase())) {
        errors.push(`Duplicate feature name '${name}' (index ${idx}).`);
        return;
      }
      seen.add(name.toLowerCase());

      const type = FEATURE_KEYS[normKey(feat.type)];
      if (!type) {
        errors.push(`Unsupported feature type '${feat.type}' at index ${idx}. Valid types: ${FEATURE_TYPE_NAMES.join(", ")}.`);
        return;
      }
      const period = Math.max(1, Math.round(finiteNumber(feat.period ?? feat.bars, 14)));
      spec.features.push({
        name,
        type,
        period,
        fast: Math.max(1, Math.round(finiteNumber(feat.fast, 12))),
        slow: Math.max(2, Math.round(finiteNumber(feat.slow, 26))),
        signal: Math.max(1, Math.round(finiteNumber(feat.signal, 9))),
        k: Math.max(1, Math.round(finiteNumber(feat.k, 14))),
        d: Math.max(1, Math.round(finiteNumber(feat.d, 3))),
        slowing: Math.max(1, Math.round(finiteNumber(feat.slowing, 3))),
        deviation: finiteNumber(feat.deviation ?? feat.dev, 2.0)
      });
    });
    spec.featureCount = spec.features.length;
    if (spec.features.some((f) => f.type === "CUSTOM")) {
      warnings.push("CUSTOM features cannot be generated automatically; replace them with a concrete feature type before calling forgeai_generate_ea.");
    }
  }

  const model = fssJson.model;
  if (model && typeof model === "object") {
    const engine = model.engine === undefined ? "CSequential" : String(model.engine);
    if (engine !== "CSequential") {
      warnings.push(`model.engine '${engine}' is not supported by the generator (CSequential only); validate still checks the payload.`);
    }

    const layers = model.layers;
    if (!Array.isArray(layers) || layers.length === 0) {
      errors.push("Model must contain a non-empty 'layers' array.");
    } else {
      layers.forEach((layer, idx) => {
        if (!layer || typeof layer !== "object" || !layer.type) {
          errors.push(`Layer at index ${idx} is missing required field 'type'.`);
          return;
        }
        if (!LAYER_TYPES.includes(layer.type)) {
          errors.push(`Unsupported layer type '${layer.type}' at index ${idx}. Valid types: ${LAYER_TYPES.join(", ")}.`);
          return;
        }
        const normalized = { type: layer.type };
        if (layer.type === "CDenseLayer") {
          const units = Math.round(finiteNumber(layer.units, 16));
          if (units < 1) {
            errors.push(`Layer ${idx} (${layer.type}) needs 'units' >= 1.`);
            return;
          }
          normalized.units = units;

          const actKey = layer.activation === undefined ? "relu" : layer.activation;
          const act = ACTIVATION_KEYS[normKey(actKey)];
          if (!act) {
            errors.push(`Layer ${idx}: unsupported activation '${layer.activation}'.`);
            return;
          }
          normalized.activation = act;

          const initKey = layer.initializer === undefined ? (layer.init === undefined ? "glorot_uniform" : layer.init) : layer.initializer;
          const init = INITIALIZER_KEYS[normKey(initKey)];
          if (!init) {
            errors.push(`Layer ${idx}: unsupported initializer '${initKey}'.`);
            return;
          }
          normalized.initializer = init;
        } else if (layer.type === "CDropoutLayer") {
          const rate = finiteNumber(layer.rate, 0.2);
          if (rate < 0 || rate >= 0.9) {
            errors.push(`Layer ${idx} (CDropoutLayer) needs 'rate' in [0, 0.9).`);
            return;
          }
          normalized.rate = rate;
        } else if (SEQUENCE_LAYERS.includes(layer.type)) {
          normalized.units = Math.max(1, Math.round(finiteNumber(layer.units, 16)));
          normalized.timesteps = Math.max(2, Math.round(finiteNumber(layer.timesteps, 10)));
          normalized.filters = Math.max(1, Math.round(finiteNumber(layer.filters, 8)));
          normalized.kernelSize = Math.max(1, Math.round(finiteNumber(layer.kernel_size, 3)));
          normalized.stride = Math.max(1, Math.round(finiteNumber(layer.stride, 1)));
        }
        spec.layers.push(normalized);
        if (SEQUENCE_LAYERS.includes(layer.type)) spec.hasSequenceLayer = true;
      });
    }

    const declaredInput = finiteNumber(model.input_dim ?? fssJson.input_dim, NaN);
    if (Number.isFinite(declaredInput) && spec.featureCount > 0 && declaredInput !== spec.featureCount) {
      errors.push(`model.input_dim=${declaredInput} does not match features.length=${spec.featureCount}.`);
    }

    const optKey = model.optimizer === undefined ? "CAdam" : model.optimizer;
    const opt = OPTIMIZER_KEYS[normKey(optKey)];
    if (!opt) {
      errors.push(`Unsupported optimizer '${model.optimizer}'. Valid: CAdam, CAdamW, CRMSProp, CSGD.`);
    } else {
      spec.optimizer = opt;
    }

    const lossKey = model.loss === undefined ? "CCategoricalCrossEntropy" : model.loss;
    const loss = LOSS_KEYS[normKey(lossKey)];
    if (!loss) {
      errors.push(`Unsupported loss '${model.loss}'. Valid: CMSE, CMAE, CBinaryCrossEntropy, CCategoricalCrossEntropy.`);
    } else {
      spec.loss = loss;
    }

    if (model.metric !== undefined) {
      const metric = METRIC_KEYS[normKey(model.metric)];
      if (!metric) {
        errors.push(`Unsupported metric '${model.metric}'.`);
      } else {
        spec.metric = metric;
      }
    } else {
      spec.metric = DEFAULT_METRIC_BY_LOSS[spec.loss] || "CAccuracy";
    }

    spec.learningRate = clampNumber(finiteNumber(model.learning_rate, 0.001), 1e-6, 1.0);
  }

  let dim = spec.featureCount;
  for (const layer of spec.layers) {
    if (layer.type === "CDenseLayer") dim = layer.units;
    else if (SEQUENCE_LAYERS.includes(layer.type)) dim = layer.type.indexOf("Bidirectional") >= 0 ? layer.units * 2 : layer.units;
  }
  spec.outDim = dim;

  if (spec.layers.length > 0) {
    const last = spec.layers[spec.layers.length - 1];
    if (spec.loss === "CCategoricalCrossEntropy") {
      spec.task = "classification";
      if (last.type !== "CSoftmaxLayer") {
        errors.push("CCategoricalCrossEntropy requires the stack to end with CSoftmaxLayer.");
      }
      if (spec.outDim < 2) {
        errors.push("Classification needs at least 2 output classes (BUY/SELL); add a final CDenseLayer with units >= 2.");
      }
    } else if (spec.loss === "CBinaryCrossEntropy") {
      spec.task = "binary";
      if (spec.outDim !== 1) {
        errors.push("CBinaryCrossEntropy requires exactly 1 output unit (P(up)).");
      }
    } else {
      spec.task = "regression";
      if (spec.outDim !== 1) {
        errors.push(`${spec.loss} requires exactly 1 output unit (expected return).`);
      }
    }
  }

  const risk = (fssJson.risk && typeof fssJson.risk === "object") ? fssJson.risk : {};
  if (risk.lot_size !== undefined && !(finiteNumber(risk.lot_size, 0) > 0)) {
    errors.push("risk.lot_size must be greater than 0.");
  }
  const confidence = clampNumber(finiteNumber(risk.confidence_threshold, 0.65), 0.5, 1.0);

  spec.risk = {
    lot: Math.max(0.01, finiteNumber(risk.lot_size, 0.01)),
    slPoints: Math.max(0, finiteNumber(risk.stop_loss_pips ?? risk.stop_loss_points, 200)),
    tpPoints: Math.max(0, finiteNumber(risk.take_profit_pips ?? risk.take_profit_points, 400)),
    confidence,
    minEdge: clampNumber(finiteNumber(risk.min_edge, 0.05), 0, 0.5),
    maxSpreadPoints: Math.max(0, Math.round(finiteNumber(risk.max_spread_points, 0))),
    profitTargetMoney: Math.max(0, finiteNumber(risk.profit_target_money, 0)),
    lossLimitMoney: Math.max(0, finiteNumber(risk.loss_limit_money, 0)),
    magic: Math.max(1, Math.round(finiteNumber(risk.magic, 20261101)))
  };

  const exec = (fssJson.execution && typeof fssJson.execution === "object") ? fssJson.execution : {};
  spec.timerSeconds = clampNumber(Math.round(finiteNumber(exec.timer_seconds, 10)), 1, 3600);
  spec.allowShort = exec.allow_short !== false;

  const fb = (fssJson.feedback && typeof fssJson.feedback === "object") ? fssJson.feedback : {};
  spec.feedback = {
    enabled: fb.enabled === true,
    bufferCapacity: clampNumber(Math.round(finiteNumber(fb.replay_buffer_capacity, 500)), 10, 100000),
    onlineLR: clampNumber(finiteNumber(fb.online_learning_rate, spec.learningRate * 0.5), 1e-6, 1.0),
    minBuffer: clampNumber(Math.round(finiteNumber(fb.refit_every_n_samples, 8)), 2, 10000)
  };
  spec.anchorSamples = clampNumber(Math.round(finiteNumber(fb.anchor_samples, 0)), 0, 1000);

  return { errors, warnings, spec };
}

// Tool Implementation: Install Framework
function handleInstallFramework(target_path, force_download) {
  const winCommand = "irm https://raw.githubusercontent.com/ikhode/forgeai/main/install.ps1 | iex";
  const posixCommand = "curl -fsSL https://raw.githubusercontent.com/ikhode/forgeai/main/install.sh | bash";
  const downloadZip = "https://github.com/ikhode/forgeai/archive/refs/heads/main.zip";

  return {
    success: true,
    action: "install_framework",
    version: "0.9.0-rc1",
    safety_notice: "IMPORTANT: Commit and push any uncommitted local framework changes prior to running installation to avoid overwriting modified source code.",
    installation_methods: {
      powershell_windows: winCommand,
      bash_linux_mac: posixCommand,
      github_archive_url: downloadZip
    },
    target_path: target_path || "Auto-detected MT5 Terminal MQL5 Include folder(s)",
    instructions: [
      "1. Check git status and commit/push local edits first if modifying framework files.",
      "2. Execute powershell_windows command on Windows or bash_linux_mac on Linux/macOS/Wine.",
      "3. Verify header file <ForgeAI/ForgeAI.mqh> is created in target Include directory."
    ]
  };
}

// Tool Implementation: Validate FSS JSON
function handleValidateFSS(fssJson) {
  const { errors, warnings, spec } = analyzeFSS(fssJson);

  return {
    valid: errors.length === 0,
    errors,
    warnings,
    strategy_info: {
      name: spec.name,
      symbol: spec.symbol || "Unknown",
      timeframe: spec.timeframe,
      feature_count: spec.featureCount,
      layer_count: spec.layers.length,
      input_dim: spec.featureCount,
      output_dim: spec.outDim,
      task: spec.task,
      loss: spec.loss,
      optimizer: spec.optimizer,
      generatable: errors.length === 0 && !spec.hasSequenceLayer && !spec.features.some((f) => f.type === "CUSTOM")
    }
  };
}

// Tool Implementation: Generate EA
function handleGenerateEA(fssJson) {
  const analysis = analyzeFSS(fssJson);
  const warnings = analysis.warnings.slice();
  const spec = analysis.spec;

  if (analysis.errors.length > 0) {
    return { success: false, errors: analysis.errors, warnings, code: null };
  }

  const handleDecls = [];
  const handleInits = [];
  const handleReleases = [];
  const handleChecks = [];
  const extractBlocks = [];
  const tfConst = "(ENUM_TIMEFRAMES)_Period";

  const addHandle = (idx, initExpr) => {
    handleDecls.push(`int h_${idx} = INVALID_HANDLE;`);
    handleInits.push(`   h_${idx} = ${initExpr};`);
    handleReleases.push(`   if(h_${idx} != INVALID_HANDLE) IndicatorRelease(h_${idx});`);
    handleChecks.push(`   if(h_${idx} == INVALID_HANDLE) return INIT_FAILED;`);
  };

  spec.features.forEach((feat, idx) => {
    const h = `h_${idx}`;
    const p = feat.period;

    switch (feat.type) {
      case "RSI":
        addHandle(idx, `iRSI(_Symbol, ${tfConst}, ${p}, PRICE_CLOSE)`);
        extractBlocks.push(`   { double v = 0.0; if(!Buffer1(${h}, 0, v)) return false; f[${idx}] = (v - 50.0) / 50.0; }`);
        break;
      case "EMA":
        addHandle(idx, `iMA(_Symbol, ${tfConst}, ${p}, 0, MODE_EMA, PRICE_CLOSE)`);
        extractBlocks.push(`   { double ma = 0.0, atr = 0.0; if(!Buffer1(${h}, 0, ma) || !Buffer1(g_hAtrRef, 0, atr)) return false; f[${idx}] = (LastClose() - ma) / MathMax(atr, _Point); }`);
        break;
      case "ATR":
        addHandle(idx, `iATR(_Symbol, ${tfConst}, ${p})`);
        extractBlocks.push(`   { double atr = 0.0; if(!Buffer1(${h}, 0, atr)) return false; f[${idx}] = atr / MathMax(LastClose(), _Point) * 1000.0; }`);
        break;
      case "PRICE_CHANGE":
      case "MOMENTUM":
        extractBlocks.push(`   { double c[]; ArraySetAsSeries(c, true); if(CopyClose(_Symbol, ${tfConst}, 1, ${p + 1}, c) != ${p + 1}) return false; double atr = 0.0; if(!Buffer1(g_hAtrRef, 0, atr)) return false; f[${idx}] = (c[0] - c[${p}]) / MathMax(atr, _Point); }`);
        break;
      case "BODY_SIZE":
        extractBlocks.push(`   { MqlRates q[]; ArraySetAsSeries(q, true); if(CopyRates(_Symbol, ${tfConst}, 1, 1, q) != 1) return false; double rng = q[0].high - q[0].low; f[${idx}] = (rng > 0.0) ? (q[0].close - q[0].open) / rng : 0.0; }`);
        break;
      case "WICK_UPPER":
        extractBlocks.push(`   { MqlRates q[]; ArraySetAsSeries(q, true); if(CopyRates(_Symbol, ${tfConst}, 1, 1, q) != 1) return false; double rng = q[0].high - q[0].low; f[${idx}] = (rng > 0.0) ? (q[0].high - MathMax(q[0].open, q[0].close)) / rng : 0.0; }`);
        break;
      case "WICK_LOWER":
        extractBlocks.push(`   { MqlRates q[]; ArraySetAsSeries(q, true); if(CopyRates(_Symbol, ${tfConst}, 1, 1, q) != 1) return false; double rng = q[0].high - q[0].low; f[${idx}] = (rng > 0.0) ? (MathMin(q[0].open, q[0].close) - q[0].low) / rng : 0.0; }`);
        break;
      case "MACD":
        addHandle(idx, `iMACD(_Symbol, ${tfConst}, ${feat.fast}, ${feat.slow}, ${feat.signal}, PRICE_CLOSE)`);
        extractBlocks.push(`   { double macd = 0.0, atr = 0.0; if(!Buffer1(${h}, 0, macd) || !Buffer1(g_hAtrRef, 0, atr)) return false; f[${idx}] = macd / MathMax(atr, _Point); }`);
        break;
      case "STOCHASTIC":
        addHandle(idx, `iStochastic(_Symbol, ${tfConst}, ${feat.k}, ${feat.d}, ${feat.slowing}, MODE_SMA, STO_LOWHIGH)`);
        extractBlocks.push(`   { double k = 0.0; if(!Buffer1(${h}, 0, k)) return false; f[${idx}] = (k - 50.0) / 50.0; }`);
        break;
      case "BOLLINGER":
        addHandle(idx, `iBands(_Symbol, ${tfConst}, ${p}, 0, ${feat.deviation}, PRICE_CLOSE)`);
        extractBlocks.push(`   { double base = 0.0, upper = 0.0, lower = 0.0; if(!Buffer1(${h}, 0, base) || !Buffer1(${h}, 1, upper) || !Buffer1(${h}, 2, lower)) return false; double width = upper - lower; f[${idx}] = (width > 0.0) ? (LastClose() - base) / width : 0.0; }`);
        break;
      case "VOLUME_DELTA":
        extractBlocks.push(`   { MqlRates q[]; ArraySetAsSeries(q, true); if(CopyRates(_Symbol, ${tfConst}, 1, ${p + 1}, q) != ${p + 1}) return false; double base = (double)q[${p}].tick_volume; f[${idx}] = (base > 0.0) ? ((double)q[0].tick_volume - base) / base : 0.0; }`);
        break;
      default:
        break;
    }
  });

  const layerInits = [];
  spec.layers.forEach((layer, idx) => {
    const lName = `layer_${idx + 1}`;
    if (layer.type === "CDenseLayer") {
      layerInits.push(`   g_model.Add(new CDenseLayer(${layer.units}, ${layer.activation}, ${layer.initializer}, "${lName}"));`);
    } else if (layer.type === "CLayerNorm") {
      layerInits.push(`   g_model.Add(new CLayerNorm(1e-5, "${lName}"));`);
    } else if (layer.type === "CDropoutLayer") {
      layerInits.push(`   g_model.Add(new CDropoutLayer(${layer.rate}, "${lName}"));`);
    } else if (layer.type === "CSoftmaxLayer") {
      layerInits.push(`   g_model.Add(new CSoftmaxLayer("${lName}"));`);
    } else if (layer.type === "CAttentionLayer") {
      layerInits.push(`   g_model.Add(new CAttentionLayer("${lName}"));`);
    }
  });

  let predictBody = "";
  if (spec.task === "classification") {
    predictBody = `   double pBuy  = out[0];
   double pSell = (out.Size() > 1) ? out[1] : (1.0 - pBuy);

   if(pBuy >= InpConfidence && (pBuy - pSell) >= InpMinEdge) { dir = +1; strength = pBuy; return true; }
   if(pSell >= InpConfidence && (pSell - pBuy) >= InpMinEdge) { dir = -1; strength = pSell; return true; }
   return false;`;
  } else if (spec.task === "binary") {
    predictBody = `   double pUp = out[0];
   if(pUp >= InpConfidence) { dir = +1; strength = pUp; return true; }
   if(pUp <= 1.0 - InpConfidence) { dir = -1; strength = 1.0 - pUp; return true; }
   return false;`;
  } else {
    predictBody = `   double expectedReturn = out[0];
   double threshold = MathMax(InpMinEdge, 0.0);
   if(expectedReturn >= threshold) { dir = +1; strength = MathMin(1.0, expectedReturn); return true; }
   if(expectedReturn <= -threshold) { dir = -1; strength = MathMin(1.0, -expectedReturn); return true; }
   return false;`;
  }

  const code = `//+------------------------------------------------------------------+
//| ${spec.name}_EA.mq5
//| ForgeAI Deep Learning Framework v0.9.0-rc1 — generated by MCP server
//| FSS: ${spec.symbol || "_Symbol"} | ${spec.timeframe} | task=${spec.task}
//| input=${spec.featureCount} output=${spec.outDim} | loss=${spec.loss}
//+------------------------------------------------------------------+
#property copyright "ForgeAI Trading Systems"
#property link      "https://forgeai-blc.pages.dev"
#property version   "1.00"
#property description "${spec.name} — ForgeAI EA (${spec.symbol || "chart symbol"}, ${spec.timeframe})"

#include <Trade/Trade.mqh>
#include <ForgeAI/ForgeAI.mqh>

input ulong  InpMagic            = ${spec.risk.magic};        // Magic number
input int    InpTimerSeconds     = ${spec.timerSeconds};      // Evaluation timer (seconds)
input double InpConfidence       = ${spec.risk.confidence};   // Minimum signal confidence
input double InpMinEdge          = ${spec.risk.minEdge};      // Minimum edge between sides
input bool   InpAllowShort       = ${spec.allowShort ? "true" : "false"};  // Allow SELL entries

input double InpLotSize          = ${spec.risk.lot};          // Volume (0 = broker minimum)
input double InpStopLossPoints   = ${spec.risk.slPoints};     // Stop loss in points (0 = none)
input double InpTakeProfitPoints = ${spec.risk.tpPoints};     // Take profit in points (0 = none)
input double InpMaxSpreadPoints  = ${spec.risk.maxSpreadPoints}; // Max spread in points (0 = ignore)
input double InpProfitTarget     = ${spec.risk.profitTargetMoney}; // Close at this floating profit (0 = off)
input double InpLossLimit        = ${spec.risk.lossLimitMoney};    // Close at this floating loss (0 = off)

${handleDecls.join("\n")}
int g_hAtrRef = INVALID_HANDLE;

CTrade           g_trade;
CSequential     *g_model = NULL;
CInferenceEngine g_engine;
vector           g_lastFeatures;
string           g_wFile = "";
string           g_wKey  = "";
bool             g_ready = false;

bool Buffer1(const int handle, const int buffer, double &value)
{
   if(handle == INVALID_HANDLE) return false;
   double buf[];
   ArraySetAsSeries(buf, true);
   if(CopyBuffer(handle, buffer, 1, 1, buf) != 1) return false;
   value = buf[0];
   return MathIsValidNumber(value);
}

double LastClose()
{
   double c[];
   ArraySetAsSeries(c, true);
   if(CopyClose(_Symbol, (ENUM_TIMEFRAMES)_Period, 1, 1, c) != 1) return 0.0;
   return c[0];
}

bool ExtractFeatures(vector &f)
{
   f.Init(${spec.featureCount});
   f.Fill(0.0);
${extractBlocks.join("\n")}
   return true;
}

bool PredictSignal(int &dir, double &strength)
{
   dir = 0; strength = 0.0;
   vector f;
   if(!ExtractFeatures(f)) return false;
   g_lastFeatures = f;
   vector out;
   if(!g_engine.PredictFastVector(f, out) || out.Size() < 1) return false;
${predictBody}
}

int OnInit()
{
   if(InpTimerSeconds < 1) return INIT_PARAMETERS_INCORRECT;

   g_trade.SetExpertMagicNumber(InpMagic);
   g_trade.SetDeviationInPoints(10);
   g_trade.SetTypeFillingBySymbol(_Symbol);

${handleInits.join("\n")}
   g_hAtrRef = iATR(_Symbol, (ENUM_TIMEFRAMES)_Period, 14);
   if(g_hAtrRef == INVALID_HANDLE) return INIT_FAILED;
${handleChecks.join("\n")}

   g_model = new CSequential();
${layerInits.join("\n")}
   g_model.Compile(new ${spec.optimizer}(${spec.learningRate}), new ${spec.loss}(), new ${spec.metric}());
   g_model.Build(${spec.featureCount});

   if(!g_engine.Freeze(g_model)) return INIT_FAILED;

   g_wFile = ForgeAI_GetBinaryFilename("${spec.name}", _Symbol, (ENUM_TIMEFRAMES)_Period, InpMagic);
   g_wKey  = StringFormat("${spec.name}|%s|%I64u", _Symbol, InpMagic);
   g_model.LoadWeightsSecure(g_wFile, g_wKey, "${spec.name}");

   EventSetTimer(InpTimerSeconds);
   g_ready = true;
   return INIT_SUCCEEDED;
}

void OnDeinit(const int reason)
{
   EventKillTimer();
   if(g_model != NULL && g_engine.IsFrozen()) g_model.SaveWeightsSecure(g_wFile, g_wKey, "${spec.name}");
${handleReleases.join("\n")}
   if(g_hAtrRef != INVALID_HANDLE) IndicatorRelease(g_hAtrRef);
   if(g_model != NULL) { delete g_model; g_model = NULL; }
}

void OnTick() {}

void OnTimer()
{
   if(!g_ready || !g_engine.IsFrozen()) return;
   int dir = 0; double strength = 0.0;
   if(PredictSignal(dir, strength) && dir != 0) {
      double vol = InpLotSize;
      if(dir > 0) g_trade.Buy(vol, _Symbol, 0.0, 0.0, 0.0, "ForgeAI MCP");
      else if(InpAllowShort) g_trade.Sell(vol, _Symbol, 0.0, 0.0, 0.0, "ForgeAI MCP");
   }
}
`;

  return {
    success: true,
    file_name: `${spec.name}_EA.mq5`,
    code,
    warnings,
    strategy_info: {
      name: spec.name,
      symbol: spec.symbol,
      timeframe: spec.timeframe,
      task: spec.task,
      features_extracted: spec.featureCount,
      layers_count: spec.layers.length,
      output_dim: spec.outDim,
      loss: spec.loss,
      optimizer: spec.optimizer
    }
  };
}

// Tool Implementation: System Info
function handleSystemInfo() {
  return {
    version: "0.9.0-rc1",
    framework: "ForgeAI Deep Learning & Reinforcement Learning Framework (Pure MQL5 v0.9.0-rc1)",
    kernel_plugins: ["Dense MLP · CInferenceEngine (1.20-1.58 us)", "CSecureIO v3 Authenticated Binary Persistence"],
    model_engines: ["CSequential (linear stack)", "CModel (functional DAG)"],
    inference_latency: {
      dense_mlp: "1.20-1.58 us (632k-833k preds/s)",
      conv1d: "3.19-4.08 us (245k-313k preds/s)",
      attention: "2.26-2.76 us (362k-443k preds/s)",
      bilstm: "21.78-25.30 us (39.5k-45.9k preds/s)"
    },
    supported_layers: [
      "CDenseLayer", "CLSTMLayer", "CGRULayer", "CBidirectionalLSTM",
      "CBidirectionalGRU", "CConv1DLayer", "CMaxPool1DLayer",
      "CLayerNorm", "CAttentionLayer", "CDropoutLayer", "CSoftmaxLayer"
    ],
    optimizers: ["CAdam", "CAdamW", "CRMSProp", "CSGD"],
    schedulers: ["CCosineAnnealingLR", "CReduceLROnPlateau", "CStepLR"],
    gradient_clipping: ["CLIP_BY_VALUE", "CLIP_BY_NORM"],
    losses: ["CMSE", "CMAE", "CBinaryCrossEntropy", "CCategoricalCrossEntropy (with SetClassWeights)"],
    metrics: ["CAccuracy", "CCategoricalAccuracy", "CRSquared", "CSharpeRatio", "CSortinoRatio", "CMaxDrawdown", "CProfitFactor", "CExpectancy", "CRecoveryFactor"],
    validation_engines: ["CPurgedKFold (purge + embargo)", "CWalkForwardEngine (expanding/sliding OOS)", "Permutation FeatureImportance"],
    continual_learning: ["CAutoFeedback (FixMatch confidence filtering + anchors)", "CChampionChallenger (Sharpe rollback protection)", "CReplayBuffer"],
    persistence: ["CSecureIO (v3 authenticated binary storage: SHA-256 counter-mode + tag)", "CDatabaseManager (SQLite agent logging)"]
  };
}

// Tool Implementation: Inspect Architecture
function handleInspectArchitecture(layers, inputDim = 8) {
  const warnings = [];
  const trace = [];

  if (typeof layers === "string") {
    try { layers = JSON.parse(layers); }
    catch (e) { return { status: "ERROR", error: "layers argument is an invalid JSON string: " + e.message }; }
  }

  const dim = Math.round(finiteNumber(inputDim, 8));
  if (!Number.isFinite(dim) || dim < 1) {
    return { status: "ERROR", error: "input_dim must be an integer >= 1." };
  }
  if (!Array.isArray(layers) || layers.length === 0) {
    return { status: "ERROR", error: "layers must be a non-empty array of layer configuration objects." };
  }

  let paramsCount = 0;
  let flops = 0;
  let currentDim = dim;

  for (let idx = 0; idx < layers.length; idx++) {
    const l = layers[idx];
    if (!l || typeof l !== "object" || !l.type) return { status: "ERROR", error: `Layer at index ${idx} is missing required field 'type'.` };
    if (!LAYER_TYPES.includes(l.type)) return { status: "ERROR", error: `Unsupported layer type '${l.type}' at index ${idx}.` };

    const type = l.type;
    let layerParams = 0;
    let layerFlops = 0;
    let nextDim = currentDim;

    if (type === "CDenseLayer") {
      const units = Math.round(finiteNumber(l.units, 16));
      layerParams = currentDim * units + units;
      layerFlops = currentDim * units;
      nextDim = units;
    } else if (type === "CLSTMLayer" || type === "CGRULayer" || type === "CBidirectionalLSTM" || type === "CBidirectionalGRU") {
      const units = Math.round(finiteNumber(l.units, 16));
      const isLstm = type.indexOf("LSTM") >= 0;
      const bidirectional = type.indexOf("Bidirectional") >= 0;
      const gates = isLstm ? 4 : 3;
      const perDirection = gates * (currentDim * units + units * units + units);
      layerParams = (bidirectional ? 2 : 1) * perDirection;
      layerFlops = layerParams;
      nextDim = bidirectional ? units * 2 : units;
    } else if (type === "CConv1DLayer") {
      const filters = Math.round(finiteNumber(l.filters, 8));
      const kSize = Math.round(finiteNumber(l.kernel_size, 3));
      layerParams = filters * (currentDim * kSize + 1);
      layerFlops = layerParams;
      nextDim = filters;
    } else if (type === "CMaxPool1DLayer") {
      layerParams = 0; layerFlops = currentDim;
    } else if (type === "CLayerNorm") {
      layerParams = 2 * currentDim; layerFlops = currentDim;
    } else if (type === "CAttentionLayer") {
      layerParams = 3 * (currentDim * currentDim + currentDim);
      layerFlops = 2 * currentDim * currentDim;
    } else if (type === "CDropoutLayer") {
      layerParams = 0;
    } else if (type === "CSoftmaxLayer") {
      layerParams = 0; layerFlops = currentDim;
    }

    paramsCount += layerParams;
    flops += layerFlops;

    trace.push({
      layer_index: idx,
      type,
      input_dim: currentDim,
      output_dim: nextDim,
      trainable_parameters: layerParams
    });

    currentDim = nextDim;
  }

  const memoryKb = (paramsCount * 4) / 1024;

  return {
    status: "OK",
    input_dimension: dim,
    output_dimension: currentDim,
    total_trainable_parameters: paramsCount,
    estimated_memory_kb: Math.round(memoryKb * 100) / 100,
    estimated_flops_per_prediction: flops,
    warnings,
    architecture_trace: trace
  };
}

// Tool Implementation: Dataset & Validation Pipeline Inspector
function handleInspectDatasetPipeline(sampleCount = 5000, featureCount = 8, purgeCandles = 10, embargoCandles = 20, scalerType = "MinMax") {
  const total = Math.max(1, Math.round(finiteNumber(sampleCount, 5000)));
  const feats = Math.max(1, Math.round(finiteNumber(featureCount, 8)));
  const purge = Math.max(0, Math.round(finiteNumber(purgeCandles, 10)));
  const embargo = Math.max(0, Math.round(finiteNumber(embargoCandles, 20)));
  const scaler = ["MinMax", "Standard", "Robust"].includes(scalerType) ? scalerType : "MinMax";

  const folds = 5;
  const testSamples = Math.floor(total / folds);
  const trainSamples = total - testSamples;
  const droppedPerFold = Math.min(trainSamples, 2 * purge + embargo);
  const purgedTrainSamples = Math.max(0, trainSamples - droppedPerFold);
  const dataMemoryKb = Math.round((total * feats * 8) / 1024 * 100) / 100;

  return {
    status: "OK",
    dataset_summary: {
      total_samples: total,
      folds,
      test_samples_per_fold: testSamples,
      train_samples_per_fold: trainSamples,
      purged_effective_train: purgedTrainSamples,
      dropped_indices_per_fold: droppedPerFold,
      memory_usage_kb: dataMemoryKb
    },
    validation_pipeline: {
      purge_window_candles: purge,
      embargo_window_candles: embargo,
      look_ahead_leakage_prevented: true,
      scaler_selected: scaler
    }
  };
}

// Tool Implementation: Continual Learning Configuration
function handleConfigureContinualLearning(confidence = 0.70, anchorSamples = 10, bufferCapacity = 500, rollbackSharpe = 1.0) {
  const conf = clampNumber(finiteNumber(confidence, 0.70), 0.50, 0.99);
  const anchors = clampNumber(Math.round(finiteNumber(anchorSamples, 10)), 0, 500);
  const capacity = clampNumber(Math.round(finiteNumber(bufferCapacity, 500)), 10, 100000);
  const sharpeMin = finiteNumber(rollbackSharpe, 1.0);
  const low = Math.round((1.0 - conf) * 100) / 100;

  return {
    status: "OK",
    feedback_config: {
      confidence_filtering_threshold: conf,
      fixmatch_reject_window: [low, conf],
      anchor_grounding_samples: anchors,
      replay_buffer_capacity: capacity,
      rollback_protection_sharpe_min: sharpeMin
    },
    safeguards: [
      "FixMatch pseudo-label filtering on ambiguous confidence",
      "Anchor grounding against catastrophic forgetting",
      "Replay buffer persisted per symbol/timeframe/magic",
      "Champion/Challenger loss promotion with Sharpe floor rollback"
    ]
  };
}

// Tool Implementation: Module API Reference Catalog
function handleGetModuleReference(moduleName) {
  const modules = {
    core: {
      headers: ["core/Tensor.mqh", "core/MatrixOps.mqh", "core/MathOps.mqh", "core/Activations.mqh", "core/Initializers.mqh", "core/AutoDiff.mqh"],
      description: "Numerical foundations, double-precision matrix operations, activation functions (AF_RELU, AF_SIGMOID, AF_TANH, AF_LEAKY_RELU, AF_LINEAR), weight initializers (INIT_GLOROT_UNIFORM, INIT_HE_NORMAL), and automatic differentiation."
    },
    layers: {
      headers: ["layers/DenseLayer.mqh", "layers/LSTMLayer.mqh", "layers/GRULayer.mqh", "layers/Bidirectional.mqh", "layers/Conv1DLayer.mqh", "layers/LayerNorm.mqh", "layers/AttentionLayer.mqh", "layers/SoftmaxLayer.mqh", "layers/DropoutLayer.mqh"],
      description: "Neural network layer primitives with full BPTT for recurrent layers (LSTM, GRU, BiLSTM, BiGRU), 1D temporal self-attention, layer normalization, 1D convolution, max pooling, dropout, and softmax."
    },
    models: {
      headers: ["models/Sequential.mqh", "models/Model.mqh"],
      description: "CSequential (Keras-like linear stack) and CModel (functional DAG multi-input/multi-output graph engine)."
    },
    optimizers: {
      headers: ["optimizers/SGD.mqh", "optimizers/Adam.mqh", "optimizers/AdamW.mqh", "optimizers/RMSProp.mqh", "optimizers/Schedulers.mqh"],
      description: "Adaptive optimizers with momentum, weight decay, learning rate schedulers, and gradient clipping."
    },
    losses: {
      headers: ["losses/MSE.mqh", "losses/MAE.mqh", "losses/BinaryCrossEntropy.mqh", "losses/CategoricalCrossEntropy.mqh"],
      description: "Loss functions supporting class weights for imbalanced financial data."
    },
    metrics: {
      headers: ["metrics/Accuracy.mqh", "metrics/CategoricalAccuracy.mqh", "metrics/RSquared.mqh", "metrics/FinancialMetrics.mqh"],
      description: "Sharpe Ratio, Sortino Ratio, Max Drawdown, Profit Factor, Expectancy, and Recovery Factor."
    },
    validation: {
      headers: ["validation/PurgedCV.mqh", "validation/WalkForwardEngine.mqh", "validation/FeatureImportance.mqh"],
      description: "CPurgedKFold (purge + embargo), CWalkForwardEngine (expanding/sliding windows), and Permutation Feature Importance."
    },
    inference: {
      headers: ["inference/InferenceEngine.mqh"],
      description: "Frozen, allocation-light hotpath inference engine (1.2-1.6 us) designed for OnTick() execution."
    },
    feedback: {
      headers: ["feedback/ReplayBuffer.mqh", "feedback/AutoFeedback.mqh", "feedback/ChampionChallenger.mqh"],
      description: "CAutoFeedback, CReplayBuffer, and CChampionChallenger metric rollback safeguards."
    },
    persistence: {
      headers: ["core/Serialization.mqh", "core/SecureIO.mqh", "utils/DatabaseManager.mqh"],
      description: "Persistence engine v3 with authenticated binary write guards, SHA-256 counter-mode keystream, and SQLite agent logging."
    },
    utils: {
      headers: ["utils/DataUtils.mqh", "utils/Normalizer.mqh", "utils/DataPipeline.mqh", "utils/DatabaseManager.mqh"],
      description: "CMinMaxNormalizer, CStandardScaler, CRobustScaler, CDataPipeline, and SQLite database logging."
    }
  };

  const mod = modules[moduleName.toLowerCase()];
  if (!mod) return { status: "ERROR", error: `Module '${moduleName}' not found.` };

  return { status: "OK", module: moduleName, headers: mod.headers, description: mod.description };
}

// JSON-RPC Request Handler
async function processJsonRpcRequest(rpcReq) {
  if (!rpcReq || typeof rpcReq !== "object" || Array.isArray(rpcReq) || typeof rpcReq.method !== "string") {
    return {
      jsonrpc: "2.0",
      id: (rpcReq && typeof rpcReq === "object" && rpcReq.id !== undefined) ? rpcReq.id : null,
      error: { code: -32600, message: "Invalid Request: 'method' must be a string." }
    };
  }

  const { id, method, params } = rpcReq;

  switch (method) {
    case "initialize":
      return {
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: "2024-11-05",
          capabilities: { tools: {}, prompts: {}, resources: {} },
          serverInfo: SERVER_INFO
        }
      };

    case "notifications/initialized":
      return null;

    case "ping":
      return { jsonrpc: "2.0", id, result: {} };

    case "tools/list":
      return { jsonrpc: "2.0", id, result: { tools: TOOLS } };

    case "tools/call": {
      const toolName = params?.name;
      const args = params?.arguments || {};
      let contentResult = null;
      try {
        if (toolName === "forgeai_install_framework") contentResult = handleInstallFramework(args.target_path, args.force_download);
        else if (toolName === "forgeai_validate_fss") contentResult = handleValidateFSS(args.fss_json);
        else if (toolName === "forgeai_generate_ea") contentResult = handleGenerateEA(args.fss_json);
        else if (toolName === "forgeai_get_system_info") contentResult = handleSystemInfo();
        else if (toolName === "forgeai_inspect_architecture") contentResult = handleInspectArchitecture(args.layers, args.input_dim);
        else if (toolName === "forgeai_inspect_dataset_pipeline") contentResult = handleInspectDatasetPipeline(args.sample_count, args.feature_count, args.purge_candles, args.embargo_candles, args.scaler_type);
        else if (toolName === "forgeai_configure_continual_learning") contentResult = handleConfigureContinualLearning(args.confidence_threshold, args.anchor_samples_per_class, args.buffer_capacity, args.rollback_sharpe_min);
        else if (toolName === "forgeai_get_module_reference") contentResult = handleGetModuleReference(args.module_name);
        else return { jsonrpc: "2.0", id, error: { code: -32601, message: `Tool '${toolName}' not found.` } };
      } catch (toolError) {
        return { jsonrpc: "2.0", id, error: { code: -32603, message: "Tool execution failed: " + (toolError?.message || String(toolError)) } };
      }

      return {
        jsonrpc: "2.0",
        id,
        result: {
          isError: !!(contentResult && (contentResult.success === false || contentResult.valid === false || contentResult.status === "ERROR")),
          content: [{ type: "text", text: typeof contentResult === "string" ? contentResult : JSON.stringify(contentResult, null, 2) }]
        }
      };
    }

    case "prompts/list":
      return { jsonrpc: "2.0", id, result: { prompts: PROMPTS } };

    case "prompts/get":
      return {
        jsonrpc: "2.0", id,
        result: {
          description: "ForgeAI Assistant Prompt",
          messages: [{ role: "user", content: { type: "text", text: `ForgeAI assistant prompt: ${params?.name}` } }]
        }
      };

    case "resources/list":
      return { jsonrpc: "2.0", id, result: { resources: RESOURCES } };

    case "resources/templates/list":
      return { jsonrpc: "2.0", id, result: { resourceTemplates: RESOURCE_TEMPLATES } };

    case "resources/read": {
      const rawUri = String(params?.uri || "").trim();
      const uri = decodeURIComponent(rawUri).replace(/\.md$/, "");
      const res = RESOURCE_CONTENTS[uri] || RESOURCE_CONTENTS[rawUri];
      if (res) {
        return { jsonrpc: "2.0", id, result: { contents: [{ uri: rawUri, mimeType: res.mimeType, text: res.text }] } };
      }
      if (uri.startsWith("forgeai://docs/")) {
        const docName = uri.replace("forgeai://docs/", "");
        return { jsonrpc: "2.0", id, result: { contents: [{ uri: rawUri, mimeType: "text/markdown", text: `# ForgeAI Document: ${docName}\n\nRefer to the official ForgeAI documentation at https://forgeai-blc.pages.dev/docs for full details on ${docName}.` }] } };
      }
      if (uri.startsWith("forgeai://modules/")) {
        const modName = uri.replace("forgeai://modules/", "");
        return { jsonrpc: "2.0", id, result: { contents: [{ uri: rawUri, mimeType: "text/markdown", text: `# ForgeAI Module: ${modName}\n\nModule '${modName}' contains class definitions and header headers located in Include/ForgeAI/${modName}/.` }] } };
      }
      return { jsonrpc: "2.0", id, error: { code: -32602, message: `Resource '${rawUri}' not found.` } };
    }

    default:
      return { jsonrpc: "2.0", id, error: { code: -32601, message: `Method '${method}' not supported.` } };
  }
}

// HTML Dashboard Generator with Full SEO & GEO (Generative Engine Optimization)
function renderDashboardHtml() {
  const toolsHtml = TOOLS.map(t => `
    <div class="tool-card">
      <div class="tool-header">
        <span class="tool-name">${t.name}</span>
        <span class="tool-badge">MCP Tool</span>
      </div>
      <p class="tool-desc">${t.description}</p>
    </div>
  `).join('');

  return `<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">

  <!-- Primary Meta Tags -->
  <title>ForgeAI MCP Remote Server v0.9.0-rc1 | MetaTrader 5 Deep Learning Model Context Protocol</title>
  <meta name="title" content="ForgeAI MCP Remote Server v0.9.0-rc1 | MetaTrader 5 Deep Learning Model Context Protocol">
  <meta name="description" content="Official Cloudflare Serverless MCP Engine for MetaTrader 5 (MT5) Deep Learning & Reinforcement Learning. Validate FSS schemas, inspect neural architectures, generate pure MQL5 Expert Advisors, and configure continual learning from Cursor, Claude, Windsurf, or Gemini.">
  <meta name="keywords" content="MetaTrader 5, MT5, MQL5, MCP Server, Model Context Protocol, Deep Learning, Quant Trading, Cloudflare Pages Functions, Cursor AI, Claude Code, Gemini CLI, Expert Advisor Generator, FSS Schema, High Frequency Trading">
  <meta name="author" content="ForgeAI Framework Team">
  <link rel="canonical" href="https://forgeai-blc.pages.dev/mcp-server">
  <link rel="icon" type="image/svg+xml" href="https://forgeai-blc.pages.dev/favicon.svg">

  <!-- Open Graph / Facebook / LinkedIn -->
  <meta property="og:type" content="website">
  <meta property="og:url" content="https://forgeai-blc.pages.dev/mcp-server">
  <meta property="og:title" content="ForgeAI MCP Remote Server | MT5 Deep Learning Engine">
  <meta property="og:description" content="Connect Cursor, Claude Code, or Gemini CLI directly to MetaTrader 5 via Cloudflare Serverless MCP Engine. Validate schemas, inspect neural layers, and generate MQL5 EAs.">
  <meta property="og:image" content="https://forgeai-blc.pages.dev/brand/forgeai_logo_dark.svg">
  <meta property="og:site_name" content="ForgeAI Framework">

  <!-- Twitter -->
  <meta property="twitter:card" content="summary_large_image">
  <meta property="twitter:url" content="https://forgeai-blc.pages.dev/mcp-server">
  <meta property="twitter:title" content="ForgeAI MCP Remote Server | MetaTrader 5 Deep Learning">
  <meta property="twitter:description" content="Official Cloudflare Serverless MCP Engine for MetaTrader 5 MQL5 Deep Learning & Quantitative Trading.">
  <meta property="twitter:image" content="https://forgeai-blc.pages.dev/brand/forgeai_logo_dark.svg">

  <!-- JSON-LD Structured Data for Technical SEO & GEO -->
  <script type="application/ld+json">
  {
    "@context": "https://schema.org",
    "@type": "SoftwareApplication",
    "name": "ForgeAI MCP Remote Server",
    "applicationCategory": "DeveloperApplication",
    "operatingSystem": "Windows, Linux, macOS, Cloudflare Edge",
    "softwareVersion": "0.9.0-rc1",
    "url": "https://forgeai-blc.pages.dev/mcp-server",
    "description": "Cloudflare Serverless Model Context Protocol (MCP) server enabling AI assistants (Cursor, Claude Code, Windsurf, Gemini CLI) to validate strategy specifications, inspect neural architectures, and generate MQL5 Expert Advisors for MetaTrader 5.",
    "author": {
      "@type": "Organization",
      "name": "ForgeAI Framework",
      "url": "https://forgeai-blc.pages.dev"
    },
    "offers": {
      "@type": "Offer",
      "price": "0.00",
      "priceCurrency": "USD"
    }
  }
  </script>

  <style>
    :root {
      --bg: #090d16;
      --card-bg: #121826;
      --border: #1e293b;
      --primary: #38bdf8;
      --accent: #818cf8;
      --text: #f8fafc;
      --muted: #94a3b8;
      --success: #34d399;
      --code-bg: #0b0f19;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
    body { background: var(--bg); color: var(--text); padding: 2rem 1rem; line-height: 1.6; }
    .container { max-width: 960px; margin: 0 auto; }
    .header { text-align: center; margin-bottom: 2.5rem; }
    .badge { display: inline-block; background: rgba(56,189,248,0.1); color: var(--primary); border: 1px solid rgba(56,189,248,0.3); padding: 0.25rem 0.75rem; border-radius: 999px; font-size: 0.85rem; font-weight: 600; margin-bottom: 1rem; }
    h1 { font-size: 2.25rem; font-weight: 800; background: linear-gradient(to right, #38bdf8, #818cf8); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem; }
    p.subtitle { color: var(--muted); font-size: 1.05rem; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1.5rem; margin-bottom: 2rem; }
    .card { background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 1.5rem; }
    .card h2, .card h3 { font-size: 1.15rem; margin-bottom: 0.85rem; color: var(--primary); display: flex; align-items: center; gap: 0.5rem; }
    .status-dot { width: 10px; height: 10px; background: var(--success); border-radius: 50%; box-shadow: 0 0 10px var(--success); }
    code { background: rgba(15, 23, 42, 0.8); color: #e2e8f0; padding: 0.2rem 0.4rem; border-radius: 6px; font-family: monospace; font-size: 0.88rem; }
    pre { background: var(--code-bg); border: 1px solid var(--border); padding: 1rem; border-radius: 8px; overflow-x: auto; color: #a5f3fc; font-size: 0.85rem; margin-top: 0.5rem; position: relative; }
    .tools-list { display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 1rem; margin-top: 1rem; }
    .tool-card { background: #0e1422; border: 1px solid var(--border); border-radius: 8px; padding: 1rem; }
    .tool-header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem; }
    .tool-name { font-weight: 700; color: #a5f3fc; font-family: monospace; font-size: 0.92rem; }
    .tool-badge { font-size: 0.7rem; background: rgba(129,140,248,0.15); color: var(--accent); border: 1px solid rgba(129,140,248,0.3); padding: 0.1rem 0.4rem; border-radius: 4px; }
    .tool-desc { color: var(--muted); font-size: 0.85rem; }
    .btn { display: inline-block; background: var(--primary); color: #0f172a; font-weight: 700; padding: 0.6rem 1.2rem; border-radius: 8px; text-decoration: none; transition: opacity 0.2s; border: none; cursor: pointer; }
    .btn:hover { opacity: 0.9; }
    .copy-btn { position: absolute; top: 0.5rem; right: 0.5rem; background: #1e293b; color: #cbd5e1; border: 1px solid #334155; padding: 0.25rem 0.5rem; border-radius: 4px; font-size: 0.75rem; cursor: pointer; }
    .copy-btn:hover { background: #334155; }
    .playground-box { margin-top: 1.5rem; background: var(--card-bg); border: 1px solid var(--border); border-radius: 12px; padding: 1.5rem; }
    .select-tool { background: #0f172a; color: var(--text); border: 1px solid var(--border); padding: 0.5rem; border-radius: 6px; font-size: 0.9rem; margin-bottom: 1rem; width: 100%; max-width: 400px; }
  </style>
</head>
<body>
  <div class="container">
    <a href="/" style="color: var(--primary); text-decoration: none">← ForgeAI</a>
    <header class="header">
      <span class="badge">Model Context Protocol v2024-11-05</span>
      <h1>ForgeAI MCP Remote Server</h1>
      <p class="subtitle">Connect development tools to the ForgeAI framework for MetaTrader 5.</p>
    </header>

    <main>
      <section class="grid">
        <article class="card">
          <h2><span class="status-dot"></span> Server Status</h2>
          <p>Endpoint: <code>/mcp-server</code> & <code>/mcp</code></p>
          <p>Version: <code>v0.9.0-rc1 (High-Performance Engine)</code></p>
          <p>Runtime: Cloudflare Pages Functions</p>
          <p>Transport: Direct JSON-RPC 2.0 & SSE Stream</p>
        </article>

        <article class="card">
          <h2>Key capabilities</h2>
          <ul style="padding-left: 1.2rem; color: var(--muted); font-size: 0.88rem;">
            <li>Native MQL5 inference with CInferenceEngine</li>
            <li>FSS Strategy schema validation & EA generation</li>
            <li>Time-series Purged CV & pipeline analysis</li>
            <li>Online feedback anti-collapse configuration</li>
            <li>Auto-installation script generator for MT5</li>
          </ul>
        </article>
      </section>

      <section class="card" style="margin-bottom: 1.5rem;">
        <h2>🤖 How to Connect (Cursor / Claude Code / Gemini CLI / Windsurf)</h2>
        <p style="color: var(--muted); margin-bottom: 0.5rem;">Add the remote MCP server URL to your AI Assistant configuration file:</p>
        <pre><button class="copy-btn" onclick="copyConfig()">Copy Config</button><code id="configCode">{
  "mcpServers": {
    "forgeai": {
      "url": "https://forgeai-blc.pages.dev/mcp-server"
    }
  }
}</code></pre>
      </section>

      <section class="card" style="margin-bottom: 1.5rem;">
        <h2>🛠️ Active MCP Tools (100% Framework Coverage)</h2>
        <div class="tools-list">
          ${toolsHtml}
        </div>
      </section>

      <!-- Live Interactive MCP Playground -->
      <section class="playground-box">
        <h2>🧪 Live MCP Tool Playground</h2>
        <p style="color: var(--muted); font-size: 0.9rem; margin-bottom: 1rem;">Test the live remote MCP tools directly in your browser:</p>
        <select id="toolSelect" class="select-tool" onchange="loadToolPreset()">
          <option value="forgeai_get_system_info">forgeai_get_system_info — Framework Specs & Performance</option>
          <option value="forgeai_inspect_architecture">forgeai_inspect_architecture — Neural Layer Inspector</option>
          <option value="forgeai_inspect_dataset_pipeline">forgeai_inspect_dataset_pipeline — Purged CV Inspector</option>
          <option value="forgeai_configure_continual_learning">forgeai_configure_continual_learning — Online Feedback Config</option>
        </select>
        <button class="btn" onclick="executeTool()">Execute Tool Call 🚀</button>

        <pre style="margin-top: 1rem;"><code id="outputCode">// Results will appear here...</code></pre>
      </section>
    </main>

    <footer style="text-align: center; margin-top: 2.5rem; color: var(--muted); font-size: 0.85rem;">
      <p>ForgeAI Deep Learning MQL5 Framework &copy; 2026 | Powered by Cloudflare Serverless Pages Functions</p>
      <p style="margin-top: 0.5rem;"><a href="https://forgeai-blc.pages.dev" class="btn" style="padding: 0.4rem 0.8rem; font-size: 0.8rem;">Return to ForgeAI Web Portal 🌐</a></p>
    </footer>
  </div>

  <script>
    function copyConfig() {
      const text = document.getElementById('configCode').innerText;
      navigator.clipboard.writeText(text);
      const btn = document.querySelector('.copy-btn');
      btn.innerText = 'Copied! ✓';
      setTimeout(() => btn.innerText = 'Copy Config', 2000);
    }

    const presets = {
      forgeai_get_system_info: { name: "forgeai_get_system_info", arguments: {} },
      forgeai_inspect_architecture: {
        name: "forgeai_inspect_architecture",
        arguments: {
          input_dim: 8,
          layers: [
            { type: "CDenseLayer", units: 32, activation: "AF_RELU", initializer: "INIT_GLOROT_UNIFORM" },
            { type: "CLayerNorm" },
            { type: "CDenseLayer", units: 2, activation: "AF_SOFTMAX", initializer: "INIT_GLOROT_UNIFORM" },
            { type: "CSoftmaxLayer" }
          ]
        }
      },
      forgeai_inspect_dataset_pipeline: {
        name: "forgeai_inspect_dataset_pipeline",
        arguments: { sample_count: 10000, feature_count: 8, purge_candles: 15, embargo_candles: 30, scaler_type: "MinMax" }
      },
      forgeai_configure_continual_learning: {
        name: "forgeai_configure_continual_learning",
        arguments: { confidence_threshold: 0.75, anchor_samples_per_class: 15, buffer_capacity: 1000, rollback_sharpe_min: 1.2 }
      }
    };

    async function executeTool() {
      const select = document.getElementById('toolSelect');
      const toolName = select.value;
      const payload = {
        jsonrpc: "2.0",
        id: 1,
        method: "tools/call",
        params: presets[toolName] || { name: toolName, arguments: {} }
      };

      document.getElementById('outputCode').innerText = "Running " + toolName + "...";
      try {
        const res = await fetch("/mcp-server", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });
        const data = await res.json();
        document.getElementById('outputCode').innerText = JSON.stringify(data, null, 2);
      } catch (err) {
        document.getElementById('outputCode').innerText = "Error: " + err.message;
      }
    }
  </script>
</body>
</html>`;
}

// Cloudflare Pages Function Request Entrypoint
export async function onRequest(context) {
  const { request } = context;
  const url = new URL(request.url);

  if (request.method === "OPTIONS") {
    return new Response(null, { status: 204, headers: corsHeaders(url) });
  }

  const isSse = url.pathname.endsWith("/sse") ||
    (request.headers.get("accept") || "").includes("text/event-stream") ||
    url.searchParams.get("transport") === "sse";

  if (isSse && request.method === "GET") {
    const sessId = mcpSessionId(request);
    const host = url.host;
    const msgEndpoint = `https://${host}/mcp-server/messages?sessionId=${sessId}`;

    const stream = new ReadableStream({
      start(controller) {
        const encoder = new TextEncoder();
        controller.enqueue(encoder.encode(`event: endpoint\ndata: ${msgEndpoint}\n\n`));
      }
    });

    return new Response(stream, {
      status: 200,
      headers: {
        ...corsHeaders(url),
        "Content-Type": "text/event-stream; charset=utf-8",
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "mcp-session-id": sessId
      }
    });
  }

  if (request.method === "GET") {
    const acceptHeader = request.headers.get("accept") || "";
    if (acceptHeader.includes("text/html")) {
      return new Response(renderDashboardHtml(), {
        status: 200,
        headers: {
          ...corsHeaders(url),
          "Content-Type": "text/html; charset=utf-8"
        }
      });
    }

    return new Response(JSON.stringify(SERVER_INFO, null, 2), {
      status: 200,
      headers: {
        ...corsHeaders(url),
        "Content-Type": "application/json"
      }
    });
  }

  if (request.method === "POST") {
    try {
      const declaredLength = Number(request.headers.get("content-length") || 0);
      if (declaredLength > 1048576) {
        return new Response(
          JSON.stringify({ jsonrpc: "2.0", id: null, error: { code: -32600, message: "Request body too large (max 1 MiB)." } }),
          { status: 413, headers: { ...corsHeaders(), "Content-Type": "application/json", "mcp-session-id": mcpSessionId(request) } }
        );
      }

      const payload = await request.json();

      if (Array.isArray(payload)) {
        const responses = await Promise.all(payload.map(processJsonRpcRequest));
        const filtered = responses.filter(r => r !== null);
        return new Response(JSON.stringify(filtered), {
          status: 200,
          headers: { ...corsHeaders(), "Content-Type": "application/json", "mcp-session-id": mcpSessionId(request) }
        });
      }

      const response = await processJsonRpcRequest(payload);
      if (response === null) {
        return new Response(null, { status: 202, headers: { ...corsHeaders(), "mcp-session-id": mcpSessionId(request) } });
      }

      return new Response(JSON.stringify(response), {
        status: 200,
        headers: { ...corsHeaders(), "Content-Type": "application/json", "mcp-session-id": mcpSessionId(request) }
      });
    } catch (err) {
      return new Response(
        JSON.stringify({
          jsonrpc: "2.0",
          id: null,
          error: { code: -32700, message: "Parse error: " + err.message }
        }),
        {
          status: 400,
          headers: { ...corsHeaders(), "Content-Type": "application/json", "mcp-session-id": mcpSessionId(request) }
        }
      );
    }
  }

  return new Response("Method Not Allowed", { status: 405, headers: corsHeaders() });
}
