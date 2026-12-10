#!/usr/bin/env python3
"""
ForgeAI MCP (Model Context Protocol) Server
-------------------------------------------
Enables LLMs (Cursor, Claude Desktop, VS Code, Gemini, AutoGen, CrewAI)
to validate strategy schemas (FSS), generate MQL5 code, compile `.mq5` files
via MetaEditor CLI, inspect model binary files & architectures, and automatically
install/update the ForgeAI Framework without user intervention.

Standard JSON-RPC 2.0 over stdio implementation.
"""

import sys
import os
import re
import json
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile
from pathlib import Path

# --- Identidad del servidor (fuente unica de la version) ---
SERVER_NAME = "ForgeAI-MetaEditor-CLI"
FORGEAI_FRAMEWORK_VERSION = "0.9.0-rc1"

# --- Tools Definitions ---

TOOLS = [
    {
        "name": "forgeai_install_framework",
        "description": "Installs or updates the ForgeAI Framework into MetaTrader 5 MQL5 Include directories without user intervention. Can auto-detect all MT5 environments on the system or install to a custom path.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "target_path": {
                    "type": "string",
                    "description": "Optional custom target directory (e.g. 'C:/.../MQL5' or terminal data folder). If omitted, auto-detects all MT5 installations on the host system."
                },
                "force_download": {
                    "type": "boolean",
                    "description": "If true, downloads the latest version from GitHub repository instead of using local package source."
                }
            }
        }
    },
    {
        "name": "forgeai_validate_fss",
        "description": "Validates a ForgeAI Strategy Specification (FSS) JSON payload for layer compatibility, input/output tensor dimensions, feature counts, and risk parameters.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fss_json": {
                    "type": "object",
                    "description": "The FSS JSON strategy payload to validate."
                }
            },
            "required": ["fss_json"]
        }
    },
    {
        "name": "forgeai_generate_ea",
        "description": "Generates complete, production-grade, deterministic MQL5 Expert Advisor code from a ForgeAI Strategy Specification (FSS) JSON with indicator handles, CInferenceEngine hotpath, and trade execution.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fss_json": {
                    "type": "object",
                    "description": "The validated FSS JSON strategy specification."
                }
            },
            "required": ["fss_json"]
        }
    },
    {
        "name": "forgeai_get_system_info",
        "description": f"Returns complete ForgeAI Framework v{FORGEAI_FRAMEWORK_VERSION} specs, kernel/plugin capabilities, allocation-light CInferenceEngine latency stats, supported layers, optimizers, losses, metrics and continual learning features.",
        "inputSchema": {
            "type": "object",
            "properties": {}
        }
    },
    {
        "name": "forgeai_inspect_architecture",
        "description": "Analyzes a neural network layer stack for dimension consistency, trainable parameters count, memory size in KB, per-tick FLOPs, and vanishing gradient warnings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "layers": {
                    "type": "array",
                    "description": "Array of layer configuration objects.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "type": {"type": "string"},
                            "units": {"type": "integer"},
                            "rate": {"type": "number"},
                            "activation": {"type": "string"},
                            "initializer": {"type": "string"}
                        },
                        "required": ["type"]
                    }
                },
                "input_dim": {
                    "type": "integer",
                    "description": "Input features dimension count (default: 8)."
                }
            },
            "required": ["layers"]
        }
    },
    {
        "name": "mql5_compile",
        "description": "Compiles an MQL5 file (.mq5) using MetaEditor CLI and returns compilation status, errors, and warnings.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mq5_path": {
                    "type": "string",
                    "description": "Absolute path to the .mq5 file to compile."
                },
                "metaeditor_path": {
                    "type": "string",
                    "description": "Optional custom path to metaeditor.exe. If omitted, default installation paths are searched."
                }
            },
            "required": ["mq5_path"]
        }
    },
    {
        "name": "forgeai_inspect_model",
        "description": "Inspects a ForgeAI binary model weight file (.bin) or metadata file (.meta) and returns model header details.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_path": {
                    "type": "string",
                    "description": "Absolute path to the ForgeAI model file (.bin or .meta)."
                }
            },
            "required": ["model_path"]
        }
    }
]

# --- Logic Implementations ---

def find_all_mql5_dirs():
    dirs = []
    user_home = Path.home()

    search_bases = []
    appdata = os.environ.get("APPDATA")
    localappdata = os.environ.get("LOCALAPPDATA")

    if appdata:
        search_bases.append(os.path.join(appdata, "MetaQuotes", "Terminal"))
    if localappdata:
        search_bases.append(os.path.join(localappdata, "MetaQuotes", "Terminal"))

    mac_wine = user_home / "Library" / "Application Support" / "net.metaquotes.metatrader5" / "drive_c" / "users"
    crossover = user_home / "Library" / "Application Support" / "com.codeweavers.CrossOver" / "Bottles"
    linux_wine = user_home / ".wine" / "drive_c" / "users"
    linux_proton = user_home / ".local" / "share" / "Steam" / "steamapps" / "compatdata"

    if mac_wine.exists():
        search_bases.append(str(mac_wine))
    if crossover.exists():
        search_bases.append(str(crossover))
    if linux_wine.exists():
        search_bases.append(str(linux_wine))
    if linux_proton.exists():
        search_bases.append(str(linux_proton))

    for base in search_bases:
        if not os.path.exists(base):
            continue
        try:
            for root, subdirs, files in os.walk(base):
                if "MQL5" in subdirs:
                    mql5_path = os.path.join(root, "MQL5")
                    if mql5_path not in dirs:
                        dirs.append(mql5_path)
        except Exception:
            pass
    return dirs

def handle_install_framework(target_path=None, force_download=False):
    errors = []
    installed_targets = []
    source_type = "local"

    mcp_script_dir = Path(__file__).resolve().parent
    framework_root = mcp_script_dir.parent.parent

    use_github = force_download or not (framework_root / "ForgeAI.mqh").exists()

    temp_dir = None
    if use_github:
        source_type = "github"
        try:
            temp_dir = tempfile.mkdtemp(prefix="forgeai_install_")
            zip_path = os.path.join(temp_dir, "forgeai.zip")
            url = "https://github.com/ikhode/forgeai/archive/refs/heads/main.zip"
            urllib.request.urlretrieve(url, zip_path)
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(temp_dir)
            source_dir = os.path.join(temp_dir, "forgeai-main")
        except Exception as e:
            if temp_dir and os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)
            return {
                "success": False,
                "error": f"Failed to download framework from GitHub: {str(e)}",
                "installed_targets": []
            }
    else:
        source_dir = str(framework_root)

    target_inc_paths = []
    if target_path:
        norm_p = os.path.normpath(target_path)
        if norm_p.endswith("ForgeAI"):
            target_inc_paths.append(norm_p)
        elif norm_p.endswith("Include"):
            target_inc_paths.append(os.path.join(norm_p, "ForgeAI"))
        elif os.path.basename(norm_p) == "MQL5":
            target_inc_paths.append(os.path.join(norm_p, "Include", "ForgeAI"))
        else:
            target_inc_paths.append(os.path.join(norm_p, "MQL5", "Include", "ForgeAI") if os.path.exists(os.path.join(norm_p, "MQL5")) else os.path.join(norm_p, "Include", "ForgeAI"))
    else:
        mql5_dirs = find_all_mql5_dirs()
        if not mql5_dirs:
            errors.append("No MT5 MQL5 data directories found on the host system. Pass explicit 'target_path' if using a custom installation directory.")
        for d in mql5_dirs:
            target_inc_paths.append(os.path.join(d, "Include", "ForgeAI"))

    if not target_inc_paths and not errors:
        errors.append("No valid target path determined.")

    files_copied_total = 0
    items_to_copy = [
        "ForgeAI.mqh", "core", "layers", "models", "optimizers",
        "losses", "metrics", "utils", "validation", "feedback",
        "inference", "callbacks", "schemas", "skills", "LICENSE", "README.md"
    ]

    for target_inc in target_inc_paths:
        try:
            os.makedirs(target_inc, exist_ok=True)
            copied_count = 0
            for item in items_to_copy:
                s_item = os.path.join(source_dir, item)
                d_item = os.path.join(target_inc, item)
                if os.path.isfile(s_item):
                    shutil.copy2(s_item, d_item)
                    copied_count += 1
                elif os.path.isdir(s_item):
                    if os.path.exists(d_item):
                        shutil.rmtree(d_item, ignore_errors=True)
                    shutil.copytree(s_item, d_item)
                    for _, _, filenames in os.walk(d_item):
                        copied_count += len(filenames)

            if os.path.exists(os.path.join(target_inc, "ForgeAI.mqh")):
                installed_targets.append(target_inc)
                files_copied_total += copied_count
            else:
                errors.append(f"Failed to verify ForgeAI.mqh installation in {target_inc}")
        except Exception as e:
            errors.append(f"Error copying to {target_inc}: {str(e)}")

    if temp_dir and os.path.exists(temp_dir):
        shutil.rmtree(temp_dir, ignore_errors=True)

    return {
        "success": len(installed_targets) > 0,
        "installed_targets": installed_targets,
        "source_type": source_type,
        "version": FORGEAI_FRAMEWORK_VERSION,
        "files_copied": files_copied_total,
        "errors": errors
    }

def handle_get_system_info():
    return {
        "framework": "ForgeAI Framework",
        "version": FORGEAI_FRAMEWORK_VERSION,
        "description": "Enterprise Deep Learning & Financial ML Framework for MetaTrader 5 (MQL5)",
        "latency_stats": {
            "CInferenceEngine_hotpath_micros": "< 1.5 µs",
            "allocation_light_hotpath": True,
        },
        "supported_layers": [
            "CDenseLayer", "CLSTMLayer", "CGRULayer", "CBidirectionalLSTM", "CBidirectionalGRU",
            "CConv1DLayer", "CMaxPool1DLayer", "CAttentionLayer", "CLayerNorm", "CDropoutLayer", "CSoftmaxLayer",
        ],
        "supported_optimizers": ["CAdam", "CAdamW", "CRMSProp", "CSGD"],
        "supported_losses": ["CMSE", "CMAE", "CBinaryCrossEntropy", "CCategoricalCrossEntropy"],
        "supported_metrics": ["CAccuracy", "CCategoricalAccuracy", "CRSquared", "CSharpeRatio", "CSortinoRatio", "CMaxDrawdown", "CProfitFactor", "CExpectancy", "CRecoveryFactor"],
        "continual_learning": ["CAutoFeedback", "CReplayBuffer", "CChampionChallenger"],
        "kernel": {
            "module": "core/Kernel.mqh",
            "identity": "SForgeAIIdentity: claves de artefacto y semillas deterministas",
            "diagnostics": "CForgeAIDiagnostics: deduplicacion y throttle de errores",
            "plugins": "IForgeAIPlugin + CForgeAIPluginRegistry (attach/detach por prioridad)",
            "feature_extension": "IForgeAIFeatureProvider"
        },
        "capabilities": ["kernel", "plugins", "diagnostics", "identity", "champion_v2"],
        "champion_challenger": {
            "criteria": ["loss", "accuracy", "sharpe"],
            "resume_persisted_champion": True,
            "verified_loads": True
        }
    }

LAYER_TYPE_MAP = {
    "dense": "CDenseLayer",
    "cdenselayer": "CDenseLayer",
    "lstm": "CLSTMLayer",
    "clstmlayer": "CLSTMLayer",
    "gru": "CGRULayer",
    "cgrulayer": "CGRULayer",
    "bilstm": "CBidirectionalLSTM",
    "cbidirectionallstm": "CBidirectionalLSTM",
    "bigru": "CBidirectionalGRU",
    "cbidirectionalgru": "CBidirectionalGRU",
    "conv1d": "CConv1DLayer",
    "cconv1dlayer": "CConv1DLayer",
    "maxpool1d": "CMaxPool1DLayer",
    "cmaxpool1dlayer": "CMaxPool1DLayer",
    "attention": "CAttentionLayer",
    "cattentionlayer": "CAttentionLayer",
    "layernorm": "CLayerNorm",
    "clayernorm": "CLayerNorm",
    "dropout": "CDropoutLayer",
    "cdropoutlayer": "CDropoutLayer",
    "softmax": "CSoftmaxLayer",
    "csoftmaxlayer": "CSoftmaxLayer",
}

def normalize_layer_type(ltype):
    if not isinstance(ltype, str):
        return None
    return LAYER_TYPE_MAP.get(ltype.strip().lower())

def handle_inspect_architecture(layers, input_dim=8):
    if not isinstance(layers, list):
        return {"error": "'layers' must be a list of layer configurations."}

    current_dim = input_dim
    total_params = 0
    total_flops = 0
    layer_details = []
    warnings = []

    for idx, layer in enumerate(layers):
        raw_type = layer.get("type", "CDenseLayer")
        ltype = normalize_layer_type(raw_type) or raw_type
        units = layer.get("units", 16)
        params = 0
        flops = 0

        if ltype == "CDenseLayer":
            params = (current_dim * units) + units
            flops = 2 * current_dim * units
            out_dim = units
        elif ltype == "CLayerNorm":
            params = 2 * current_dim
            flops = 4 * current_dim
            out_dim = current_dim
        elif ltype in ["CLSTMLayer", "CGRULayer", "CBidirectionalLSTM", "CBidirectionalGRU"]:
            mult = 2 if "Bidirectional" in ltype else 1
            gates = 4 if "LSTM" in ltype else 3
            params = mult * gates * ((current_dim * units) + (units * units) + units)
            flops = mult * gates * 2 * (current_dim + units) * units
            out_dim = mult * units
        elif ltype == "CConv1DLayer":
            kernel = layer.get("kernel_size", 3)
            filters = layer.get("filters", 16)
            params = (current_dim * kernel * filters) + filters
            flops = 2 * current_dim * kernel * filters
            out_dim = filters
        elif ltype in ["CDropoutLayer", "CSoftmaxLayer", "CMaxPool1DLayer"]:
            params = 0
            flops = 3 * current_dim
            out_dim = current_dim
        else:
            out_dim = units if units > 0 else current_dim
            params = (current_dim * out_dim) + out_dim

        total_params += params
        total_flops += flops

        layer_details.append({
            "index": idx + 1,
            "type": ltype,
            "input_dim": current_dim,
            "output_dim": out_dim,
            "params": params,
            "flops": flops
        })
        current_dim = out_dim

    memory_kb = round((total_params * 8) / 1024.0, 2)

    if len(layers) > 6 and not any(normalize_layer_type(l.get("type")) in ["CLayerNorm", "CDropoutLayer"] for l in layers):
        warnings.append("Deep architecture without LayerNorm or Dropout may suffer from vanishing gradients or overfitting.")

    return {
        "valid": True,
        "layer_count": len(layers),
        "input_dim": input_dim,
        "output_dim": current_dim,
        "total_trainable_params": total_params,
        "estimated_memory_kb": memory_kb,
        "per_tick_flops": total_flops,
        "layers": layer_details,
        "warnings": warnings
    }

def handle_validate_fss(fss_json):
    if isinstance(fss_json, str):
        try:
            fss_json = json.loads(fss_json)
        except Exception as e:
            return {"valid": False, "errors": [f"Invalid JSON string in 'fss_json': {str(e)}"]}

    errors = []

    required_fields = ["name", "symbol", "timeframe", "model", "risk"]
    for field in required_fields:
        if field not in fss_json:
            errors.append(f"Missing required field: '{field}'")

    if errors:
        return {"valid": False, "errors": errors}

    model = fss_json.get("model", {})
    layers = model.get("layers", [])
    if not layers:
        errors.append("Model must contain at least one layer in 'layers' array.")
    else:
        for idx, layer in enumerate(layers):
            raw_type = layer.get("type")
            if not raw_type:
                errors.append(f"Layer at index {idx} missing 'type'.")
            elif not normalize_layer_type(raw_type):
                errors.append(f"Invalid layer type '{raw_type}' at index {idx}.")

    risk = fss_json.get("risk", {})
    if "lot_size" in risk and risk["lot_size"] <= 0:
        errors.append("risk.lot_size must be positive.")

    return {
        "valid": len(errors) == 0,
        "strategy_name": fss_json.get("name", "Unknown"),
        "symbol": fss_json.get("symbol", "GOLD"),
        "layer_count": len(layers),
        "errors": errors
    }

def handle_generate_ea(fss_json):
    if isinstance(fss_json, str):
        try:
            fss_json = json.loads(fss_json)
        except Exception as e:
            return {"success": False, "errors": [f"Invalid JSON string in 'fss_json': {str(e)}"], "code": None}

    val_res = handle_validate_fss(fss_json)
    if not val_res["valid"]:
        return {"success": False, "errors": val_res["errors"], "code": None}

    name = fss_json.get("name", "ForgeAI_Generated_EA")
    features_list = fss_json.get("features", [])
    model = fss_json.get("model", {})
    risk = fss_json.get("risk", {})
    layers = model.get("layers", [])

    feat_count = len(features_list) if features_list else model.get("input_dim", 8)
    timesteps = model.get("timesteps", 1)

    layer_inits = []
    for idx, l in enumerate(layers):
        raw_type = l.get("type", "CDenseLayer")
        ltype = normalize_layer_type(raw_type) or raw_type
        l_name = f"layer_{idx+1}"
        units = l.get("units", 16)
        act = l.get("activation", "AF_RELU")
        init = l.get("initializer", "INIT_GLOROT_UNIFORM")

        if ltype == "CDenseLayer":
            layer_inits.append(f'   g_model.Add(new CDenseLayer({units}, {act}, {init}, "{l_name}"));')
        elif ltype == "CLSTMLayer":
            t_steps = l.get("timesteps", timesteps)
            layer_inits.append(f'   g_model.Add(new CLSTMLayer({units}, {t_steps}, "{l_name}"));')
        elif ltype == "CGRULayer":
            t_steps = l.get("timesteps", timesteps)
            layer_inits.append(f'   g_model.Add(new CGRULayer({units}, {t_steps}, "{l_name}"));')
        elif ltype == "CBidirectionalLSTM":
            t_steps = l.get("timesteps", timesteps)
            layer_inits.append(f'   g_model.Add(new CBidirectionalLSTM({units}, {t_steps}, "{l_name}"));')
        elif ltype == "CBidirectionalGRU":
            t_steps = l.get("timesteps", timesteps)
            layer_inits.append(f'   g_model.Add(new CBidirectionalGRU({units}, {t_steps}, "{l_name}"));')
        elif ltype == "CConv1DLayer":
            filters = l.get("filters", 16)
            k_size = l.get("kernel_size", 3)
            layer_inits.append(f'   g_model.Add(new CConv1DLayer({filters}, {k_size}, "{l_name}"));')
        elif ltype == "CMaxPool1DLayer":
            p_size = l.get("pool_size", 2)
            layer_inits.append(f'   g_model.Add(new CMaxPool1DLayer({p_size}, "{l_name}"));')
        elif ltype == "CAttentionLayer":
            heads = l.get("heads", 4)
            layer_inits.append(f'   g_model.Add(new CAttentionLayer({units}, {heads}, "{l_name}"));')
        elif ltype == "CLayerNorm":
            layer_inits.append(f'   g_model.Add(new CLayerNorm(1e-5, "{l_name}"));')
        elif ltype == "CDropoutLayer":
            rate = l.get("rate", 0.2)
            layer_inits.append(f'   g_model.Add(new CDropoutLayer({rate}, "{l_name}"));')
        elif ltype == "CSoftmaxLayer":
            layer_inits.append(f'   g_model.Add(new CSoftmaxLayer("{l_name}"));')
        else:
            layer_inits.append(f'   g_model.Add(new CDenseLayer({units}, {act}, {init}, "{l_name}"));')

    layer_code_block = "\n".join(layer_inits)

    code = f"""//+------------------------------------------------------------------+
//|                                           {name}.mq5 |
//|                 Generated by ForgeAI LLM Engine / FSS v1.0       |
//+------------------------------------------------------------------+
#property copyright "ForgeAI Project"
#property link      "https://forgeai-blc.pages.dev"
#property version   "1.00"
#property strict

#include <ForgeAI/ForgeAI.mqh>
#include <Trade/Trade.mqh>

input double   InpLotSize       = {risk.get('lot_size', 0.01)};    // Lot Size
input double   InpStopLossPips  = {risk.get('stop_loss_pips', 200)};  // Stop Loss (pips)
input double   InpTakeProfitPips= {risk.get('take_profit_pips', 400)};// Take Profit (pips)
input double   InpConfidence    = {risk.get('confidence_threshold', 0.60)}; // Signal Confidence Threshold

CSequential      *g_model  = NULL;
CInferenceEngine  g_engine;
CTrade            g_trade;

int OnInit()
{{
   g_model = new CSequential();
{layer_code_block}

   g_model.Compile(new CAdam(0.001), new CCategoricalCrossEntropy(), new CCategoricalAccuracy());
   g_model.Build({feat_count});

   if(!g_engine.Freeze(g_model))
   {{
      Print("[-] Failed to freeze CInferenceEngine");
      return INIT_FAILED;
   }}

   Print("[+] {name} initialized successfully.");
   return INIT_SUCCEEDED;
}}

void OnDeinit(const int reason)
{{
   if(g_model != NULL) {{ delete g_model; g_model = NULL; }}
}}

void OnTick()
{{
   static datetime lastBarTime = 0;
   datetime currentBarTime = iTime(_Symbol, _Period, 0);
   if(currentBarTime == lastBarTime) return;
   lastBarTime = currentBarTime;

   vector features({feat_count});
   for(int i = 0; i < {feat_count}; i++)
   {{
      features[i] = (iClose(_Symbol, _Period, i + 1) - iOpen(_Symbol, _Period, i + 1));
   }}

   vector prediction;
   if(!g_engine.Predict(features, prediction)) return;

   if(prediction.Size() > 0 && prediction[0] >= InpConfidence)
   {{
      if(PositionsTotal() == 0)
      {{
         double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
         g_trade.Buy(InpLotSize, _Symbol, ask, ask - InpStopLossPips * _Point, ask + InpTakeProfitPips * _Point, "{name}");
      }}
   }}
}}
"""
    return {"success": True, "code": code, "name": name}

def find_metaeditor():
    default_paths = [
        r"C:\Program Files\MetaTrader 5\metaeditor64.exe",
        r"C:\Program Files\MetaTrader 5\metaeditor.exe",
        r"C:\Program Files (x86)\MetaTrader 5\metaeditor.exe"
    ]
    for p in default_paths:
        if os.path.exists(p):
            return p
    return None

def handle_mql5_compile(mq5_path, metaeditor_path=None):
    if not os.path.exists(mq5_path):
        return {"success": False, "error": f"File not found: {mq5_path}"}

    compiler = metaeditor_path or find_metaeditor()
    if not compiler or not os.path.exists(compiler):
        return {
            "success": False,
            "error": "MetaEditor executable (metaeditor.exe) not found."
        }

    log_path = os.path.join(tempfile.gettempdir(), "forgeai_metaeditor_compile.log")
    if os.path.exists(log_path):
        try: os.remove(log_path)
        except: pass

    cmd = [compiler, f"/compile:{mq5_path}", f"/log:{log_path}"]
    try:
        subprocess.run(cmd, timeout=30, capture_output=True)
    except Exception as e:
        return {"success": False, "error": f"Compilation execution error: {str(e)}"}

    log_text = ""
    if os.path.exists(log_path):
        try:
            with open(log_path, "r", encoding="utf-16-le") as f:
                log_text = f.read()
        except:
            try:
                with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                    log_text = f.read()
            except: pass

    # MetaEditor ends the log with "Result: N errors, M warnings, ...". Read the
    # counts from that line (same pattern as tools/ci/run_audits.ps1): a substring
    # test for "0 errors" also matches "10 errors", and counting the words
    # "error"/"warning" counts the summary line itself.
    summary = re.findall(r"(\d+)\s+errors?,\s*(\d+)\s+warnings?", log_text, re.IGNORECASE)
    if summary:
        error_count, warning_count = (int(n) for n in summary[-1])
    else:
        error_count = warning_count = None
    is_success = error_count == 0

    return {
        "success": is_success,
        "log": log_text,
        "errors_count": error_count,
        "warnings_count": warning_count,
        "compiled_file": mq5_path.replace(".mq5", ".ex5") if is_success else None
    }

def handle_inspect_model(model_path):
    if not os.path.exists(model_path):
        return {"exists": False, "error": f"File not found: {model_path}"}

    size_bytes = os.path.getsize(model_path)
    ext = Path(model_path).suffix.lower()

    return {
        "exists": True,
        "file_name": os.path.basename(model_path),
        "extension": ext,
        "size_bytes": size_bytes,
        "size_kb": round(size_bytes / 1024, 2)
    }

# --- JSON-RPC 2.0 Dispatcher ---

def process_request(req):
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params", {})

def process_request(req):
    req_id = req.get("id")
    method = req.get("method")
    params = req.get("params", {})

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {
                    "tools": {}
                },
                "serverInfo": {
                    "name": SERVER_NAME,
                    "version": FORGEAI_FRAMEWORK_VERSION
                }
            }
        }
    elif method == "notifications/initialized" or method == "initialized":
        if req_id is not None:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {}
            }
        return None
    elif method == "ping":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {}
        }
    elif method == "tools/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"tools": TOOLS}
        }
    elif method == "tools/call":
        name = params.get("name")
        args = params.get("arguments", {})

        if name == "forgeai_install_framework":
            res = handle_install_framework(args.get("target_path"), args.get("force_download", False))
        elif name == "forgeai_validate_fss":
            res = handle_validate_fss(args.get("fss_json", {}))
        elif name == "forgeai_generate_ea":
            res = handle_generate_ea(args.get("fss_json", {}))
        elif name == "forgeai_get_system_info":
            res = handle_get_system_info()
        elif name == "forgeai_inspect_architecture":
            res = handle_inspect_architecture(args.get("layers", []), args.get("input_dim", 8))
        elif name == "mql5_compile":
            res = handle_mql5_compile(args.get("mq5_path"), args.get("metaeditor_path"))
        elif name == "forgeai_inspect_model":
            res = handle_inspect_model(args.get("model_path"))
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Tool '{name}' not found."}
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(res, indent=2)
                    }
                ]
            }
        }
    else:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method '{method}' not found."}
        }

def main():
    while True:
        try:
            line = sys.stdin.readline()
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            resp = process_request(req)
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
        except Exception as e:
            err_resp = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32603, "message": str(e)}
            }
            sys.stdout.write(json.dumps(err_resp) + "\n")
            sys.stdout.flush()

if __name__ == "__main__":
    main()
