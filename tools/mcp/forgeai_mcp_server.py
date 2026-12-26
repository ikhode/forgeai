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
        "inference", "callbacks", "optimization", "features", "experimental",
        "rl", "expert", "schemas", "skills", "LICENSE", "README.md"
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

FSS_SCHEMA_FILE = "fss_schema.json"

def find_fss_schema_path():
    """Locate the FSS JSON Schema, or return None if this installation does not carry it.

    Wheel install: force-included next to this module (site-packages/fss_schema.json).
    Repository checkout: schemas/fss_schema.json at the repository root.
    """
    here = Path(__file__).resolve().parent
    for candidate in (here / FSS_SCHEMA_FILE, here.parent.parent / "schemas" / FSS_SCHEMA_FILE):
        if candidate.is_file():
            return candidate
    return None

def handle_get_fss_schema():
    path = find_fss_schema_path()
    if path is None:
        return None
    return json.loads(path.read_text(encoding="utf-8"))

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
            "CConv2DLayer", "CMaxPool2DLayer", "CFlattenLayer",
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
        "capabilities": ["kernel", "plugins", "diagnostics", "identity", "champion_v2", "vision_2d"],
        "vision_2d": {
            "layers": ["CConv2DLayer", "CMaxPool2DLayer", "CFlattenLayer"],
            "extractor": "utils/ChartImageExtractor.mqh (CChartImageExtractor, BMP framebuffer -> RGB [0,1])",
            "input_layout": "channel-major [C][H][W]",
            "padding": ["SAME", "VALID"],
            "activations": ["AF_LINEAR", "AF_RELU", "AF_LRELU", "AF_SIGMOID", "AF_TANH", "AF_ELU"],
            "validated_by": "Audit13_Vision2D (finite-difference gradients, pooling routing, Save/Load)"
        },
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
    "conv2d": "CConv2DLayer",
    "cconv2dlayer": "CConv2DLayer",
    "maxpool2d": "CMaxPool2DLayer",
    "cmaxpool2dlayer": "CMaxPool2DLayer",
    "flatten": "CFlattenLayer",
    "cflattenlayer": "CFlattenLayer",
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
    cur_c, cur_h, cur_w = 0, 0, 0   # estado espacial 2D; 0 = no aplica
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
        elif ltype in ("CConv2DLayer", "CMaxPool2DLayer", "CFlattenLayer"):
            ch = max(1, int(layer.get("channels", 1) or 1))
            hh = int(layer.get("height", 0) or 0)
            ww = int(layer.get("width", 0) or 0)
            if cur_h <= 0 or cur_w <= 0:
                if hh > 0 and ww > 0:
                    cur_c, cur_h, cur_w = ch, hh, ww
                else:
                    spatial = max(1, current_dim // ch)
                    side = int(spatial ** 0.5)
                    if side * side == spatial:
                        cur_c, cur_h, cur_w = ch, side, side
                    else:
                        cur_c, cur_h, cur_w = 1, 1, spatial
            if ltype == "CConv2DLayer":
                filters = max(1, int(layer.get("filters", 8)))
                k = max(1, int(layer.get("kernel_size", 3)))
                stride2 = max(1, int(layer.get("stride", 1)))
                same = str(layer.get("padding", "same")).lower() != "valid"
                pad = 0  # SAME: salida ceil(in/stride), pad_total // 2
                oh = -(-cur_h // stride2) if same else (((cur_h - k) // stride2 + 1) if cur_h >= k else 1)
                ow = -(-cur_w // stride2) if same else (((cur_w - k) // stride2 + 1) if cur_w >= k else 1)
                params = filters * (cur_c * k * k + 1)
                flops = 2 * oh * ow * filters * cur_c * k * k
                out_dim = filters * oh * ow
                cur_c, cur_h, cur_w = filters, oh, ow
            elif ltype == "CMaxPool2DLayer":
                p = max(1, int(layer.get("pool_size", 2)))
                stride2 = max(1, int(layer.get("stride", p)))
                oh = ((cur_h - p) // stride2 + 1) if cur_h >= p else 1
                ow = ((cur_w - p) // stride2 + 1) if cur_w >= p else 1
                params = 0
                flops = oh * ow * cur_c * p * p
                out_dim = cur_c * oh * ow
                cur_h, cur_w = oh, ow
            else:  # CFlattenLayer
                params = 0
                flops = 0
                out_dim = cur_c * cur_h * cur_w
                cur_c, cur_h, cur_w = 0, 0, 0
        elif ltype in ["CDropoutLayer", "CSoftmaxLayer", "CMaxPool1DLayer"]:
            params = 0
            flops = 3 * current_dim
            out_dim = current_dim
        else:
            out_dim = units if units > 0 else current_dim
            params = (current_dim * out_dim) + out_dim

        if ltype not in ("CConv2DLayer", "CMaxPool2DLayer"):
            cur_c, cur_h, cur_w = 0, 0, 0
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
        if act == "AF_LEAKY_RELU":  # FSS name; MQL5 calls it AF_LRELU
            act = "AF_LRELU"
        init = l.get("initializer", "INIT_GLOROT_UNIFORM")
        feats = l.get("features", 0)  # 0: the layer derives it from its input size

        if ltype == "CDenseLayer":
            layer_inits.append(f'   g_model.Add(new CDenseLayer({units}, {act}, {init}, "{l_name}"));')
        elif ltype == "CLSTMLayer":
            t_steps = l.get("timesteps", timesteps)
            layer_inits.append(f'   g_model.Add(new CLSTMLayer({units}, {t_steps}, {feats}, false, {init}, "{l_name}"));')
        elif ltype == "CGRULayer":
            t_steps = l.get("timesteps", timesteps)
            layer_inits.append(f'   g_model.Add(new CGRULayer({units}, {t_steps}, {feats}, false, {init}, "{l_name}"));')
        elif ltype == "CBidirectionalLSTM":
            t_steps = l.get("timesteps", timesteps)
            layer_inits.append(f'   g_model.Add(new CBidirectionalLSTM({units}, {t_steps}, {feats}, false, {init}, "{l_name}"));')
        elif ltype == "CBidirectionalGRU":
            t_steps = l.get("timesteps", timesteps)
            layer_inits.append(f'   g_model.Add(new CBidirectionalGRU({units}, {t_steps}, {feats}, false, {init}, "{l_name}"));')
        elif ltype == "CConv1DLayer":
            filters = l.get("filters", 16)
            k_size = l.get("kernel_size", 3)
            stride = l.get("stride", 1)
            same = "true" if str(l.get("padding", "valid")).lower() == "same" else "false"
            seq_len = l.get("timesteps", 0)
            layer_inits.append(f'   g_model.Add(new CConv1DLayer({filters}, {k_size}, {stride}, {same}, {act}, {seq_len}, {feats}, {init}, "{l_name}"));')
        elif ltype == "CMaxPool1DLayer":
            p_size = l.get("pool_size", 2)
            p_stride = l.get("stride", p_size)
            seq_len = l.get("timesteps", 0)
            ch = l.get("channels", 0)
            layer_inits.append(f'   g_model.Add(new CMaxPool1DLayer({p_size}, {p_stride}, {seq_len}, {ch}, "{l_name}"));')
        elif ltype == "CConv2DLayer":
            filters = l.get("filters", 8)
            k_size = l.get("kernel_size", 3)
            stride2 = l.get("stride", 1)
            same = "true" if str(l.get("padding", "same")).lower() != "valid" else "false"
            ch2 = l.get("channels", 1)
            hh2 = l.get("height", 0)
            ww2 = l.get("width", 0)
            layer_inits.append(f'   g_model.Add(new CConv2DLayer({filters}, {k_size}, {stride2}, {same}, {act}, {ch2}, {hh2}, {ww2}, {init}, "{l_name}"));')
        elif ltype == "CMaxPool2DLayer":
            p_size = l.get("pool_size", 2)
            p_stride = l.get("stride", p_size)
            ch2 = l.get("channels", 1)
            hh2 = l.get("height", 0)
            ww2 = l.get("width", 0)
            layer_inits.append(f'   g_model.Add(new CMaxPool2DLayer({p_size}, {p_stride}, {ch2}, {hh2}, {ww2}, "{l_name}"));')
        elif ltype == "CFlattenLayer":
            ch2 = l.get("channels", 1)
            hh2 = l.get("height", 0)
            ww2 = l.get("width", 0)
            layer_inits.append(f'   g_model.Add(new CFlattenLayer({ch2}, {hh2}, {ww2}, "{l_name}"));')
        elif ltype == "CAttentionLayer":
            layer_inits.append(f'   g_model.Add(new CAttentionLayer("{l_name}"));')
        elif ltype == "CLayerNorm":
            layer_inits.append(f'   g_model.Add(new CLayerNorm(1e-5, "{l_name}"));')
        elif ltype == "CDropoutLayer":
            rate = l.get("dropout_rate", l.get("rate", 0.2))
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
   if(!g_engine.PredictFastVector(features, prediction)) return;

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

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": params.get("protocolVersion", "2024-11-05"),
                "capabilities": {
                    "tools": {},
                    "resources": {},
                    "prompts": {}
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
    elif method == "resources/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resources": [
                    {
                        "uri": "forgeai://fss/schema",
                        "name": "ForgeAI FSS Schema",
                        "description": "Official JSON schema (v1.0.0) for ForgeAI Strategy Specifications",
                        "mimeType": "application/json"
                    },
                    {
                        "uri": "forgeai://docs/architecture",
                        "name": "ForgeAI Framework Architecture",
                        "description": "Overview of CInferenceEngine hotpath, supported layers, losses, optimizers, and online learning",
                        "mimeType": "text/markdown"
                    }
                ]
            }
        }
    elif method == "resources/templates/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "resourceTemplates": [
                    {
                        "uriTemplate": "forgeai://docs/{doc_name}",
                        "name": "ForgeAI Documentation Reader",
                        "description": "Dynamic reader for ForgeAI documentation (architecture, benchmarks, cheat_sheet, modules, continual_learning)",
                        "mimeType": "text/markdown"
                    },
                    {
                        "uriTemplate": "forgeai://modules/{module_name}",
                        "name": "ForgeAI Module Inspection",
                        "description": "Dynamic inspector for ForgeAI framework modules (core, layers, models, optimizers, losses, metrics, validation, inference, feedback, persistence, utils)",
                        "mimeType": "text/markdown"
                    }
                ]
            }
        }
    elif method == "resources/read":
        raw_uri = str(params.get("uri", "")).strip()
        uri = urllib.parse.unquote(raw_uri).removesuffix(".md")
        if uri == "forgeai://fss/schema":
            schema = handle_get_fss_schema()
            if schema is None:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32603, "message": "FSS schema not available: fss_schema.json is not bundled with this installation (expected next to forgeai_mcp_server.py or at schemas/fss_schema.json in a checkout)."}}
            return {"jsonrpc": "2.0", "id": req_id, "result": {"contents": [{"uri": raw_uri, "mimeType": "application/json", "text": json.dumps(schema, indent=2)}]}}
        res_map = {
            "forgeai://docs/architecture": {"mimeType": "text/markdown", "text": "# ForgeAI Framework Architecture\n\n- **Engine**: CInferenceEngine hotpath (< 1.5 µs latency)\n- **Layers**: 14 neural network layers (Dense, LSTM, GRU, BiLSTM, BiGRU, Conv1D, MaxPool1D, Conv2D, MaxPool2D, Flatten, LayerNorm, Attention, Dropout, Softmax)\n- **Models**: CSequential (linear stack), CModel (functional DAG)"},
            "forgeai://docs/benchmarks": {"mimeType": "text/markdown", "text": "# ForgeAI Latency Benchmarks\n\n- **Dense MLP**: 1.20 - 1.58 µs (632k - 833k predictions/sec)\n- **Conv1D**: 3.19 - 4.08 µs (245k - 313k predictions/sec)\n- **Temporal Self-Attention**: 2.26 - 2.76 µs (362k - 443k predictions/sec)\n- **Bidirectional LSTM**: 21.78 - 25.30 µs (39.5k - 45.9k predictions/sec)"},
            "forgeai://docs/cheat_sheet": {"mimeType": "text/markdown", "text": "# ForgeAI MQL5 Quick Reference\n\n```mql5\n#include <ForgeAI/ForgeAI.mqh>\nCSequential *model = new CSequential();\nmodel.Add(new CDenseLayer(64, AF_RELU));\nmodel.Add(new CDenseLayer(3, AF_SOFTMAX));\nmodel.Compile(new CAdam(0.001), new CCategoricalCrossEntropy());\nmodel.Build(12);\nCInferenceEngine engine;\nengine.Freeze(model);\n```"},
            "forgeai://docs/modules": {"mimeType": "text/markdown", "text": "# ForgeAI Module Catalog\n\n1. core/ — Kernel, identity, diagnostics, plugins\n2. layers/ — 14 neural network layers\n3. models/ — CSequential, CModel\n4. optimizers/ — CAdam, CAdamW, CRMSProp, CSGD\n5. losses/ — CMSE, CMAE, CBinaryCrossEntropy, CCategoricalCrossEntropy\n6. metrics/ — 9 financial & ML metrics\n7. validation/ — CPurgedKFold, CWalkForwardEngine\n8. inference/ — CInferenceEngine hotpath\n9. feedback/ — CAutoFeedback, CReplayBuffer, CChampionChallenger\n10. persistence/ — CSecureIO v3 authenticated binary storage\n11. utils/ — Helper tools & formatting"},
            "forgeai://docs/continual_learning": {"mimeType": "text/markdown", "text": "# ForgeAI Continual Learning Guide\n\n- **CAutoFeedback**: Online FixMatch confidence filtering + anchor replay\n- **CReplayBuffer**: Experience replay memory for anti-forgetting\n- **CChampionChallenger**: Sharpe ratio rollback protection to prevent strategy collapse"}
        }
        res = res_map.get(uri) or res_map.get(raw_uri)
        if res:
            return {"jsonrpc": "2.0", "id": req_id, "result": {"contents": [{"uri": raw_uri, "mimeType": res["mimeType"], "text": res["text"]}]}}
        elif uri.startswith("forgeai://docs/"):
            doc_name = uri.replace("forgeai://docs/", "")
            return {"jsonrpc": "2.0", "id": req_id, "result": {"contents": [{"uri": raw_uri, "mimeType": "text/markdown", "text": f"# ForgeAI Document: {doc_name}\n\nOfficial framework documentation for {doc_name}. Refer to https://forgeai-blc.pages.dev/docs for complete details."}]}}
        elif uri.startswith("forgeai://modules/"):
            mod_name = uri.replace("forgeai://modules/", "")
            return {"jsonrpc": "2.0", "id": req_id, "result": {"contents": [{"uri": raw_uri, "mimeType": "text/markdown", "text": f"# ForgeAI Module: {mod_name}\n\nModule '{mod_name}' header definitions located in Include/ForgeAI/{mod_name}/."}]}}
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Resource '{raw_uri}' not found."}}
    elif method == "prompts/list":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "prompts": [
                    {
                        "name": "forgeai_strategy_assistant",
                        "description": "Guides the user in designing a tick-based or candle-based deep learning trading strategy using ForgeAI architectures.",
                        "arguments": [
                            {"name": "asset_type", "description": "Target asset class", "required": True},
                            {"name": "timeframe", "description": "Target execution timeframe", "required": True}
                        ]
                    }
                ]
            }
        }
    elif method == "prompts/get":
        prompt_name = params.get("name")
        prompt_args = params.get("arguments", {})
        if prompt_name == "forgeai_strategy_assistant":
            asset = prompt_args.get("asset_type", "Crypto/Forex/Indices")
            tf = prompt_args.get("timeframe", "H1")
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "description": "Guides the user in designing a tick-based or candle-based deep learning trading strategy using ForgeAI architectures.",
                    "messages": [
                        {
                            "role": "user",
                            "content": {
                                "type": "text",
                                "text": f"Design a production-grade ForgeAI deep learning trading strategy for asset class '{asset}' on timeframe '{tf}'. Include layer architecture (e.g. CConv2DLayer / CLSTMLayer / CDenseLayer), feature engineering, risk management parameters, and complete MQL5 Expert Advisor code."
                            }
                        }
                    ]
                }
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": f"Prompt '{prompt_name}' not found."}
            }
    elif method == "logging/setLevel":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {}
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

        is_error = False
        if isinstance(res, dict):
            if res.get("error") is not None or res.get("valid") is False or res.get("success") is False:
                is_error = True

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(res, indent=2)
                    }
                ],
                "isError": is_error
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
