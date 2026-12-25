#!/usr/bin/env python3
"""
ForgeAI MCP Server for Arcade.dev
---------------------------------
Official Arcade AI Toolset / MCP Server for MetaTrader 5 (MT5)
Deep Learning & Reinforcement Learning Framework (v0.9.0-rc1).
"""

import os
import sys
from pathlib import Path
from typing import Annotated

# Ensure current directory and tools/mcp are in sys.path
_current_dir = Path(__file__).resolve().parent
_repo_mcp_dir = _current_dir.parent / "tools" / "mcp"
if str(_current_dir) not in sys.path:
    sys.path.insert(0, str(_current_dir))
if _repo_mcp_dir.exists() and str(_repo_mcp_dir) not in sys.path:
    sys.path.insert(0, str(_repo_mcp_dir))

from arcade_mcp_server import MCPApp

# Handlers live in tools/mcp/forgeai_mcp_server.py (single source; no copy here).
from forgeai_mcp_server import (
    handle_validate_fss,
    handle_generate_ea,
    handle_get_system_info,
    handle_inspect_architecture,
    handle_mql5_compile,
    handle_inspect_model,
    handle_install_framework,
)

app = MCPApp(
    name="forgeai",
    version="0.9.0-rc1",
    log_level="INFO"
)

@app.tool
def forgeai_validate_fss(
    fss_json: Annotated[dict, "The ForgeAI Strategy Specification (FSS) JSON payload to validate."]
) -> dict:
    """Validates a ForgeAI Strategy Specification (FSS) JSON payload for layer compatibility, input/output tensor dimensions, feature counts, and risk parameters."""
    return handle_validate_fss(fss_json)

@app.tool
def forgeai_generate_ea(
    fss_json: Annotated[dict, "The validated ForgeAI Strategy Specification (FSS) JSON payload."]
) -> dict:
    """Generates complete, production-grade, deterministic MQL5 Expert Advisor code from a ForgeAI Strategy Specification (FSS) JSON with indicator handles, CInferenceEngine hotpath, and trade execution."""
    return handle_generate_ea(fss_json)

@app.tool
def forgeai_get_system_info() -> dict:
    """Returns complete ForgeAI Framework v0.9.0-rc1 specs, zero-latency CInferenceEngine stats, supported layers, optimizers, losses, metrics, and continual learning features."""
    return handle_get_system_info()

@app.tool
def forgeai_inspect_architecture(
    layers: Annotated[list[dict], "Array of layer configuration objects."],
    input_dim: Annotated[int, "Input features dimension count (default: 8)."] = 8
) -> dict:
    """Analyzes a neural network layer stack for dimension consistency, trainable parameters count, memory size in KB, per-tick FLOPs, and vanishing gradient warnings."""
    return handle_inspect_architecture(layers, input_dim)

@app.tool
def mql5_compile(
    mq5_path: Annotated[str, "Absolute path to the .mq5 file to compile."],
    metaeditor_path: Annotated[str | None, "Optional custom path to metaeditor.exe."] = None
) -> dict:
    """Compiles an MQL5 file (.mq5) using MetaEditor CLI and returns compilation status, errors, and warnings."""
    return handle_mql5_compile(mq5_path, metaeditor_path)

@app.tool
def forgeai_inspect_model(
    model_path: Annotated[str, "Absolute path to the ForgeAI model file (.bin or .meta)."]
) -> dict:
    """Inspects a ForgeAI binary model weight file (.bin) or metadata file (.meta) and returns model header details."""
    return handle_inspect_model(model_path)

@app.tool
def forgeai_install_framework(
    target_path: Annotated[str | None, "Optional custom target directory (e.g. 'C:/.../MQL5')."] = None,
    force_download: Annotated[bool, "If true, downloads the latest version from GitHub repository."] = False
) -> dict:
    """Installs or updates the ForgeAI Framework into MetaTrader 5 MQL5 Include directories without user intervention."""
    return handle_install_framework(target_path, force_download)

if __name__ == "__main__":
    transport = sys.argv[1] if len(sys.argv) > 1 else "stdio"
    app.run(transport=transport, host="127.0.0.1", port=8000)
