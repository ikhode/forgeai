# ForgeAI MCP (Model Context Protocol) Server

The **ForgeAI MCP Server** connects LLMs (Cursor, Claude Desktop, VS Code, Gemini,
AutoGen, CrewAI) directly to your local MetaTrader 5 / ForgeAI environment.

Version: **0.9.0-rc1** — reported by `forgeai_get_system_info` and by the JSON-RPC
`initialize` handshake from a single constant in the script
(`FORGEAI_FRAMEWORK_VERSION`), so the server cannot drift from the library again.

---

## 🛠️ Exposed Tools

1. **`forgeai_install_framework`**: Installs or updates the ForgeAI Framework into MetaTrader 5 MQL5 Include directories without user intervention.
2. **`forgeai_validate_fss`**: Validates a strategy specification JSON payload (FSS schema) for dimensional shape compatibility and layer validities. The accepted layer names are the ones that actually exist in `layers/`.
3. **`forgeai_generate_ea`**: Generates clean, production-grade MQL5 Expert Advisor code from an FSS JSON spec.
4. **`forgeai_get_system_info`**: Returns framework version, capability profile, latency stats, supported layers/optimizers/losses/metrics, the kernel block (identity, diagnostics, plugins) and the champion/challenger semantics.
5. **`forgeai_inspect_architecture`**: Analyzes layer stacks for parameter counts, memory footprint, and FLOPs.
6. **`mql5_compile`**: Executes MetaEditor CLI (`metaeditor.exe /compile`) and parses compilation errors and warnings.
7. **`forgeai_inspect_model`**: Reads model weights (`.bin`) or metadata files (`.meta`) and returns header details.

---

## ⚙️ Setup Instructions

### 1. Claude Desktop Configuration
Add the following to your `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "forgeai": {
      "command": "python",
      "args": [
        "C:/Users/SATAP/AppData/Roaming/MetaQuotes/Terminal/D0E8209F77C8CF37AD8BF550E51FF075/MQL5/Include/ForgeAI/tools/mcp/forgeai_mcp_server.py"
      ]
    }
  }
}
```

### 2. Cursor IDE Configuration
In **Cursor Settings ➔ Features ➔ MCP Servers**:

- **Name**: `ForgeAI`
- **Type**: `command`
- **Command**: `python C:/Users/SATAP/AppData/Roaming/MetaQuotes/Terminal/D0E8209F77C8CF37AD8BF550E51FF075/MQL5/Include/ForgeAI/tools/mcp/forgeai_mcp_server.py`

---

## 🧪 Testing the MCP Server

You can run a quick JSON-RPC test over stdio:

```bash
python forgeai_mcp_server.py
```

Paste request:
```json
{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
```

Then, to confirm the advertised contract matches the tree:

```json
{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "forgeai_get_system_info", "arguments": {}}}
```

Expect `version: "0.8.0"`, `capabilities` containing `kernel`, `plugins`,
`diagnostics`, `identity` and `champion_v2`, and a `supported_layers` list that
includes `CMaxPool1DLayer`, `CBidirectionalLSTM` and `CBidirectionalGRU`.

---

## 🔗 Contract with the library

This server is tooling: it must never become a dependency of an `.mqh` file. Its
job is to describe the library accurately. When a class is renamed, added or
removed in `Include/ForgeAI/`, the lists in `handle_get_system_info()` and the
`fss` validation in `handle_validate_fss()` must be updated in the same change.

Known limits:

- `forgeai_generate_ea` produces a scaffold, not a profitable strategy. Any
  generated EA must still be compiled and tested in the Strategy Tester.
- `forgeai_get_system_info` publishes measured latency ranges from
  `docs/benchmarks.md`; it does not benchmark the host machine.
- The server cannot place, modify or close orders, and exposes no trading tool.
