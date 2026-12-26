# ForgeAI MCP (Model Context Protocol) Server

The **ForgeAI MCP Server** connects LLMs (Cursor, Claude Desktop, VS Code, Gemini,
AutoGen, CrewAI) directly to your local MetaTrader 5 / ForgeAI environment.

Version: **0.9.0-rc1** — reported by `forgeai_get_system_info` and by the JSON-RPC
`initialize` handshake from a single constant in the script
(`FORGEAI_FRAMEWORK_VERSION`).

Standard Specification: Aligned with **Model Context Protocol** ([modelcontextprotocol.io](https://modelcontextprotocol.io/)).

---

## 🌐 MCP Ecosystem & modelcontextprotocol.io Registry

ForgeAI MCP Server supports all deployment models defined by the Model Context Protocol standard:

1. **Local STDIO Server:** Direct JSON-RPC standard I/O via Python or `uvx`.
2. **Remote Cloud Server:** Hosted SSE / HTTP serverless worker at `https://forgeai-blc.pages.dev/mcp-server`.
3. **Registry Discovery (.well-known/mcp.json):** Standard endpoint manifest conforming to `$schema: https://modelcontextprotocol.io/schemas/mcp.json`.
4. **Smithery & Glama Directories:** Native manifest integration via `smithery.yaml`.

---

## 🛠️ Exposed Tools

1. **`forgeai_install_framework`**: Installs or updates the ForgeAI Framework into MetaTrader 5 MQL5 Include directories without user intervention.
2. **`forgeai_validate_fss`**: Validates a strategy specification JSON payload (FSS schema) for dimensional shape compatibility and layer validities.
3. **`forgeai_generate_ea`**: Generates clean, production-grade MQL5 Expert Advisor code from an FSS JSON spec.
4. **`forgeai_get_system_info`**: Returns framework version, capability profile, latency stats, supported layers/optimizers/losses/metrics, kernel block and champion/challenger semantics.
5. **`forgeai_inspect_architecture`**: Analyzes layer stacks for parameter counts, memory footprint, and FLOPs.
6. **`mql5_compile`**: Executes MetaEditor CLI (`metaeditor.exe /compile`) and parses compilation errors and warnings.
7. **`forgeai_inspect_model`**: Reads model weights (`.bin`) or metadata files (`.meta`) and returns header details.

---

## ⚙️ Setup Instructions

### 1. Claude Desktop Configuration
Add the following to your `claude_desktop_config.json`:

#### Option A: Local STDIO (Python)
```json
{
  "mcpServers": {
    "forgeai": {
      "command": "python",
      "args": [
        "C:/path/to/MQL5/Include/ForgeAI/tools/mcp/forgeai_mcp_server.py"
      ]
    }
  }
}
```

#### Option B: Portable Execution via `uvx`
```json
{
  "mcpServers": {
    "forgeai": {
      "command": "uvx",
      "args": ["forgeai-mcp-server"]
    }
  }
}
```

#### Option C: Remote HTTP / SSE Endpoint
```json
{
  "mcpServers": {
    "forgeai-remote": {
      "httpUrl": "https://forgeai-blc.pages.dev/mcp-server"
    }
  }
}
```

---

### 2. Cursor / Windsurf / VS Code Configuration
In **Settings ➔ Features ➔ MCP Servers**:

- **Name**: `ForgeAI`
- **Type**: `command`
- **Command**: `python C:/path/to/MQL5/Include/ForgeAI/tools/mcp/forgeai_mcp_server.py`

---

## 🧪 Testing the MCP Server

Run a quick JSON-RPC test over stdio:

```bash
python forgeai_mcp_server.py
```

Paste request:
```json
{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}
```

Confirm system info:
```json
{"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "forgeai_get_system_info", "arguments": {}}}
```

Expect `version: "0.9.0-rc1"`, `capabilities` containing `kernel`, `plugins`,
`diagnostics`, `identity` and `champion_v2`.

---

## 🔗 Contract with the library

This server is tooling: it describes the library accurately. When a class is renamed, added or
removed in `Include/ForgeAI/`, the lists in `handle_get_system_info()` and the
`fss` validation in `handle_validate_fss()` must be updated in the same change.

---

## Nombres de herramientas en Arcade.dev (verificado)

Probado con una sesión MCP real por stdio (protocolo `2025-06-18`) contra el wheel
`arcade-forgeai` 0.9.0rc1 instalado en un venv limpio, fuera del repositorio. `tools/list`
devolvió las siete herramientas siguientes. Arcade expone el prefijo `Forgeai_` y el nombre
de la función en CamelCase, así que los nombres cambian respecto al servidor local.

| Nombre en el servidor local (`tools/mcp`) | Nombre en Arcade (`tools/list`) |
| --- | --- |
| `forgeai_install_framework` | `Forgeai_ForgeaiInstallFramework` |
| `forgeai_validate_fss` | `Forgeai_ForgeaiValidateFss` |
| `forgeai_generate_ea` | `Forgeai_ForgeaiGenerateEa` |
| `forgeai_get_system_info` | `Forgeai_ForgeaiGetSystemInfo` |
| `forgeai_inspect_architecture` | `Forgeai_ForgeaiInspectArchitecture` |
| `forgeai_inspect_model` | `Forgeai_ForgeaiInspectModel` |
| `mql5_compile` | `Forgeai_Mql5Compile` |

Un cliente que use Arcade debe llamar a la columna derecha. Las llamadas con los nombres
locales devuelven `Unknown tool`. Con el mismo método se verificó
`Forgeai_ForgeaiGetSystemInfo` (resultado válido) y `Forgeai_ForgeaiInspectArchitecture`
(131 parámetros para una red 12→8→3). El prompt `forgeai_strategy_assistant` existe solo en
el servidor local; no se comprobó si el adaptador de Arcade lo expone.

## `forgeai_install_framework`: origen actual y riesgo

Estado actual (`handle_install_framework`): si no encuentra `ForgeAI.mqh` junto al script,
descarga `https://github.com/ikhode/forgeai/archive/refs/heads/main.zip` sin fijar revisión,
sin verificar hash y sin timeout. Después espera que el archivo tenga un directorio superior
llamado `forgeai-main`. Un wheel instalado siempre toma esa ruta, porque no contiene el árbol
del framework.

Riesgos:
1. **Revisión no fijada.** `main` cambia; el framework copiado puede no ser el de la versión
   del wheel, aunque la respuesta reporte `FORGEAI_FRAMEWORK_VERSION`.
2. **Sin verificación de integridad.** Lo que devuelve GitHub para `main` se copia a los
   directorios `Include` de MT5.
3. **Nombre de directorio fijo.** Con una descarga por etiqueta, el directorio superior no
   sería `forgeai-main`. Verificado: el archivo de la etiqueta `v0.9.0-rc1` tiene un único
   directorio superior, `forgeai-0.9.0-rc1/`, e incluye `ForgeAI.mqh`. Con la lógica actual,
   una descarga fijada fallaría.
4. **Sin timeout** en `urlretrieve`.

Propuesta (sin implementar todavía):
- Fijar la revisión con dos constantes: la etiqueta `v0.9.0-rc1` y su commit peeled
  `4a6131966d9f53b44d5ea4e8e113a205234a8628` (obtenido con `git ls-remote --tags`).
- Descargar el archivo del commit fijado, no de `main`.
- Verificar un manifiesto de SHA-256 por archivo generado en el release, en lugar de un hash
  del zip. El zip que genera GitHub al vuelo puede cambiar de formato con el tiempo; el hash
  del zip de la etiqueta observado en esta sesión fue
  `158ce1687bc33798ff9681b9aafa72f8dc85123cd094dfac502a1542cea5b32e`, pero no debe
  usarse como garantía estable.
- Resolver el directorio superior como la única entrada del archivo, no con el nombre fijo.
- Añadir timeout y rechazar miembros que salgan del directorio de destino.
- Agregar una comprobación en `tools/ci/check_version.py` que exija que la etiqueta fijada
  coincida con `FORGEAI_FRAMEWORK_VERSION`.
- El checkout local (`tools/mcp/../..`) sigue siendo la ruta de desarrollo y no cambia.
