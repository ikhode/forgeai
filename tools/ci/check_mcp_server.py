#!/usr/bin/env python3
"""MCP server contract gate (no MetaEditor needed).

Checks ``forgeai_install_framework`` and ``forgeai_generate_ea`` against the headers:

* every ``#include`` reachable from an installed ``ForgeAI.mqh`` exists;
* every layer constructor in a generated EA matches its header signature;
* every ``g_engine`` / ``g_model`` call exists in the class it is made on.

This is a signature check, not a compile.

Usage:
    python tools/ci/check_mcp_server.py

Exit codes: 0 = OK, 1 = at least one mismatch.
"""

import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVERS = ["tools/mcp/forgeai_mcp_server.py"]

# What a literal emitted by the generator may be passed to.
ARG_KINDS = [
    (r'"[^"]*"', {"string"}),
    (r"true|false", {"bool"}),
    (r"AF_(RELU|LRELU|SIGMOID|TANH|ELU|SELU|SWISH|LINEAR|SOFTMAX)", {"ENUM_ACTIVATION"}),
    (r"INIT_\w+", {"ENUM_INITIALIZER"}),
    (r"-?\d+", {"int", "double"}),
    (r"-?\d[\d.]*(e-?\d+)?", {"double"}),
]


def read(path):
    return path.read_text(encoding="utf-8-sig", errors="replace")


def load_server(rel):
    spec = importlib.util.spec_from_file_location("mcp_server_under_test", ROOT / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # The installer finds its sources relative to __file__; always use this checkout.
    module.__file__ = str(ROOT / SERVERS[0])
    return module


def check_install(server):
    with tempfile.TemporaryDirectory() as tmp:
        result = server.handle_install_framework(str(Path(tmp) / "MQL5"))
        if not result["success"]:
            return [f"install failed: {result['errors']}"]
        pending = [Path(result["installed_targets"][0]) / "ForgeAI.mqh"]
        seen, errors = set(), []
        while pending:
            header = pending.pop().resolve()
            if header in seen:
                continue
            seen.add(header)
            for inc in re.findall(r'(?m)^\s*#include\s+"([^"]+)"', read(header)):
                target = header.parent / inc
                if target.is_file():
                    pending.append(target)
                else:
                    errors.append(f"installed {header.name} includes missing {inc}")
        return errors


def constructors():
    """Class name -> list of (parameter type, has default)."""
    found = {}
    for header in sorted((ROOT / "layers").glob("*.mqh")):
        for name, params in re.findall(r"(?m)^\s+(C\w+)\(([^)]*)\)\s*:", read(header)):
            found[name] = [(p.split()[0], "=" in p) for p in params.split(",") if p.strip()]
    return found


def check_generated_ea(server):
    layer_props = json.loads(read(ROOT / "schemas/fss_schema.json"))["properties"]["model"]["properties"][
        "layers"]["items"]["properties"]
    layers = [{"type": t} for t in layer_props["type"]["enum"]]
    layers += [{"type": "CDenseLayer", "activation": a} for a in layer_props["activation"]["enum"]]
    result = server.handle_generate_ea({
        "name": "Check", "symbol": "EURUSD", "timeframe": "PERIOD_H1", "risk": {"lot_size": 0.01},
        "model": {"input_dim": 8, "layers": layers},
    })
    if not result["success"]:
        return [f"generate_ea failed: {result['errors']}"]

    errors = []
    signatures = constructors()
    calls = re.findall(r"g_model\.Add\(new (C\w+)\((.*)\)\);", result["code"])
    if len(calls) != len(layers):
        errors.append(f"{len(layers)} layers requested, {len(calls)} emitted")
    for name, raw in calls:
        params = signatures.get(name)
        args = [a.strip() for a in raw.split(",")]
        if params is None:
            errors.append(f"{name}: no such constructor in layers/")
        elif not sum(not default for _, default in params) <= len(args) <= len(params):
            errors.append(f"{name}({raw}): {len(args)} arguments, constructor takes {len(params)}")
        else:
            for arg, (ptype, _) in zip(args, params):
                accepted = next((kinds for rx, kinds in ARG_KINDS if re.fullmatch(rx, arg)), set())
                if ptype not in accepted:
                    errors.append(f"{name}({raw}): {arg} passed as {ptype}")

    for var, rel in (("g_engine", "inference/InferenceEngine.mqh"), ("g_model", "models/Sequential.mqh")):
        header = read(ROOT / rel)
        for method in sorted(set(re.findall(var + r"\.(\w+)\(", result["code"]))):
            if not re.search(r"(?m)^\s+(?:inline\s+|virtual\s+)?\w+\s+" + method + r"\(", header):
                errors.append(f"{var}.{method}() is not declared in {rel}")
    return errors


def main():
    failed = False
    for rel in SERVERS:
        server = load_server(rel)
        errors = check_install(server) + check_generated_ea(server)
        failed = failed or bool(errors)
        print(f"[{'FAIL' if errors else 'OK'}] {rel}")
        for error in errors:
            print(f"    {error}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
