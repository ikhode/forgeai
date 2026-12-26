#!/usr/bin/env python3
"""FSS resource gate: forgeai://fss/schema must serve the real FSS schema.

Checks, in a scratch directory outside the repository:

1. The arcade-forgeai wheel contains fss_schema.json next to forgeai_mcp_server.py,
   and the packaged schema is byte-identical to schemas/fss_schema.json.
2. A clean venv with that wheel installed returns the schema when the resource is
   read from an empty working directory (python -I, no repo on sys.path).
3. A checkout run returns the same schema.
4. If the schema is missing, the resource returns a JSON-RPC error and never falls
   back to system information.

Usage:
    python tools/ci/check_fss_resource.py

Exit codes: 0 = OK, 1 = a check failed. Needs network access to PyPI for the
wheel's dependencies (arcade-mcp-server) on the first run.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "schemas" / "fss_schema.json"
HANDLER = ROOT / "tools" / "mcp" / "forgeai_mcp_server.py"
ADAPTER_DIR = ROOT / "arcade_forgeai"

# python -I ignores PYTHONPATH and the script directory, so the module directory is
# passed explicitly (None means: rely on the installed package only).
READ_SNIPPET = (
    "import json, sys\n"
    "module_dir = {module_dir!r}\n"
    "if module_dir:\n"
    "    sys.path.insert(0, module_dir)\n"
    "import forgeai_mcp_server as m\n"
    "resp = m.process_request({{'jsonrpc': '2.0', 'id': 1, 'method': 'resources/read',"
    " 'params': {{'uri': 'forgeai://fss/schema'}}}})\n"
    "print(json.dumps(resp))\n"
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def run(cmd, cwd):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)


def read_resource(python, cwd, module_dir=None):
    snippet = READ_SNIPPET.format(module_dir=str(module_dir) if module_dir is not None else None)
    proc = subprocess.run(
        [str(python), "-I", "-c", snippet],
        cwd=cwd, capture_output=True, text=True, check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"resource read crashed:\n{proc.stderr}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main():
    errors = []
    expected_bytes = SCHEMA.read_bytes()
    expected = json.loads(expected_bytes)

    with tempfile.TemporaryDirectory(prefix="forgeai_fss_") as tmp_name:
        tmp = Path(tmp_name)
        dist = tmp / "dist"
        venv = tmp / "venv"
        empty = tmp / "empty_cwd"
        bare = tmp / "bare"
        empty.mkdir()
        bare.mkdir()

        build = run([sys.executable, "-m", "pip", "wheel", str(ADAPTER_DIR),
                     "--no-deps", "-w", str(dist)], cwd=tmp)
        if build.returncode != 0:
            print(build.stdout, build.stderr)
            print("FAIL: wheel build failed")
            return 1
        wheels = sorted(dist.glob("arcade_forgeai-*.whl"))
        if len(wheels) != 1:
            print("FAIL: expected exactly one wheel, found", wheels)
            return 1
        wheel = wheels[0]

        # 1. Wheel contents.
        with zipfile.ZipFile(wheel) as zf:
            names = zf.namelist()
            for required in ("forgeai_mcp_server.py", "fss_schema.json", "server.py"):
                if required not in names:
                    errors.append(f"wheel is missing {required}")
            if "fss_schema.json" in names:
                if sha256(zf.read("fss_schema.json")) != sha256(expected_bytes):
                    errors.append("packaged fss_schema.json differs from schemas/fss_schema.json")
            if "forgeai_mcp_server.py" in names:
                if sha256(zf.read("forgeai_mcp_server.py")) != sha256(HANDLER.read_bytes()):
                    errors.append("packaged forgeai_mcp_server.py differs from tools/mcp")

        # 2. Clean install, run outside the repository.
        mk = run([sys.executable, "-m", "venv", str(venv)], cwd=tmp)
        if mk.returncode != 0:
            print(mk.stderr)
            print("FAIL: venv creation failed")
            return 1
        py = venv / ("Scripts" if sys.platform == "win32" else "bin") / "python"
        inst = run([str(py), "-m", "pip", "install", "--quiet", str(wheel)], cwd=tmp)
        if inst.returncode != 0:
            print(inst.stdout, inst.stderr)
            print("FAIL: wheel install failed")
            return 1

        installed = run([str(py), "-I", "-c",
                         "import forgeai_mcp_server, os; print(os.path.dirname(forgeai_mcp_server.__file__))"],
                        cwd=empty)
        site_dir = Path(installed.stdout.strip())
        if ROOT in site_dir.parents or site_dir == ROOT:
            errors.append("installed module resolved inside the repository")

        resp = read_resource(py, empty)
        if "error" in resp:
            errors.append(f"installed resource returned error: {resp['error']}")
        else:
            text = resp["result"]["contents"][0]["text"]
            if json.loads(text) != expected:
                errors.append("installed resource does not equal schemas/fss_schema.json")
            if "supported_layers" in text:
                errors.append("installed resource returned system info instead of the schema")

        # 3. Repository checkout.
        resp_repo = read_resource(Path(sys.executable), ROOT / "tools" / "mcp", module_dir=ROOT / "tools" / "mcp")
        if "error" in resp_repo:
            errors.append(f"checkout resource returned error: {resp_repo['error']}")
        elif json.loads(resp_repo["result"]["contents"][0]["text"]) != expected:
            errors.append("checkout resource does not equal schemas/fss_schema.json")

        # 4. Schema missing: explicit error, no fallback to system info.
        (bare / "forgeai_mcp_server.py").write_bytes(HANDLER.read_bytes())
        resp_bare = read_resource(Path(sys.executable), bare, module_dir=bare)
        if "error" not in resp_bare:
            errors.append("resource without a bundled schema did not return an error")
        elif "supported_layers" in json.dumps(resp_bare):
            errors.append("resource without a bundled schema fell back to system info")
        else:
            print("OK missing-schema path:", resp_bare["error"]["message"])

    if errors:
        for e in errors:
            print("FAIL:", e)
        return 1
    print("OK: forgeai://fss/schema serves the FSS schema from the wheel and from the checkout.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
