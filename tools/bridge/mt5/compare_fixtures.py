#!/usr/bin/env python3
"""Compara un conjunto de fixtures regenerado con el conjunto versionado.

Modos:
  --mode strict      (Python 3.13 / xgboost 3.5.0, el conjunto de referencia)
                     Exige el mismo inventario de ficheros y el mismo SHA-256 en cada uno.
                     Ignora fixtures/.gitattributes, que no genera gen_fixtures.py.
  --mode cases-only  (Python 3.10 / xgboost 3.2.0)
                     NO exige identidad de ficheros: los modelos XGBoost 3.2.0 difieren de 3.5.0.
                     Exige los mismos nombres de caso y que cada autocomprobacion de
                     gen_fixtures.py (exportador frente al oraculo real de esa version)
                     este dentro de la tolerancia.

Uso:
    python tools/bridge/mt5/compare_fixtures.py --generated RUTA [--versioned DIR] --mode strict

Sale con codigo 1 ante cualquier diferencia. Esto valida el exportador y la reproducibilidad;
no sustituye la ejecucion del script MQL5 en MetaTrader 5.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
IGNORED_IN_VERSIONED = {".gitattributes"}


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _inventory(directory, ignored=frozenset()):
    return {p.name: _sha256(p) for p in directory.iterdir() if p.is_file() and p.name not in ignored}


def compare_strict(generated, versioned):
    gen = _inventory(generated)
    ver = _inventory(versioned, IGNORED_IN_VERSIONED)
    problems = []
    only_gen = sorted(set(gen) - set(ver))
    only_ver = sorted(set(ver) - set(gen))
    for name in only_gen:
        problems.append(f"solo generado: {name}")
    for name in only_ver:
        problems.append(f"solo versionado: {name}")
    for name in sorted(set(gen) & set(ver)):
        if gen[name] != ver[name]:
            problems.append(f"hash distinto: {name}")
    print(f"strict: {len(gen)} generados, {len(ver)} versionados, {len(problems)} diferencias")
    return problems


def _case_names(directory):
    names = []
    for line in (directory / "cases.txt").read_text(encoding="ascii").splitlines():
        if line.strip():
            names.append(line.split("|")[0])
    return names


def compare_cases_only(generated, versioned):
    problems = []
    gen_names = _case_names(generated)
    ver_names = _case_names(versioned)
    if gen_names != ver_names:
        problems.append(f"casos distintos: generados={gen_names} versionados={ver_names}")

    manifest = json.loads((generated / "manifest.json").read_text(encoding="utf-8"))
    tol = float(manifest["tolerance_abs_rel"])
    worst = 0.0
    for rec in manifest["cases"]:
        err = float(rec["self_check_max_abs_error"])
        worst = max(worst, err)
        if err > tol:
            problems.append(f"{rec['name']}: autocomprobacion {err:.3e} > {tol:g}")
        if rec["kind"] != "load_reject" and rec["rows"] <= 0:
            problems.append(f"{rec['name']}: sin filas")
    print(f"cases-only: {len(gen_names)} casos generados, error maximo {worst:.3e}, tolerancia {tol:g}")
    print(f"xgboost generado={manifest['versions']['xgboost']} "
          f"versionado={json.loads((versioned / 'manifest.json').read_text(encoding='utf-8'))['versions']['xgboost']}")
    return problems


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--generated", required=True)
    ap.add_argument("--versioned", default=str(HERE / "fixtures"))
    ap.add_argument("--mode", choices=["strict", "cases-only"], required=True)
    args = ap.parse_args(argv)

    generated, versioned = Path(args.generated), Path(args.versioned)
    if args.mode == "strict":
        problems = compare_strict(generated, versioned)
    else:
        problems = compare_cases_only(generated, versioned)

    if problems:
        print("NO COINCIDE:")
        for p in problems:
            print("  - " + p)
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
