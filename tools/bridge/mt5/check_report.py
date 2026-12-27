#!/usr/bin/env python3
"""Verifica el informe ForgeAI_Bridge_Report.txt de ForgeAI_BridgeEquivalence.mq5.

El informe (version forgeai-bridge-equivalence/2) tiene cabecera de tres lineas de
comentario, una linea de nombres de campo, un registro por caso (13 campos separados
por '|') y una linea final END|cases=N|pass=P|fail=F|malformed=M.

Un caso solo cuenta como aprobado si cumple TODO lo siguiente:
  * aparece exactamente una vez, y solo los casos de cases.txt del repositorio aparecen;
  * tipo, metodos invocados, filas y columnas coinciden con cases.txt;
  * ejecuto exactamente el numero de checks que exige su tipo (regresion 2 por fila,
    binario 3, multiclase K+1, solo etiquetas 1, carga negativa 1);
  * estado PASS (numerico, error <= tolerancia), PASS_LABELS o REJECT_OK;
  * el error maximo de la cabecera coincide con el manifiesto.
El informe completo exige END presente y como ultima linea, con conteos coherentes y
malformed=0. Cualquier otra cosa es NO APROBADO.

Uso:
    python tools/bridge/mt5/check_report.py RUTA/ForgeAI_Bridge_Report.txt
        [--fixtures DIR]          (repositorio: cases.txt y manifest.json de referencia)
        [--copied DIR]            (carpeta MQL5\\Files\\forgeai_bridge: comprueba SHA-256 de la copia)
        [--tol 1e-5]              (por defecto, la tolerancia del manifiesto)

Sale con codigo 1 si no aprueba. Valida el contenido del informe y la copia; NO sustituye
la compilacion ni la ejecucion del script en MetaTrader 5.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
VERSION = "forgeai-bridge-equivalence/2"
HEADER = ("case|kind|methods|rows|checks|max_abs_err|worst_row|worst_col|"
          "expected|observed|mismatches|status|detail")
FIELDS = HEADER.split("|")
NFIELDS = len(FIELDS)
END_RE = re.compile(r"^END\|cases=(\d+)\|pass=(\d+)\|fail=(\d+)\|malformed=(\d+)$")

METHODS = {
    "regression": "LoadText;NFeatures;NClasses;PredictRaw;PredictProba",
    "binary": "LoadText;NFeatures;NClasses;PredictProba;PredictRaw;PredictClass",
    "multiclass_prob": "LoadText;NFeatures;NClasses;PredictProba(x,out);PredictRaw;PredictClass",
    "multiclass_label": "LoadText;NFeatures;NClasses;PredictClass",
    "load_reject": "LoadText",
}
NUMERIC_KINDS = {"regression", "binary", "multiclass_prob"}
PASS_STATUS = {
    "regression": "PASS", "binary": "PASS", "multiclass_prob": "PASS",
    "multiclass_label": "PASS_LABELS", "load_reject": "REJECT_OK",
}


def expected_checks(kind, rows, k):
    return {
        "regression": 2 * rows,
        "binary": 3 * rows,
        "multiclass_prob": (k + 2) * rows,
        "multiclass_label": rows,
        "load_reject": 1,
    }[kind]


def expected_cols(kind, k):
    return {"regression": 1, "binary": 2, "multiclass_prob": k + 1, "multiclass_label": 1, "load_reject": 0}[kind]


def read_cases(fixtures):
    """Inventario de referencia: nombre -> dict(kind, rows, cols, k)."""
    fixtures = Path(fixtures)
    cases = {}
    for line in (fixtures / "cases.txt").read_bytes().decode("ascii").split("\n"):
        line = line.rstrip("\r")
        if not line:
            continue
        f = line.split("|")
        if len(f) != 10:
            raise ValueError(f"cases.txt: linea con {len(f)} campos: {line!r}")
        cases[f[0]] = {"kind": f[1], "k": int(f[4]), "rows": int(f[5]), "cols": int(f[6])}
    if not cases:
        raise ValueError("cases.txt vacio")
    return cases


def read_manifest_tol(fixtures):
    fixtures = Path(fixtures)
    return float(json.loads((fixtures / "manifest.json").read_text(encoding="utf-8"))["tolerance_abs_rel"])


def _decode(path):
    raw = Path(path).read_bytes()
    if raw.startswith(b"\xef\xbb\xbf"):
        raw = raw[3:]
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"informe no es UTF-8/ASCII valido: {exc}")


def verify_report(text, cases, tol_expected):
    """Devuelve (problemas, resumen). Lista vacia de problemas = aprobado."""
    problems = []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    lines = [ln.rstrip("\r") for ln in lines]

    if len(lines) < 5:
        return ["informe incompleto: demasiado corto"], {}
    if lines[0] != f"# {VERSION}":
        problems.append(f"version de informe distinta: {lines[0]!r}")
    if not lines[1].startswith("# tolerance="):
        problems.append("falta la linea de tolerancia")
    else:
        try:
            tol_rep = float(lines[1][len("# tolerance="):])
            if abs(tol_rep - tol_expected) > 1e-15:
                problems.append(f"tolerancia del informe {tol_rep:g} != manifiesto {tol_expected:g}")
        except ValueError:
            problems.append("tolerancia del informe no numerica")
    if not lines[2].startswith("# terminal_build="):
        problems.append("falta terminal_build")
    if lines[3] != HEADER:
        problems.append("cabecera de campos distinta de la esperada")

    end_lines = [i for i, ln in enumerate(lines) if ln.startswith("END|")]
    if not end_lines:
        problems.append("reporte incompleto: falta la linea END (el programa pudo terminar antes)")
        end_idx = None
    else:
        end_idx = end_lines[-1]
        if len(end_lines) > 1:
            problems.append("mas de una linea END")
        if end_idx != len(lines) - 1:
            problems.append("hay contenido despues de END")

    records = lines[4:end_idx] if end_idx is not None else lines[4:]
    seen = {}
    npass = nfail = 0
    for ln in records:
        if ln.startswith("#") or ln.startswith("END|"):
            problems.append(f"linea inesperada: {ln[:60]!r}")
            continue
        f = ln.split("|")
        if len(f) != NFIELDS:
            problems.append(f"registro malformado ({len(f)} campos): {ln[:60]!r}")
            continue
        rec = dict(zip(FIELDS, f))
        name = rec["case"]
        if name in seen:
            problems.append(f"{name}: caso duplicado en el informe")
            continue
        seen[name] = rec
        if name not in cases:
            problems.append(f"{name}: caso desconocido (no esta en cases.txt)")
            continue
        ref = cases[name]
        kind = ref["kind"]

        if rec["kind"] != kind:
            problems.append(f"{name}: tipo {rec['kind']!r} != {kind!r}")
        if rec["methods"] != METHODS.get(kind):
            problems.append(f"{name}: metodos {rec['methods']!r} no coinciden con {kind}")
        try:
            rows = int(rec["rows"])
            checks = int(rec["checks"])
            mism = int(rec["mismatches"])
            wr = int(rec["worst_row"])
            wc = int(rec["worst_col"])
        except ValueError:
            problems.append(f"{name}: campo entero malformado")
            continue
        if rows != ref["rows"]:
            problems.append(f"{name}: filas {rows} != {ref['rows']}")
        want = expected_checks(kind, ref["rows"], ref["k"])
        if checks != want:
            problems.append(f"{name}: checks {checks} != esperados {want}")
        if kind in NUMERIC_KINDS and ref["cols"] != expected_cols(kind, ref["k"]):
            problems.append(f"{name}: columnas de referencia {ref['cols']} inesperadas")

        err_txt = rec["max_abs_err"]
        status = rec["status"]
        if kind in NUMERIC_KINDS and status.startswith("PASS"):
            try:
                err = float(err_txt)
            except ValueError:
                err = None
            if err is None or err != err or err < 0:
                problems.append(f"{name}: error maximo no numerico: {err_txt!r}")
            elif err > tol_expected:
                problems.append(f"{name}: error maximo {err:.3e} > tolerancia {tol_expected:g}")
        if kind not in NUMERIC_KINDS and err_txt != "n/a":
            problems.append(f"{name}: error maximo informado para un caso sin comparacion numerica")

        if status == PASS_STATUS[kind]:
            if checks != want:
                problems.append(f"{name}: PASS con checks {checks} != {want}")
            if mism != 0:
                problems.append(f"{name}: PASS con {mism} fallos de clase/etiqueta")
            npass += 1
        else:
            nfail += 1
            problems.append(f"{name}: estado {status} (no aprobado)")

    missing = sorted(set(cases) - set(seen))
    for name in missing:
        problems.append(f"{name}: ausente en el informe (no ejecutado)")

    summary = {"expected": len(cases), "reported": len(seen), "pass": npass, "fail": nfail}
    if end_idx is not None:
        m = END_RE.match(lines[end_idx])
        if not m:
            problems.append(f"linea END malformada: {lines[end_idx]!r}")
        else:
            ncases, endpass, endfail, malformed = map(int, m.groups())
            if ncases != len(seen):
                problems.append(f"END cases={ncases} pero {len(seen)} registros")
            if endpass != npass:
                problems.append(f"END pass={endpass} pero {npass} aprobados")
            if endfail != nfail:
                problems.append(f"END fail={endfail} pero {nfail} no aprobados")
            if malformed != 0:
                problems.append(f"END malformed={malformed}: el harness descarto lineas de cases.txt")
            summary.update({"end_cases": ncases, "malformed": malformed})
    return problems, summary


def verify_copied(copied, fixtures):
    """SHA-256 de cada fichero de fixtures copiado a MQL5\\Files\\forgeai_bridge."""
    copied, fixtures = Path(copied), Path(fixtures)
    problems = []
    sums = (fixtures / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines()
    checked = 0
    for ln in sums:
        if not ln.strip():
            continue
        digest, name = ln.split("  ", 1)
        if name == "SHA256SUMS.txt":
            continue
        target = copied / name
        if not target.is_file():
            problems.append(f"copia: falta {name}")
            continue
        got = hashlib.sha256(target.read_bytes()).hexdigest()
        if got != digest:
            problems.append(f"copia: {name} distinto del repositorio")
        checked += 1
    cases_copy = copied / "cases.txt"
    if not cases_copy.is_file():
        problems.append("copia: falta cases.txt")
    elif cases_copy.read_bytes() != (fixtures / "cases.txt").read_bytes():
        problems.append("copia: cases.txt distinto del repositorio")
    return problems, checked


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report")
    ap.add_argument("--fixtures", default=str(HERE / "fixtures"))
    ap.add_argument("--copied", default=None)
    ap.add_argument("--tol", type=float, default=None)
    args = ap.parse_args(argv)

    fixtures = Path(args.fixtures)
    try:
        cases = read_cases(fixtures)
        tol = args.tol if args.tol is not None else read_manifest_tol(fixtures)
        text = _decode(args.report)
    except (OSError, ValueError, KeyError) as exc:
        print(f"NO APROBADO: {exc}")
        return 1

    problems, summary = verify_report(text, cases, tol)
    if args.copied:
        cp, checked = verify_copied(Path(args.copied), fixtures)
        problems += cp
        print(f"copia verificada: {checked} ficheros con SHA-256")

    print(f"casos esperados={len(cases)} informados={summary.get('reported', 0)} "
          f"aprobados={summary.get('pass', 0)} no_aprobados={summary.get('fail', 0)} "
          f"tolerancia={tol:g}")
    if problems:
        print("NO APROBADO:")
        for p in problems:
            print("  - " + p)
        return 1
    print("APROBADO segun el informe (verificar tambien AUDIT SUMMARY en MT5)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
