#!/usr/bin/env python3
"""Verifica el informe ForgeAI_Bridge_Report.txt producido por ForgeAI_BridgeEquivalence.mq5.

Reglas (un caso solo cuenta como aprobado si cumple todas):
  * aparece en el informe y en cases.txt;
  * estado PASS, PASS_LABELS o PASS_PROB_PENDING_REVIEW;
  * error maximo <= tolerancia (los casos de solo etiquetas no tienen error numerico);
  * numero de filas del informe igual al de cases.txt;
  * cualquier caso ausente, LOAD_FAIL, DIM_FAIL, INPUT_FAIL o REF_FAIL es FAIL.

Uso:
    python tools/bridge/mt5/check_report.py RUTA/ForgeAI_Bridge_Report.txt [--fixtures DIR] [--tol 1e-5]

Sale con codigo 1 si algun caso no esta aprobado. Lo que este script valida es el
contenido del informe; no sustituye la ejecucion en MetaTrader 5.
"""

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PASS_STATES = {"PASS", "PASS_LABELS", "PASS_PROB_PENDING_REVIEW"}
LABEL_KINDS = {"multiclass_label"}


def read_cases(path):
    cases = {}
    for line in Path(path).read_text(encoding="ascii").splitlines():
        if not line.strip():
            continue
        f = line.split("|")
        cases[f[0]] = {"kind": f[1], "rows": int(f[5])}
    return cases


def read_report(path):
    rows = {}
    lines = Path(path).read_text(encoding="ascii").splitlines()
    for line in lines[1:]:  # cabecera
        line = line.strip()
        if not line:
            continue
        name, kind, nrows, err, mism, status = line.split("|")
        rows[name] = {"kind": kind, "rows": int(nrows), "err": err, "mism": int(mism), "status": status}
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report")
    ap.add_argument("--fixtures", default=str(HERE / "fixtures"))
    ap.add_argument("--tol", type=float, default=1e-5)
    args = ap.parse_args(argv)

    cases = read_cases(Path(args.fixtures) / "cases.txt")
    report = read_report(args.report)

    failures = []
    max_err = 0.0
    for name, meta in cases.items():
        rep = report.get(name)
        if rep is None:
            failures.append(f"{name}: ausente en el informe (no ejecutado)")
            continue
        if rep["status"] not in PASS_STATES:
            failures.append(f"{name}: estado {rep['status']}")
            continue
        if rep["rows"] != meta["rows"]:
            failures.append(f"{name}: filas {rep['rows']} != {meta['rows']}")
        if meta["kind"] in LABEL_KINDS:
            if rep["mism"] != 0:
                failures.append(f"{name}: {rep['mism']} etiquetas distintas")
            continue
        err = float(rep["err"])
        max_err = max(max_err, err)
        if err > args.tol:
            failures.append(f"{name}: error maximo {err:.3e} > {args.tol:g}")
        if rep["mism"] != 0:
            failures.append(f"{name}: {rep['mism']} clases distintas")

    extra = sorted(set(report) - set(cases))
    for name in extra:
        failures.append(f"{name}: en el informe pero no en cases.txt")

    print(f"casos esperados={len(cases)} informados={len(report)} "
          f"error_max_numerico={max_err:.3e} tolerancia={args.tol:g}")
    if failures:
        print("NO APROBADO:")
        for f in failures:
            print("  - " + f)
        return 1
    print("APROBADO segun el informe (verificar tambien AUDIT SUMMARY en MT5)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
