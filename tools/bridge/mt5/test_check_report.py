#!/usr/bin/env python3
"""Pruebas reproducibles del verificador y del contrato de fixtures.

ALCANCE: son pruebas de Python. Los informes sinteticos de aqui NO son resultados de
MetaTrader 5; sirven para comprobar que check_report.py rechaza lo que debe rechazar.
Lo que se verifica con estas pruebas:
  * check_report.py: aprueba un informe completo y rechaza cada defecto negativo.
  * fixtures/: cases.txt coincide con los ficheros reales (filas, columnas, features,
    n_classes frente a la cabecera exportada, casos negativos invalidos).
  * estatico: el .mq5 y el verificador usan las mismas cadenas (cabecera, version,
    metodos por tipo, formula de checks, END).

Ejecucion (desde la raiz del repositorio):
    python -m unittest discover -s tools/bridge/mt5 -p "test_check_report.py" -v
"""

import hashlib
import json
import math
import re
import tempfile
import unittest
from pathlib import Path

import check_report as cr

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"
MQ5 = HERE / "ForgeAI_BridgeEquivalence.mq5"
TOL = 1e-5


# ----------------------------------------------------------------------
# Informe sintetico que cumple todas las reglas (para mutarlo en las pruebas)
# ----------------------------------------------------------------------
def _cases():
    return cr.read_cases(FIX)


def synthetic_report(cases=None, *, tol_line="0.0000100000", end=None, crlf=True):
    cases = cases or _cases()
    rows = [
        f"# {cr.VERSION}",
        f"# tolerance={tol_line}",
        "# terminal_build=5000",
        cr.HEADER,
    ]
    n_pass = 0
    for name, ref in cases.items():
        kind, k, nrows = ref["kind"], ref["k"], ref["rows"]
        numeric = kind in cr.NUMERIC_KINDS
        status = cr.PASS_STATUS[kind]
        checks = cr.expected_checks(kind, nrows, k)
        err = "1.000000000000e-07" if numeric else "n/a"
        ex = "0.500000000000" if numeric else ("-1" if kind != "load_reject" else "n/a")
        ob = "0.500000000000" if numeric else ("-1" if kind != "load_reject" else "n/a")
        detail = "" if kind != "load_reject" else "LoadText: formato invalido o incompleto"
        rows.append("|".join([name, kind, cr.METHODS[kind], str(nrows), str(checks), err,
                              "-1", "-1", ex, ob, "0", status, detail]))
        n_pass += 1
    n = len(cases)
    rows.append(end or f"END|cases={n}|pass={n_pass}|fail=0|malformed=0")
    sep = "\r\n" if crlf else "\n"
    return sep.join(rows) + sep


def _mutate_record(text, name, fn):
    out = []
    for ln in text.split("\n"):
        if ln.startswith(name + "|"):
            ln = fn(ln.rstrip("\r").split("|"))
            out.append("|".join(ln) + "\r")
        else:
            out.append(ln)
    return "\n".join(out)


def _drop_record(text, name):
    return "\n".join(ln for ln in text.split("\n") if not ln.startswith(name + "|"))


def _verify(text, cases=None, tol=TOL):
    problems, _ = cr.verify_report(text, cases or _cases(), tol)
    return problems


def _has(problems, fragment):
    return any(fragment in p for p in problems)


class ReportAcceptance(unittest.TestCase):

    def test_complete_report_is_approved(self):
        self.assertEqual(_verify(synthetic_report()), [])

    def test_lf_line_endings_are_accepted(self):
        self.assertEqual(_verify(synthetic_report(crlf=False)), [])

    def test_main_returns_zero_on_approved_report(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.txt"
            p.write_text(synthetic_report(), encoding="ascii", newline="")
            self.assertEqual(cr.main([str(p), "--fixtures", str(FIX)]), 0)


class ReportRejection(unittest.TestCase):
    """Cada defecto debe producir al menos un problema concreto."""

    def test_missing_case_is_rejected(self):
        text = _drop_record(synthetic_report(), "xgb_softprob")
        self.assertTrue(_has(_verify(text), "xgb_softprob: ausente"))

    def test_duplicate_case_is_rejected(self):
        base = synthetic_report()
        line = next(ln for ln in base.split("\r\n") if ln.startswith("xgb_softprob|"))
        text = base.replace("END|", line + "\r\nEND|", 1)
        self.assertTrue(_has(_verify(text), "xgb_softprob: caso duplicado"))

    def test_unknown_case_is_rejected(self):
        base = synthetic_report()
        extra = "|".join(["ghost_case", "regression", cr.METHODS["regression"], "1", "2", "1e-07",
                          "-1", "-1", "0", "0", "0", "PASS", ""])
        text = base.replace("END|", extra + "\r\nEND|", 1)
        self.assertTrue(_has(_verify(text), "ghost_case: caso desconocido"))

    def test_record_with_wrong_field_count_is_malformed(self):
        text = _mutate_record(synthetic_report(), "lgb_binary", lambda f: f[:-1])
        self.assertTrue(_has(_verify(text), "registro malformado"))

    def test_record_with_extra_field_is_malformed(self):
        text = _mutate_record(synthetic_report(), "lgb_binary", lambda f: f + ["extra"])
        self.assertTrue(_has(_verify(text), "registro malformado"))

    def test_non_integer_checks_is_rejected(self):
        def fn(f):
            f[4] = "x"
            return f
        text = _mutate_record(synthetic_report(), "lgb_binary", fn)
        self.assertTrue(_has(_verify(text), "campo entero malformado"))

    def test_failed_status_is_rejected(self):
        text = _mutate_record(synthetic_report(), "xgb_binary_logistic",
                              lambda f: f[:11] + ["FAIL"] + f[12:])
        self.assertTrue(_has(_verify(text), "xgb_binary_logistic: estado FAIL"))

    def test_load_fail_on_valid_fixture_is_rejected(self):
        text = _mutate_record(synthetic_report(), "lgb_regression",
                              lambda f: f[:11] + ["LOAD_FAIL", "no se pudo abrir"])
        self.assertTrue(_has(_verify(text), "lgb_regression: estado LOAD_FAIL"))

    def test_checks_short_of_expected_is_rejected_even_with_pass(self):
        def fn(f):
            f[4] = str(int(f[4]) - 1)
            return f
        text = _mutate_record(synthetic_report(), "xgb_softprob", fn)
        problems = _verify(text)
        self.assertTrue(_has(problems, "xgb_softprob: checks"))
        self.assertTrue(_has(problems, "PASS con checks"))

    def test_error_above_tolerance_is_rejected(self):
        text = _mutate_record(synthetic_report(), "xgb_reg_squared_json",
                              lambda f: f[:5] + ["2.0e-03"] + f[6:])
        self.assertTrue(_has(_verify(text), "error maximo 2.000e-03 > tolerancia"))

    def test_numeric_pass_without_error_value_is_rejected(self):
        text = _mutate_record(synthetic_report(), "xgb_reg_squared_json",
                              lambda f: f[:5] + ["n/a"] + f[6:])
        self.assertTrue(_has(_verify(text), "error maximo no numerico"))

    def test_mismatch_under_pass_is_rejected(self):
        text = _mutate_record(synthetic_report(), "lgb_multiclass",
                              lambda f: f[:10] + ["2"] + f[11:])
        self.assertTrue(_has(_verify(text), "PASS con 2 fallos"))

    def test_label_case_with_numeric_error_is_rejected(self):
        text = _mutate_record(synthetic_report(), "xgb_softmax_labels",
                              lambda f: f[:5] + ["1e-07"] + f[6:])
        self.assertTrue(_has(_verify(text), "sin comparacion numerica"))

    def test_wrong_kind_is_rejected(self):
        text = _mutate_record(synthetic_report(), "lgb_binary",
                              lambda f: [f[0], "regression"] + f[2:])
        self.assertTrue(_has(_verify(text), "lgb_binary: tipo"))

    def test_wrong_methods_is_rejected(self):
        text = _mutate_record(synthetic_report(), "xgb_softmax_labels",
                              lambda f: [f[0], f[1], "LoadText;PredictProba"] + f[3:])
        self.assertTrue(_has(_verify(text), "metodos"))

    def test_multiclass_report_without_predictraw_is_rejected(self):
        # Informe antiguo: sin PredictRaw ni comparacion de margen.
        old_methods = "LoadText;NFeatures;NClasses;PredictProba(x,out);PredictClass"
        text = _mutate_record(synthetic_report(), "xgb_softprob",
                              lambda f: f[:2] + [old_methods] + f[3:])
        self.assertTrue(_has(_verify(text), "xgb_softprob: metodos"))

    def test_multiclass_report_with_round0_check_count_is_rejected(self):
        # Recuento antiguo (K+1)*filas: no incluye la comparacion del margen.
        def fn(f):
            f[4] = str((3 + 1) * int(f[3]))
            return f
        text = _mutate_record(synthetic_report(), "xgb_softprob", fn)
        problems = _verify(text)
        self.assertTrue(_has(problems, "xgb_softprob: checks"))
        self.assertTrue(_has(problems, "PASS con checks"))

    def test_margin_error_above_tolerance_is_rejected(self):
        # El margen (columna K) se reporta como error maximo; si supera la tolerancia, FALLA.
        text = _mutate_record(synthetic_report(), "xgb_softprob",
                              lambda f: f[:5] + ["3.5e-01"] + f[6:])
        self.assertTrue(_has(_verify(text), "xgb_softprob: error maximo 3.500e-01 > tolerancia"))

    def test_wrong_rows_is_rejected(self):
        text = _mutate_record(synthetic_report(), "xgb_reg_boundaries",
                              lambda f: f[:3] + ["300"] + f[4:])
        self.assertTrue(_has(_verify(text), "filas 300 != 405"))

    def test_tolerance_mismatch_with_manifest_is_rejected(self):
        self.assertTrue(_has(_verify(synthetic_report(tol_line="0.0010000000")), "tolerancia del informe"))

    def test_missing_end_line_is_rejected_as_incomplete(self):
        text = "\r\n".join(ln for ln in synthetic_report().split("\r\n") if not ln.startswith("END|")) + "\r\n"
        self.assertTrue(_has(_verify(text), "reporte incompleto"))

    def test_end_counts_must_match_records(self):
        text = synthetic_report(end="END|cases=13|pass=13|fail=0|malformed=0")
        self.assertTrue(_has(_verify(text), "END cases=13"))

    def test_end_malformed_must_be_zero(self):
        n = len(_cases())
        text = synthetic_report(end=f"END|cases={n}|pass={n}|fail=0|malformed=1")
        self.assertTrue(_has(_verify(text), "malformed=1"))

    def test_content_after_end_is_rejected(self):
        text = synthetic_report() + "xgb_extra|regression|x|1|1|1|1|1|1|1|1|PASS|\r\n"
        self.assertTrue(_has(_verify(text), "contenido despues de END"))

    def test_wrong_report_version_is_rejected(self):
        text = synthetic_report().replace(f"# {cr.VERSION}", "# forgeai-bridge-equivalence/1", 1)
        self.assertTrue(_has(_verify(text), "version de informe distinta"))

    def test_wrong_header_is_rejected(self):
        text = synthetic_report().replace(cr.HEADER, cr.HEADER.replace("detail", "note"), 1)
        self.assertTrue(_has(_verify(text), "cabecera de campos distinta"))

    def test_load_reject_accepted_is_rejected(self):
        text = _mutate_record(synthetic_report(), "neg_load_truncated",
                              lambda f: f[:11] + ["REJECT_FAIL", "aceptado"])
        self.assertTrue(_has(_verify(text), "neg_load_truncated: estado REJECT_FAIL"))

    def test_label_mismatch_is_rejected(self):
        text = _mutate_record(synthetic_report(), "xgb_softmax_labels",
                              lambda f: f[:10] + ["3"] + f[11:])
        self.assertTrue(_has(_verify(text), "PASS con 3 fallos"))

    def test_non_utf8_report_is_rejected_by_main(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "r.txt"
            p.write_bytes(b"\xff\xfe\x00garbage")
            self.assertEqual(cr.main([str(p), "--fixtures", str(FIX)]), 1)

    def test_empty_report_is_rejected(self):
        self.assertTrue(_has(_verify(""), "demasiado corto"))


class CopiedFixtures(unittest.TestCase):

    def _copy_all(self, dst):
        for p in FIX.iterdir():
            (dst / p.name).write_bytes(p.read_bytes())

    def test_exact_copy_is_accepted(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d)
            self._copy_all(dst)
            problems, checked = cr.verify_copied(dst, FIX)
            self.assertEqual(problems, [])
            self.assertGreater(checked, 40)

    def test_modified_copy_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d)
            self._copy_all(dst)
            (dst / "xgb_softprob.fgb.txt").write_bytes(b"tampered")
            problems, _ = cr.verify_copied(dst, FIX)
            self.assertTrue(_has(problems, "xgb_softprob.fgb.txt distinto"))

    def test_missing_copy_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d)
            self._copy_all(dst)
            (dst / "lgb_binary.in.csv").unlink()
            problems, _ = cr.verify_copied(dst, FIX)
            self.assertTrue(_has(problems, "falta lgb_binary.in.csv"))

    def test_crlf_converted_copy_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            dst = Path(d)
            self._copy_all(dst)
            raw = (dst / "lgb_regression.fgb.txt").read_bytes()
            (dst / "lgb_regression.fgb.txt").write_bytes(raw.replace(b"\r\n", b"\n"))
            problems, _ = cr.verify_copied(dst, FIX)
            self.assertTrue(_has(problems, "lgb_regression.fgb.txt distinto"))


# ----------------------------------------------------------------------
# Contrato de fixtures (ficheros reales del repositorio)
# ----------------------------------------------------------------------
def _fgb_header(path):
    hdr = {}
    trees_declared, trees_counted = [], []
    for ln in path.read_bytes().decode("ascii").split("\r\n"):
        if not ln or ln.startswith("#"):
            continue
        p = ln.split()
        if p[0] == "tree":
            trees_declared.append(int(p[2]))
            trees_counted.append(0)
        elif p[0] == "node":
            trees_counted[-1] += 1
        else:
            hdr[p[0]] = p[1]
    return hdr, trees_declared, trees_counted


class FixtureContract(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.cases = cr.read_cases(FIX)
        cls.manifest = json.loads((FIX / "manifest.json").read_text(encoding="utf-8"))

    def test_fourteen_cases_twelve_numeric_two_negative(self):
        self.assertEqual(len(self.cases), 14)
        kinds = [c["kind"] for c in self.cases.values()]
        self.assertEqual(kinds.count("load_reject"), 2)
        self.assertEqual(len(kinds) - kinds.count("load_reject"), 12)

    def test_manifest_matches_cases_txt(self):
        man = {r["name"]: r for r in self.manifest["cases"]}
        self.assertEqual(set(man), set(self.cases))
        for name, ref in self.cases.items():
            self.assertEqual(man[name]["kind"], ref["kind"], name)
            self.assertEqual(man[name]["rows"], ref["rows"], name)
            self.assertEqual(man[name]["n_classes"], ref["k"], name)

    def test_multiclass_label_case_declares_model_classes(self):
        # Regresion del defecto: n_classes salia 1 y NClasses() de MQL5 valia 3.
        ref = self.cases["xgb_softmax_labels"]
        self.assertEqual(ref["kind"], "multiclass_label")
        self.assertEqual(ref["k"], 3)
        self.assertEqual(ref["cols"], 1)
        hdr, _, _ = _fgb_header(FIX / "xgb_softmax_labels.fgb.txt")
        self.assertEqual(int(hdr["n_classes"]), 3)

    def test_numeric_fixtures_match_declared_shapes_and_headers(self):
        for name, ref in self.cases.items():
            if ref["kind"] == "load_reject":
                continue
            with self.subTest(case=name):
                hdr, dec, cnt = _fgb_header(FIX / f"{name}.fgb.txt")
                self.assertEqual(int(hdr["n_features"]), 4)
                self.assertEqual(int(hdr["n_classes"]), ref["k"])
                self.assertEqual(int(hdr["n_trees"]), len(dec))
                self.assertEqual(dec, cnt)
                if ref["kind"] == "regression":
                    self.assertEqual(int(hdr["objective"]), 0)
                elif ref["kind"] == "binary":
                    self.assertEqual(int(hdr["objective"]), 1)
                else:
                    self.assertEqual(int(hdr["objective"]), 2)
                    self.assertEqual(len(dec) % ref["k"], 0)

                in_rows = (FIX / f"{name}.in.csv").read_text(encoding="ascii").splitlines()
                exp_rows = (FIX / f"{name}.exp.csv").read_text(encoding="ascii").splitlines()
                self.assertEqual(len(in_rows), ref["rows"])
                self.assertEqual(len(exp_rows), ref["rows"])
                for ln in in_rows:
                    vals = [float(v) for v in ln.split(",")]
                    self.assertEqual(len(vals), 4)
                    self.assertTrue(all(math.isfinite(v) for v in vals))
                for ln in exp_rows:
                    self.assertEqual(len(ln.split(",")), ref["cols"])

    def test_negative_fixtures_are_structurally_invalid(self):
        for name in ("neg_load_truncated", "neg_load_ntrees"):
            with self.subTest(case=name):
                hdr, dec, cnt = _fgb_header(FIX / f"{name}.fgb.txt")
                valid = int(hdr["n_trees"]) == len(dec) and dec == cnt
                self.assertFalse(valid)

    def test_sha256sums_cover_every_generated_file(self):
        listed = {}
        for ln in (FIX / "SHA256SUMS.txt").read_text(encoding="ascii").splitlines():
            digest, name = ln.split("  ", 1)
            listed[name] = digest
        on_disk = {p.name for p in FIX.iterdir() if p.is_file()} - {"SHA256SUMS.txt", ".gitattributes"}
        self.assertEqual(set(listed), on_disk)
        for name, digest in listed.items():
            self.assertEqual(hashlib.sha256((FIX / name).read_bytes()).hexdigest(), digest, name)


# ----------------------------------------------------------------------
# Coherencia estatica entre el harness MQL5 y el verificador
# ----------------------------------------------------------------------
class HarnessVerifierContract(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.src = MQ5.read_text(encoding="utf-8")

    def _define(self, name):
        m = re.search(r'#define\s+' + name + r'\s+"([^"]*)"', self.src)
        self.assertIsNotNone(m, name)
        return m.group(1)

    def test_report_version_and_header_match(self):
        self.assertEqual(self._define("REPORT_VERSION"), cr.VERSION)
        self.assertEqual(self._define("REPORT_HEADER"), cr.HEADER)

    def test_methods_strings_match_verifier(self):
        found = dict(re.findall(r'if\(kind == "(\w+)"\)\s+return "([^"]+)";', self.src))
        for kind, methods in cr.METHODS.items():
            self.assertEqual(found.get(kind), methods, kind)

    def test_expected_checks_formulas_match_verifier(self):
        self.assertIn("return 2 * rows;", self.src)
        self.assertIn("return 3 * rows;", self.src)
        self.assertIn("return (long)(K + 2) * rows;", self.src)
        self.assertIn('if(kind == "multiclass_label") return rows;', self.src)
        self.assertIn('if(kind == "load_reject")      return 1;', self.src)
        for kind in ("regression", "binary", "multiclass_label", "load_reject"):
            self.assertIn(kind, cr.METHODS)

    def test_end_line_format_matches_verifier(self):
        for fragment in ('"END|cases="', '"|pass="', '"|fail="', '"|malformed="'):
            self.assertIn(fragment, self.src)
        self.assertIsNotNone(cr.END_RE.match("END|cases=14|pass=14|fail=0|malformed=0"))

    def test_harness_writes_thirteen_fields(self):
        self.assertEqual(len(cr.HEADER.split("|")), 13)


if __name__ == "__main__":
    unittest.main()
