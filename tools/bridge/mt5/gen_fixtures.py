#!/usr/bin/env python3
"""Genera fixtures reproducibles para la prueba de equivalencia MQL5 del puente.

Para cada caso:
  * entrena un modelo real (XGBoost 3.x o LightGBM 4.x) con semilla fija y un hilo;
  * lo guarda en formato nativo (.json / .ubj / .txt) y lo recarga desde disco;
  * lo exporta con forgeai_xgboost_bridge.py a <caso>.fgb.txt;
  * escribe las entradas <caso>.in.csv (finitas, longitud exacta, float32-representables
    para XGBoost) y las referencias <caso>.exp.csv calculadas por la libreria real.

Antes de escribir nada comprueba, con el evaluador de referencia de Python, que el
fichero exportado reproduce al oraculo real. Eso valida el exportador; NO valida el
consumidor MQL5, que solo se valida ejecutando tools/bridge/mt5/ForgeAI_BridgeEquivalence.mq5
en MetaTrader 5.

Uso (desde la raiz del repositorio):
    python tools/bridge/mt5/gen_fixtures.py            # escribe tools/bridge/mt5/fixtures/
    python tools/bridge/mt5/gen_fixtures.py --out DIR

Salida: cases.txt (lo lee el script MQL5), manifest.json (versiones, semilla, hashes),
SHA256SUMS.txt (para verificar la copia a MQL5\\Files).
"""

import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BRIDGE_DIR = HERE.parent

SEED = 20261227
N_ROWS = 300
N_FEAT = 4
ROUNDS = 5
TOL = 1e-5
SELF_CHECK_TOL = 1e-5


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


BRIDGE = _load("forgeai_xgboost_bridge", BRIDGE_DIR / "forgeai_xgboost_bridge.py")
REF = _load("bridge_test_reference", BRIDGE_DIR / "test_xgboost_bridge.py")

import xgboost as xgb  # noqa: E402
import lightgbm as lgb  # noqa: E402


def make_data():
    rng = np.random.default_rng(SEED)
    X = rng.normal(size=(N_ROWS, N_FEAT)).astype(np.float32)
    lin = X[:, 0] * 1.2 - X[:, 1] * 0.7 + 0.3
    y_bin = (lin + rng.normal(scale=0.5, size=N_ROWS) > 0).astype(np.float32)
    y_reg = (lin * 2 + rng.normal(scale=0.2, size=N_ROWS)).astype(np.float32)
    y_mc = np.digitize(lin, [-0.5, 0.5]).astype(np.float32)
    return X, y_bin, y_reg, y_mc


def xgb_boundary_rows(booster, X):
    """Filas con la feature de cada split puesta en cond, nextafter(cond-) y nextafter(cond+)."""
    doc = json.loads(booster.save_raw("json").decode("utf-8"))
    rows = []
    for tree in doc["learner"]["gradient_booster"]["model"]["trees"]:
        for f, c, lc in zip(tree["split_indices"], tree["split_conditions"], tree["left_children"]):
            if lc < 0:
                continue
            c32 = np.float32(c)
            for v in (c32, np.nextafter(c32, np.float32(-np.inf)), np.nextafter(c32, np.float32(np.inf))):
                row = X[len(rows) % N_ROWS].copy()
                row[int(f)] = v
                rows.append(row)
    return np.array(rows, dtype=np.float32)


def lgb_boundary_rows(booster, X):
    """Igual que el caso XGBoost, con umbrales double de LightGBM (regla x <= thr -> izquierda)."""
    pts = []

    def walk(node):
        if "split_feature" in node:
            if node.get("decision_type") == "<=":
                thr = float(node["threshold"])
                f = int(node["split_feature"])
                for v in (thr, float(np.nextafter(thr, -np.inf)), float(np.nextafter(thr, np.inf))):
                    pts.append((f, v))
            walk(node["left_child"])
            walk(node["right_child"])

    for tree in booster.dump_model()["tree_info"]:
        walk(tree["tree_structure"])
    rows = []
    for f, v in pts:
        row = X[len(rows) % N_ROWS].astype(np.float64).copy()
        row[f] = v
        rows.append(row)
    return np.array(rows, dtype=np.float64)


def _write_rows(path, rows):
    with open(path, "w", encoding="ascii", newline="\n") as fh:
        for r in rows:
            fh.write(",".join(repr(float(v)) for v in np.atleast_1d(r)) + "\n")


def _export(model_path, out_path, extra):
    with contextlib.redirect_stdout(io.StringIO()):
        BRIDGE.main(["--model", str(model_path), "--out", str(out_path), *extra])


def _expected(family, kind, booster, X_eval):
    """Referencia de la libreria real. Devuelve matriz (filas x columnas)."""
    if family == "xgb":
        dm = xgb.DMatrix(X_eval)
        if kind == "regression":
            cols = [booster.predict(dm, output_margin=True)]
        elif kind == "binary":
            cols = [booster.predict(dm), booster.predict(dm, output_margin=True)]
        elif kind == "multiclass_prob":
            # K probabilidades + margen de la clase 0 (todas las rondas) del modelo original
            cols = [booster.predict(dm), booster.predict(dm, output_margin=True)[:, :1]]
        else:  # multiclass_label (softmax): solo etiqueta
            cols = [booster.predict(dm)]
    else:
        if kind == "regression":
            cols = [booster.predict(X_eval)]
        elif kind == "binary":
            cols = [booster.predict(X_eval), booster.predict(X_eval, raw_score=True)]
        elif kind == "multiclass_prob":
            cols = [booster.predict(X_eval), booster.predict(X_eval, raw_score=True)[:, :1]]
        else:
            cols = [booster.predict(X_eval)]
    return np.hstack([np.asarray(c, dtype=np.float64).reshape(len(X_eval), -1) for c in cols])


def _reference_columns(kind, pred, margin):
    """Columnas del evaluador de referencia con la misma forma que _expected()."""
    n = len(pred)
    if kind == "regression":
        return np.asarray(pred, dtype=np.float64).reshape(n, 1)
    if kind == "binary":
        return np.column_stack([np.asarray(pred, dtype=np.float64).reshape(n),
                                np.asarray(margin, dtype=np.float64).reshape(n)])
    if kind == "multiclass_label":
        return np.asarray(pred).argmax(axis=1).reshape(n, 1).astype(np.float64)
    # probabilidades K + margen de la clase 0 del evaluador de referencia (suma todas las rondas)
    probs = np.asarray(pred, dtype=np.float64).reshape(n, -1)
    m0 = np.asarray(margin, dtype=np.float64).reshape(n, -1)[:, :1]
    return np.hstack([probs, m0])


def build_case(out, spec, data):
    X, y_bin, y_reg, y_mc = data
    name, family, kind, ext, params, label_key, boundary = spec
    labels = {"bin": y_bin, "reg": y_reg, "mc": y_mc}[label_key]

    # --- entrenar y guardar el nativo; recargar para que referencia y export coincidan
    model_path = out / f"{name}.model{ext}"
    if family == "xgb":
        p = {"max_depth": 3, "eta": 0.3, "tree_method": "hist", "seed": 0, "nthread": 1}
        p.update(params)
        dtrain = xgb.DMatrix(X, label=labels)
        trained = xgb.train(p, dtrain, num_boost_round=ROUNDS)
        trained.save_model(model_path)
        booster = xgb.Booster(model_file=str(model_path))
        X_eval = X.astype(np.float32)
        if boundary:
            X_eval = np.vstack([X_eval, xgb_boundary_rows(booster, X)])
        X_eval = X_eval.astype(np.float32)
        extra = []
        # Los XGBoost aqui usan entradas finitas; no hay NaN porque no hay default_left.
    else:
        p = {"verbose": -1, "num_leaves": 8, "seed": 0, "num_threads": 1, "deterministic": True,
             "min_data_in_leaf": 5}
        p.update(params)
        trained = lgb.train(p, lgb.Dataset(X.astype(np.float64), label=labels), num_boost_round=ROUNDS)
        trained.save_model(str(model_path))
        booster = lgb.Booster(model_file=str(model_path))
        X_eval = X.astype(np.float64)
        if boundary:
            X_eval = np.vstack([X_eval, lgb_boundary_rows(booster, X)])
        extra = ["--format", "lightgbm", "--finite-inputs-only"]

    if not np.isfinite(X_eval).all():
        raise SystemExit(f"{name}: las entradas deben ser finitas")

    # --- exportar con el puente
    fgb = out / f"{name}.fgb.txt"
    _export(model_path, fgb, extra)

    # --- referencias de la libreria real
    expv = _expected(family, kind, booster, X_eval)

    # --- autocomprobacion del exportador con el evaluador de referencia de Python
    pred, margin = REF.evaluate(fgb, X_eval)
    ref_cols = _reference_columns(kind, pred, margin)
    if kind == "multiclass_label":
        mismatches = int(np.sum(ref_cols.reshape(-1) != expv.reshape(-1)))
        self_err = float(mismatches)
        if mismatches:
            raise SystemExit(f"{name}: {mismatches} etiquetas no coinciden con XGBoost")
    else:
        self_err = float(np.max(np.abs(ref_cols - expv)))
        if not np.allclose(ref_cols, expv, rtol=SELF_CHECK_TOL, atol=SELF_CHECK_TOL):
            raise SystemExit(f"{name}: autocomprobacion fallida, error maximo {self_err:.3g}")

    in_csv = out / f"{name}.in.csv"
    exp_csv = out / f"{name}.exp.csv"
    _write_rows(in_csv, X_eval)
    _write_rows(exp_csv, expv)

    # K del modelo (num_class), no la anchura de la referencia: el label-only tiene 1 columna.
    k_model = int(params["num_class"]) if "num_class" in params else 1
    header_k = int(REF.read_fgb(fgb)[0]["n_classes"])
    if header_k != k_model:
        raise SystemExit(f"{name}: n_classes de la cabecera {header_k} != modelo {k_model}")

    return {
        "name": name, "family": family, "kind": kind, "objective_key": params.get("objective", ""),
        "model": model_path.name, "fgb": fgb.name, "inputs": in_csv.name, "expect": exp_csv.name,
        "n_features": N_FEAT, "n_classes": k_model,
        "rows": int(X_eval.shape[0]), "cols": int(expv.shape[1]), "boundary_rows": bool(boundary),
        "self_check_max_abs_error": self_err,
    }


CASES = [
    # name, family, kind, native ext, params, label set, boundary rows
    ("xgb_reg_squared_json", "xgb", "regression", ".json",
     {"objective": "reg:squarederror", "base_score": 2.5}, "reg", False),
    ("xgb_reg_squared_ubj", "xgb", "regression", ".ubj",
     {"objective": "reg:squarederror", "base_score": -3.0}, "reg", False),
    ("xgb_reg_boundaries", "xgb", "regression", ".json",
     {"objective": "reg:squarederror", "base_score": 1.0}, "reg", True),
    ("xgb_binary_logistic", "xgb", "binary", ".json",
     {"objective": "binary:logistic", "base_score": 0.3}, "bin", False),
    ("xgb_binary_boundaries", "xgb", "binary", ".json",
     {"objective": "binary:logistic", "base_score": 0.4}, "bin", True),
    ("xgb_softprob", "xgb", "multiclass_prob", ".json",
     {"objective": "multi:softprob", "num_class": 3, "base_score": 0.5}, "mc", False),
    ("xgb_softprob_boundaries", "xgb", "multiclass_prob", ".json",
     {"objective": "multi:softprob", "num_class": 3, "base_score": 0.5}, "mc", True),
    ("xgb_softmax_labels", "xgb", "multiclass_label", ".json",
     {"objective": "multi:softmax", "num_class": 3, "base_score": 0.5}, "mc", False),
    ("lgb_regression", "lgb", "regression", ".txt",
     {"objective": "regression"}, "reg", False),
    ("lgb_regression_boundaries", "lgb", "regression", ".txt",
     {"objective": "regression"}, "reg", True),
    ("lgb_binary", "lgb", "binary", ".txt",
     {"objective": "binary"}, "bin", False),
    ("lgb_multiclass", "lgb", "multiclass_prob", ".txt",
     {"objective": "multiclass", "num_class": 3}, "mc", False),
]


def _structurally_valid(path):
    """True si la cabecera n_trees y cada bloque 'tree t n' coinciden con los nodos presentes."""
    lines = [ln for ln in Path(path).read_bytes().decode("ascii").split("\r\n") if ln]
    hdr = {}
    declared, counted, trees_seen = [], [], []
    for ln in lines:
        p = ln.split()
        if p[0] == "tree":
            declared.append(int(p[2]))
            counted.append(0)
        elif p[0] == "node":
            counted[-1] += 1
        elif p[0] != "#" and not ln.startswith("#"):
            hdr[p[0]] = p[1]
    n_trees = int(hdr["n_trees"])
    return n_trees == len(declared) and declared == counted


def build_negative_cases(out):
    """Ficheros que LoadText debe RECHAZAR. Se derivan de un export real y se verifica
    su invalidez estructural antes de escribirlos."""
    src = out / "xgb_reg_squared_json.fgb.txt"
    lines = [ln for ln in src.read_bytes().decode("ascii").split("\r\n") if ln]
    last_node = max(i for i, ln in enumerate(lines) if ln.startswith("node "))
    truncated = lines[:last_node] + lines[last_node + 1:]
    ntrees = [ln.replace("n_trees 5", "n_trees 9") if ln.startswith("n_trees ") else ln for ln in lines]
    specs = [
        ("neg_load_truncated", truncated),
        ("neg_load_ntrees", ntrees),
    ]
    records = []
    for name, body in specs:
        path = out / f"{name}.fgb.txt"
        with open(path, "w", encoding="ascii", newline="\n") as fh:
            fh.write("\r\n".join(body) + "\r\n")
        if _structurally_valid(path):
            raise SystemExit(f"{name}: el fichero negativo es valido estructuralmente")
        if not _structurally_valid(src):
            raise SystemExit("el export de referencia no es valido estructuralmente")
        records.append({
            "name": name, "family": "neg", "kind": "load_reject", "objective_key": "",
            "model": path.name, "fgb": path.name, "inputs": "none", "expect": "none",
            "n_features": N_FEAT, "n_classes": 1, "rows": 0, "cols": 0, "boundary_rows": False,
            "self_check_max_abs_error": 0.0,
        })
    return records


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "fixtures"))
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = make_data()

    records = [build_case(out, spec, data) for spec in CASES]
    records += build_negative_cases(out)

    lines = []
    for r in records:
        lines.append("|".join(str(r[k]) for k in
                               ("name", "kind", "family", "n_features", "n_classes", "rows", "cols",
                                "fgb", "inputs", "expect")))
    (out / "cases.txt").write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")

    manifest = {
        "generator": "tools/bridge/mt5/gen_fixtures.py",
        "seed": SEED,
        "tolerance_abs_rel": TOL,
        "rows_per_case": N_ROWS,
        "n_features": N_FEAT,
        "rounds": ROUNDS,
        "versions": {
            # major.minor only: a different patch release must not change the manifest hash.
            "python": "%d.%d" % sys.version_info[:2],
            "numpy": np.__version__,
            "xgboost": xgb.__version__,
            "lightgbm": lgb.__version__,
        },
        "cases": records,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="ascii", newline="\n")

    # Solo los ficheros que este script genera. fixtures/.gitattributes lo escribe el repositorio.
    files = sorted(p for p in out.iterdir() if p.is_file() and p.name not in ("SHA256SUMS.txt", ".gitattributes"))
    sums = "".join(f"{_sha256(p)}  {p.name}\n" for p in files)
    (out / "SHA256SUMS.txt").write_text(sums, encoding="ascii", newline="\n")

    print(f"{len(records)} casos escritos en {out}")
    for r in records:
        print(f"  {r['name']:<28} filas={r['rows']:<4} cols={r['cols']} "
              f"autocomprobacion_max_err={r['self_check_max_abs_error']:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
