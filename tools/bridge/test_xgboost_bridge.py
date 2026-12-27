#!/usr/bin/env python3
"""Pruebas de equivalencia numerica del puente XGBoost -> ForgeAI-BoostedTrees.

Dos niveles, que no deben confundirse:

1. EXPORTADOR (este fichero). El .fgb.txt generado se evalua con `evaluate()`, un
   evaluador de referencia escrito en Python a partir de la especificacion de la
   cabecera del puente. Ese evaluador NO es el consumidor MQL5. Se compara contra
   XGBoost real, que actua como oraculo.

2. CONSUMIDOR MQL5 (CGBDTModel::LoadText / Predict en models/GradientBoosting.mqh).
   No se prueba aqui: requiere MetaEditor y MetaTrader 5 en Windows. Su alcance
   queda pendiente de validacion; no hay evidencia de ejecucion.

Tolerancias: XGBoost acumula en float32 y el evaluador en float64. Se usa
rtol = atol = 1e-5 sobre margenes y predicciones.

Uso:
    python -m unittest tools/bridge/test_xgboost_bridge.py -v

Requiere xgboost y numpy. Si xgboost no esta instalado, las pruebas se omiten
(no fallan). LightGBM es opcional.
"""

import contextlib
import importlib.util
import io
import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("forgeai_xgboost_bridge", HERE / "forgeai_xgboost_bridge.py")
bridge = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bridge)

try:
    import xgboost as xgb
    HAVE_XGB = True
except ImportError:  # pragma: no cover - depende del entorno
    HAVE_XGB = False

try:
    import lightgbm as lgb
    HAVE_LGB = True
except ImportError:  # pragma: no cover - depende del entorno
    HAVE_LGB = False

RTOL = 1e-5
ATOL = 1e-5


# ----------------------------------------------------------------------
# Evaluador de referencia del formato ForgeAI-BoostedTrees (solo exportador)
# ----------------------------------------------------------------------
def read_fgb(path):
    with open(path, "rb") as fh:
        text = fh.read().decode("ascii")
    hdr, trees = {}, []
    for ln in text.split("\r\n"):
        if not ln or ln.startswith("#"):
            continue
        p = ln.split()
        if p[0] == "tree":
            trees.append([])
        elif p[0] == "node":
            trees[-1].append({"f": int(p[1]), "thr": float(p[2]),
                              "l": int(p[3]), "r": int(p[4]), "v": float(p[5])})
        else:
            hdr[p[0]] = p[1]
    return hdr, trees


def _leaf(nodes, row):
    i = 0
    while nodes[i]["f"] >= 0:
        nd = nodes[i]
        i = nd["l"] if row[nd["f"]] <= nd["thr"] else nd["r"]  # MQL5 enruta con <=
    return nodes[i]["v"]


def evaluate(path, X):
    """Devuelve (prediccion, margen) segun la salida declarada en la cabecera."""
    hdr, trees = read_fgb(path)
    obj = int(hdr["objective"])
    K = int(hdr["n_classes"])
    base = float(hdr["base_score"])
    lr = float(hdr["learning_rate"])
    preds, margins = [], []
    for row in np.asarray(X, dtype=np.float64):
        if obj == bridge.OBJ_MULTICLASS:
            raw = [base] * K
            for t, nodes in enumerate(trees):
                raw[t % K] += lr * _leaf(nodes, row)
            m = max(raw)
            e = [math.exp(r - m) for r in raw]
            s = sum(e)
            preds.append([v / s for v in e])
            margins.append(raw)
        else:
            raw = base + sum(lr * _leaf(nodes, row) for nodes in trees)
            margins.append(raw)
            preds.append(1.0 / (1.0 + math.exp(-raw)) if obj == bridge.OBJ_BINARY else raw)
    return np.array(preds), np.array(margins)


# ----------------------------------------------------------------------
# Utilidades de prueba
# ----------------------------------------------------------------------
def _train(params, dm, rounds=5):
    p = {"max_depth": 3, "eta": 0.3, "tree_method": "hist", "seed": 0}
    p.update(params)
    return xgb.train(p, dm, num_boost_round=rounds)


def _export(booster, directory, label):
    model_path = os.path.join(directory, label + ".json")
    booster.save_model(model_path)
    out = os.path.join(directory, label + ".fgb.txt")
    with contextlib.redirect_stdout(io.StringIO()):
        bridge.main(["--model", model_path, "--out", out])
    return out


def _split_boundary_rows(booster, n_features, rng):
    """Filas con x = condicion de split exacta en float32 y sus vecinos inmediatos.

    XGBoost va a la derecha si x >= cond; el puente debe reproducirlo en cada frontera.
    """
    doc = json.loads(booster.save_raw("json").decode("utf-8"))
    rows = []
    for tree in doc["learner"]["gradient_booster"]["model"]["trees"]:
        feats, conds = tree["split_indices"], tree["split_conditions"]
        for i, (f, c) in enumerate(zip(feats, conds)):
            if tree["left_children"][i] < 0:
                continue
            c32 = np.float32(c)
            for v in (c32, np.nextafter(c32, np.float32(-np.inf)), np.nextafter(c32, np.float32(np.inf))):
                row = rng.normal(size=n_features).astype(np.float32)
                row[int(f)] = v
                rows.append(row)
    return np.array(rows, dtype=np.float32)


# ----------------------------------------------------------------------
# Pruebas de equivalencia contra XGBoost real
# ----------------------------------------------------------------------
@unittest.skipUnless(HAVE_XGB, "xgboost no instalado")
class XGBoostEquivalence(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rng = np.random.default_rng(42)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.N, cls.F = 400, 4
        cls.X = cls.rng.normal(size=(cls.N, cls.F)).astype(np.float32)
        lin = cls.X[:, 0] * 1.2 - cls.X[:, 1] * 0.7 + 0.3
        cls.y_bin = (lin + cls.rng.normal(scale=0.5, size=cls.N) > 0).astype(np.float32)
        cls.y_reg = (lin * 2 + cls.rng.normal(scale=0.2, size=cls.N)).astype(np.float32)
        cls.y_pos = np.exp(lin * 0.5 + 0.2 + cls.rng.normal(scale=0.1, size=cls.N)).astype(np.float32)
        cls.y_mc = cls.rng.integers(0, 3, size=cls.N).astype(np.float32)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _assert_equivalent(self, booster, X, label, kind):
        """kind: 'pred' compara prediccion y margen; 'labels' compara argmax (softmax)."""
        out = _export(booster, self.tmp.name, label)
        dm = xgb.DMatrix(X)
        xgb_pred = booster.predict(dm)
        xgb_margin = booster.predict(dm, output_margin=True)
        ours_pred, ours_margin = evaluate(out, X)
        if kind == "labels":
            np.testing.assert_array_equal(ours_pred.argmax(axis=1), xgb_pred.astype(int))
            return
        np.testing.assert_allclose(ours_margin, xgb_margin, rtol=RTOL, atol=ATOL, err_msg=label + " margen")
        np.testing.assert_allclose(ours_pred, xgb_pred, rtol=RTOL, atol=ATOL, err_msg=label + " prediccion")

    # --- binarios -----------------------------------------------------
    def test_binary_logistic_base_0_3(self):
        b = _train({"objective": "binary:logistic", "base_score": 0.3}, xgb.DMatrix(self.X, label=self.y_bin))
        self._assert_equivalent(b, self.X, "binlogit_03", "pred")

    def test_binary_logistic_default_base(self):
        b = _train({"objective": "binary:logistic"}, xgb.DMatrix(self.X, label=self.y_bin))
        self._assert_equivalent(b, self.X, "binlogit_default", "pred")

    def test_binary_logistic_base_near_bounds(self):
        for bs in (0.001, 0.999):
            b = _train({"objective": "binary:logistic", "base_score": bs}, xgb.DMatrix(self.X, label=self.y_bin))
            self._assert_equivalent(b, self.X, "binlogit_%g" % bs, "pred")

    def test_reg_logistic_base_0_8(self):
        b = _train({"objective": "reg:logistic", "base_score": 0.8}, xgb.DMatrix(self.X, label=self.y_bin))
        self._assert_equivalent(b, self.X, "reglogistic_08", "pred")

    def test_binary_logitraw_is_exported_as_identity(self):
        # XGBoost devuelve el margen crudo: la salida de ForgeAI debe ser identidad.
        for bs in (0.3, 0.8):
            b = _train({"objective": "binary:logitraw", "base_score": bs}, xgb.DMatrix(self.X, label=self.y_bin))
            self._assert_equivalent(b, self.X, "logitraw_%g" % bs, "pred")

    # --- regresion ----------------------------------------------------
    def test_regression_identity_objectives(self):
        for name in ("reg:squarederror", "reg:absoluteerror", "reg:pseudohubererror"):
            for bs in (2.5, -3.0):
                b = _train({"objective": name, "base_score": bs}, xgb.DMatrix(self.X, label=self.y_reg))
                self._assert_equivalent(b, self.X, "%s_%g" % (name.replace(":", "_"), bs), "pred")

    def test_ranking_scores_are_identity(self):
        dm = xgb.DMatrix(self.X, label=(self.X[:, 0] > 0).astype(np.float32))
        dm.set_group([40] * 10)
        b = _train({"objective": "rank:pairwise"}, dm)
        self._assert_equivalent(b, self.X, "rank_pairwise", "pred")

    # --- multiclase ---------------------------------------------------
    def test_multiclass_softprob(self):
        for bs in (0.5, 0.2):
            b = _train({"objective": "multi:softprob", "num_class": 3, "base_score": bs},
                       xgb.DMatrix(self.X, label=self.y_mc))
            self._assert_equivalent(b, self.X, "softprob_%g" % bs, "pred")

    def test_multiclass_softmax_labels_match(self):
        b = _train({"objective": "multi:softmax", "num_class": 3, "base_score": 0.5},
                   xgb.DMatrix(self.X, label=self.y_mc))
        self._assert_equivalent(b, self.X, "softmax_labels", "labels")

    # --- casos limite de frontera -----------------------------------
    def test_split_boundaries_route_like_xgboost(self):
        b = _train({"objective": "reg:squarederror", "base_score": 1.0}, xgb.DMatrix(self.X, label=self.y_reg))
        rows = _split_boundary_rows(b, self.F, self.rng)
        self.assertGreater(len(rows), 0)
        self._assert_equivalent(b, rows, "boundaries_reg", "pred")

    def test_split_boundaries_binary(self):
        b = _train({"objective": "binary:logistic", "base_score": 0.4}, xgb.DMatrix(self.X, label=self.y_bin))
        rows = _split_boundary_rows(b, self.F, self.rng)
        self._assert_equivalent(b, rows, "boundaries_bin", "pred")

    # --- objetivos que deben rechazarse -----------------------------
    def test_unrepresentable_objectives_are_rejected_without_output(self):
        cases = [
            ("binary:hinge", self.y_bin, {}),
            ("count:poisson", self.y_pos, {"base_score": 2.0}),
            ("reg:gamma", self.y_pos, {"base_score": 2.0}),
            ("reg:tweedie", self.y_pos, {"base_score": 2.0, "tweedie_variance_power": 1.5}),
        ]
        for name, y, extra in cases:
            with self.subTest(objective=name):
                params = {"objective": name}
                params.update(extra)
                b = _train(params, xgb.DMatrix(self.X, label=y))
                model_path = os.path.join(self.tmp.name, name.replace(":", "_") + ".json")
                b.save_model(model_path)
                out = os.path.join(self.tmp.name, name.replace(":", "_") + ".fgb.txt")
                with self.assertRaises(SystemExit):
                    with contextlib.redirect_stdout(io.StringIO()):
                        bridge.main(["--model", model_path, "--out", out])
                self.assertFalse(os.path.exists(out), name + " no debe escribir salida")

    def test_survival_objectives_are_rejected(self):
        lo = self.y_pos.astype(np.float32)
        dm_aft = xgb.DMatrix(self.X)
        dm_aft.set_float_info("label_lower_bound", lo)
        dm_aft.set_float_info("label_upper_bound", lo)
        cox_label = np.where(self.rng.random(self.N) < 0.7, self.y_pos, -self.y_pos).astype(np.float32)
        cases = [
            ("survival:cox", xgb.DMatrix(self.X, label=cox_label)),
            ("survival:aft", dm_aft),
        ]
        for name, dm in cases:
            with self.subTest(objective=name):
                params = {"objective": name, "base_score": 1.0}
                if name == "survival:aft":
                    params["aft_loss_distribution"] = "normal"
                b = _train(params, dm)
                model_path = os.path.join(self.tmp.name, name.replace(":", "_") + ".json")
                b.save_model(model_path)
                with self.assertRaises(SystemExit):
                    with contextlib.redirect_stdout(io.StringIO()):
                        bridge.main(["--model", model_path, "--out", model_path + ".fgb.txt"])
                self.assertFalse(os.path.exists(model_path + ".fgb.txt"))


@unittest.skipUnless(HAVE_XGB, "xgboost no instalado")
class ClassificationRules(unittest.TestCase):
    """Reglas de clasificacion sin depender de un modelo entrenado."""

    def test_unknown_objective_is_rejected(self):
        with self.assertRaises(SystemExit):
            bridge.classify_objective("reg:unknownthing", 1)

    def test_logit_base_must_be_a_probability(self):
        with self.assertRaises(SystemExit):
            bridge.to_margin("logit", 1.0)
        with self.assertRaises(SystemExit):
            bridge.to_margin("logit", 0.0)

    def test_lightgbm_binary_is_sigmoid_with_zero_margin(self):
        obj, n_classes, link = bridge.classify_objective("binary sigmoid:1", 1, "lightgbm")
        self.assertEqual((obj, n_classes, link), (bridge.OBJ_BINARY, 1, "identity"))
        self.assertEqual(bridge.to_margin(link, 0.0), 0.0)

    def test_lightgbm_unsupported_objective_is_rejected(self):
        with self.assertRaises(SystemExit):
            bridge.classify_objective("poisson", 1, "lightgbm")


@unittest.skipUnless(HAVE_LGB, "lightgbm no instalado (opcional)")
class LightGBMEquivalence(unittest.TestCase):

    def test_lightgbm_binary_matches_sigmoid_output(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(300, 4))
        y = (X[:, 0] - X[:, 1] > 0).astype(int)
        booster = lgb.train({"objective": "binary", "verbose": -1, "num_leaves": 8, "seed": 0},
                            lgb.Dataset(X, label=y), num_boost_round=5)
        with tempfile.TemporaryDirectory() as d:
            model_path = os.path.join(d, "lgb.txt")
            booster.save_model(model_path)
            out = os.path.join(d, "lgb.fgb.txt")
            with contextlib.redirect_stdout(io.StringIO()):
                bridge.main(["--model", model_path, "--out", out, "--format", "lightgbm"])
            ours_pred, _ = evaluate(out, X)
        np.testing.assert_allclose(ours_pred, booster.predict(X), rtol=RTOL, atol=ATOL)


if __name__ == "__main__":
    unittest.main()
