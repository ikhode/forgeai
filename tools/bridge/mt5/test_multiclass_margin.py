#!/usr/bin/env python3
"""Oraculo Python para el margen multiclase de PredictRaw (defecto D1).

ALCANCE: esto NO ejecuta el consumidor MQL5. Comprueba, en Python, que la columna de
margen comprometida en los fixtures (columna K de *.exp.csv, clase 0) coincide con la
salida de los modelos ORIGINALES de XGBoost y LightGBM, y que la formula antigua
(solo ronda 0) NO coincide. La ejecucion real de PredictRaw en MetaTrader 5 queda
pendiente y se verifica con ForgeAI_BridgeEquivalence.mq5 + check_report.py.

Fixtures usados (K = 3 clases, 5 rondas):
  * xgb_softprob            -> modelo XGBoost json original
  * xgb_softprob_boundaries -> modelo XGBoost json original (filas en umbrales)
  * lgb_multiclass          -> modelo LightGBM texto original

Ejecucion (desde la raiz del repositorio):
    python -m unittest discover -s tools/bridge/mt5 -p "test_multiclass_margin.py" -v
"""

import importlib.util
import unittest
from pathlib import Path

import numpy as np
import xgboost as xgb
import lightgbm as lgb

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"
TOL = 1e-5          # tolerancia del manifiesto
OLD_GAP = 1e-2      # la formula antigua debe separarse al menos esto
K = 3               # clases de los tres fixtures multiclase


def _load_reference():
    """Reutiliza el evaluador de referencia del formato ForgeAI-BoostedTrees."""
    path = HERE.parent / "test_xgboost_bridge.py"
    spec = importlib.util.spec_from_file_location("forgeai_ref_bridge_tests", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REF = _load_reference()


def _read_inputs(name):
    return np.loadtxt(FIX / f"{name}.in.csv", delimiter=",", ndmin=2)


def _read_expected(name):
    # Columnas: K probabilidades y, al final, el margen de la clase 0 (columna K).
    return np.loadtxt(FIX / f"{name}.exp.csv", delimiter=",", ndmin=2)


def _old_round0_margin(name, X):
    """Formula ANTIGUA (defecto D1): base + lr * hoja del arbol 0 (ronda 0, clase 0)."""
    hdr, trees = REF.read_fgb(FIX / f"{name}.fgb.txt")
    base = float(hdr["base_score"])
    lr = float(hdr["learning_rate"])
    return np.array([base + lr * REF._leaf(trees[0], row)
                     for row in np.asarray(X, dtype=np.float64)])


def _xgb_margin_oracle(name, X):
    booster = xgb.Booster(model_file=str(FIX / f"{name}.model.json"))
    dm = xgb.DMatrix(np.asarray(X, dtype=np.float64))
    return booster.predict(dm, output_margin=True)[:, 0]


def _lgb_margin_oracle(name, X):
    booster = lgb.Booster(model_file=str(FIX / f"{name}.model.txt"))
    return booster.predict(np.asarray(X, dtype=np.float64), raw_score=True)[:, 0]


class MulticlassMarginOracle(unittest.TestCase):
    """Oraculo: columna K del .exp.csv == margen del modelo original."""

    XGB_CASES = ("xgb_softprob", "xgb_softprob_boundaries")

    def test_expected_margin_column_has_expected_shape(self):
        for name in self.XGB_CASES + ("lgb_multiclass",):
            exp = _read_expected(name)
            self.assertEqual(exp.shape[1], K + 1, name)
            self.assertEqual(exp.shape[0], _read_inputs(name).shape[0], name)

    def test_xgboost_margin_matches_original_model(self):
        for name in self.XGB_CASES:
            X = _read_inputs(name)
            exp_margin = _read_expected(name)[:, K]
            oracle = _xgb_margin_oracle(name, X)
            err = float(np.max(np.abs(exp_margin - oracle)))
            self.assertLessEqual(err, TOL, f"{name}: margen clase 0 frente a XGBoost original")

    def test_lightgbm_margin_matches_original_model(self):
        name = "lgb_multiclass"
        X = _read_inputs(name)
        exp_margin = _read_expected(name)[:, K]
        oracle = _lgb_margin_oracle(name, X)
        err = float(np.max(np.abs(exp_margin - oracle)))
        self.assertLessEqual(err, TOL, f"{name}: margen clase 0 frente a LightGBM original")

    def test_reference_formula_over_all_rounds_matches_committed_margin(self):
        # Formula corregida (suma de todas las rondas, base incluida), via el evaluador.
        for name in self.XGB_CASES + ("lgb_multiclass",):
            X = _read_inputs(name)
            _, margins = REF.evaluate(FIX / f"{name}.fgb.txt", X)
            err = float(np.max(np.abs(_read_expected(name)[:, K] - margins[:, 0])))
            self.assertLessEqual(err, TOL, name)


class OldRoundZeroFormulaIsDetected(unittest.TestCase):
    """Discriminacion: la formula antigua (solo ronda 0) debe fallar contra el oraculo."""

    def _gap(self, name, oracle):
        X = _read_inputs(name)
        old = _old_round0_margin(name, X)
        return float(np.max(np.abs(old - oracle(name, X))))

    def test_round0_only_formula_differs_from_xgboost_softprob(self):
        gap = self._gap("xgb_softprob", _xgb_margin_oracle)
        self.assertGreater(gap, OLD_GAP, f"gap={gap:.3e}")

    def test_round0_only_formula_differs_from_xgboost_boundaries(self):
        gap = self._gap("xgb_softprob_boundaries", _xgb_margin_oracle)
        self.assertGreater(gap, OLD_GAP, f"gap={gap:.3e}")

    def test_round0_only_formula_differs_from_lightgbm_multiclass(self):
        gap = self._gap("lgb_multiclass", _lgb_margin_oracle)
        self.assertGreater(gap, OLD_GAP, f"gap={gap:.3e}")


if __name__ == "__main__":
    unittest.main()
