#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
forgeai_xgboost_bridge.py
=========================
Exporta modelos entrenados con **XGBoost** o **LightGBM** al formato de texto
"ForgeAI-BoostedTrees" que consume `CGBDTModel::LoadText()` en MQL5
(`MQL5\\Include\\ForgeAI\\models\\GradientBoosting.mqh`).

El modelo resultante se ejecuta 100% en MQL5 (sin ONNX, sin DLL, sin Python en
runtime): copia el `.fgb.txt` a `MQL5\\Files\\` y cargalo con `LoadText()`.

Uso
---
    # XGBoost: se recomienda el JSON nativo (precision completa de los floats)
    python forgeai_xgboost_bridge.py --model xgb_model.json --out gbdt.fgb.txt

    # XGBoost: .ubj / .model / booster guardado (usa get_dump, precision limitada)
    python forgeai_xgboost_bridge.py --model xgb_model.ubj --out gbdt.fgb.txt

    # LightGBM: fichero de modelo de texto
    python forgeai_xgboost_bridge.py --model lgb_model.txt --out gbdt.fgb.txt --format lightgbm

Formato de salida (una cabecera + un bloque por arbol)
------------------------------------------------------
    # ForgeAI-BoostedTrees 1
    objective 0|1|2          (0 = regresion L2, 1 = binario logistico, 2 = multiclase softmax)
    n_features <int>
    n_classes <int>          (1 salvo multiclase)
    n_rounds <int>
    n_trees <int>
    base_score <double>      (margen inicial, ya en espacio de logit para binario)
    learning_rate <double>   (1.0 en modelos importados: las hojas ya vienen encogidas por eta)
    max_depth <int>          (informativo)
    max_bins <int>           (informativo)
    tree <t> <n_nodes>
    node <feature> <threshold> <left> <right> <value>

`left`/`right` son indices **locales** al bloque del arbol; una hoja se marca con
`feature = -1`, `left = -1`, `right = -1`. El loader de MQL5 convierte los indices
locales a absolutos.

Notas de compatibilidad
-----------------------
* MQL5 enruta a la izquierda con `x <= threshold`. XGBoost usa `x < split_condition`,
  por eso el puente desplaza el umbral una ULP con `math.nextafter()`.
  LightGBM ya usa `<=` y el umbral se copia tal cual.
* Un NaN en la entrada se enruta a la rama derecha (ultimo bin). Si el modelo original
  usa `default_left`, el enrutado del missing puede diferir: normaliza las features
  antes de predecir.
* `base_score` en XGBoost >= 1.6 se guarda como probabilidad; el puente aplica
  `logit()` para `binary:*` y `0` para `multi:*`. Usa `--base-score` para forzar
  un margen concreto.
* Solo se admiten splits numericos. Los splits categoricos de LightGBM se rechazan.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from math import inf, log, nextafter

FORMAT_VERSION = 1
OBJ_REGRESSION = 0
OBJ_BINARY = 1
OBJ_MULTICLASS = 2


# ----------------------------------------------------------------------
# Utilidades
# ----------------------------------------------------------------------
def num(value) -> str:
    """Serializa un double con la menor representacion que lo reproduce exacto.

    `repr()` de Python usa el algoritmo "shortest round-trip", de modo que
    `float(num(v)) == v` siempre. MQL5 lo parsea con `StringToDouble()`.
    """
    v = float(value)
    if not math.isfinite(v):
        return "0.0"
    return repr(v)


def shift_left(thr: float) -> float:
    """Desplaza el umbral una ULP: convierte  `x < thr`  (XGBoost) en  `x <= thr'`."""
    if not math.isfinite(thr):
        return 0.0
    return nextafter(thr, inf)


def leaf(value: float) -> dict:
    return {"feature": -1, "threshold": 0.0, "left": -1, "right": -1, "value": float(value)}


def split(feature: int, threshold: float, left: int, right: int) -> dict:
    return {"feature": int(feature), "threshold": float(threshold),
            "left": int(left), "right": int(right), "value": 0.0}


def max_depth_of(trees: list) -> int:
    best = 0
    for nodes in trees:
        if not nodes:
            continue
        depths = [0] * len(nodes)
        for i in range(len(nodes)):
            for child in (nodes[i]["left"], nodes[i]["right"]):
                if child >= 0 and depths[i] + 1 > depths[child]:
                    depths[child] = depths[i] + 1
        best = max(best, max(depths))
    return max(1, best)


# ----------------------------------------------------------------------
# XGBoost: JSON nativo del modelo (precision completa)
# ----------------------------------------------------------------------
def parse_xgb_native_tree(t: dict) -> list:
    left = t["left_children"]
    right = t["right_children"]
    feat = t["split_indices"]
    cond = t["split_conditions"]

    nodes = []
    for i in range(len(feat)):
        if left[i] < 0 or right[i] < 0:
            nodes.append(leaf(cond[i]))
        else:
            nodes.append(split(feat[i], shift_left(cond[i]), left[i], right[i]))
    return nodes


def load_xgb_native(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)

    learner = doc["learner"]
    trees_raw = learner["gradient_booster"]["model"]["trees"]
    param = learner["learner_model_param"]
    objective = learner["objective"]

    n_features = int(param["num_feature"])
    base_score = float(param["base_score"])
    obj_name = str(objective.get("name", "reg:squarederror"))
    n_class = int(param.get("num_class", 0) or 0)

    trees = [parse_xgb_native_tree(t) for t in trees_raw]
    return trees, n_features, base_score, obj_name, n_class


# ----------------------------------------------------------------------
# XGBoost: via Booster + get_dump (para .ubj / .model / pickle)
# ----------------------------------------------------------------------
def xgb_feature_index(split_name: str, feature_names) -> int:
    s = str(split_name)
    if s.startswith("f") and s[1:].isdigit():
        return int(s[1:])
    if feature_names and s in feature_names:
        return list(feature_names).index(s)
    raise SystemExit("No se puede resolver el feature '%s'. Exporta el modelo a JSON nativo "
                     "(--format xgb-json) o pasa un modelo con nombres de feature por defecto." % s)


def parse_xgb_dump_tree(root: dict, feature_names) -> list:
    nodes: list = []

    def visit(node: dict) -> int:
        me = len(nodes)
        nodes.append(None)
        if "leaf" in node:
            nodes[me] = leaf(node["leaf"])
            return me
        kids = {int(c["nodeid"]): c for c in node["children"]}
        li = visit(kids[int(node["yes"])])
        ri = visit(kids[int(node["no"])])
        f = xgb_feature_index(node["split"], feature_names)
        nodes[me] = split(f, shift_left(float(node["split_condition"])), li, ri)
        return me

    visit(root)
    return nodes


def load_xgb_booster(path: str):
    try:
        import xgboost as xgb
    except ImportError:
        raise SystemExit("xgboost no esta instalado:  pip install xgboost")

    booster = xgb.Booster()
    booster.load_model(path)

    cfg = json.loads(booster.save_config())["learner"]
    param = cfg["learner_model_param"]
    obj_name = str(cfg["objective"]["name"])
    n_features = int(param["num_feature"])
    base_score = float(param["base_score"])
    n_class = int(param.get("num_class", 0) or 0)

    dumps = booster.get_dump(dump_format="json")
    trees = [parse_xgb_dump_tree(json.loads(d), booster.feature_names) for d in dumps]
    return trees, n_features, base_score, obj_name, n_class


# ----------------------------------------------------------------------
# LightGBM
# ----------------------------------------------------------------------
def parse_lgb_node(root: dict) -> list:
    nodes: list = []

    def is_leaf(node: dict) -> bool:
        return "leaf_value" in node and "split_feature" not in node

    def visit(node: dict) -> int:
        me = len(nodes)
        nodes.append(None)
        if is_leaf(node):
            nodes[me] = leaf(node["leaf_value"])
            return me
        dtype = str(node.get("decision_type", "<="))
        if dtype != "<=":
            raise SystemExit("Solo se admiten splits numericos '<='; encontrado '%s' "
                             "(usa categorical_feature=[] al entrenar)." % dtype)
        li = visit(node["left_child"])
        ri = visit(node["right_child"])
        nodes[me] = split(node["split_feature"], node["threshold"], li, ri)
        return me

    if is_leaf(root):
        return [leaf(root["leaf_value"])]
    visit(root)
    return nodes


def load_lightgbm(path: str):
    try:
        import lightgbm as lgb
    except ImportError:
        raise SystemExit("lightgbm no esta instalado:  pip install lightgbm")

    booster = lgb.Booster(model_file=path)
    dump = booster.dump_model()

    trees = [parse_lgb_node(t["tree_structure"]) for t in dump["tree_info"]]
    obj_name = str(dump.get("objective", "regression"))
    n_class = int(dump.get("num_class", 1) or 1)
    n_features = int(booster.num_feature())
    # LightGBM no guarda base_score: la prediccion arranca en 0 (margen).
    return trees, n_features, 0.0, obj_name, n_class


# ----------------------------------------------------------------------
# Objetivo y margen inicial
# ----------------------------------------------------------------------
def classify_objective(obj_name: str, n_class: int):
    name = obj_name.lower()
    if n_class > 1 or name.startswith("multi:"):
        return OBJ_MULTICLASS, max(2, n_class)
    if name.startswith("binary:"):
        return OBJ_BINARY, 1
    if name.startswith("rank:") or name.startswith("lambdarank"):
        print("AVISO: objetivo de ranking importado como regresion L2 (solo se transpone el score).")
    return OBJ_REGRESSION, 1


def to_margin(objective: int, base: float) -> float:
    if objective == OBJ_BINARY:
        b = min(max(base, 1e-9), 1.0 - 1e-9)
        return log(b / (1.0 - b))
    if objective == OBJ_MULTICLASS:
        return 0.0
    return base


# ----------------------------------------------------------------------
# Escritura del modelo
# ----------------------------------------------------------------------
def write_model(out_path: str, trees: list, n_features: int, objective: int,
                n_classes: int, base_margin: float, max_depth: int, max_bins: int,
                learning_rate: float = 1.0) -> None:
    n_trees = len(trees)
    if n_trees == 0:
        raise SystemExit("El modelo no contiene arboles.")
    if n_trees % n_classes != 0:
        raise SystemExit("n_trees (%d) no es multiplo de n_classes (%d)." % (n_trees, n_classes))

    lines = [
        "# ForgeAI-BoostedTrees %d" % FORMAT_VERSION,
        "objective %d" % objective,
        "n_features %d" % n_features,
        "n_classes %d" % n_classes,
        "n_rounds %d" % (n_trees // n_classes),
        "n_trees %d" % n_trees,
        "base_score %s" % num(base_margin),
        "learning_rate %s" % num(learning_rate),
        "max_depth %d" % max_depth,
        "max_bins %d" % max_bins,
    ]

    for t, nodes in enumerate(trees):
        if not nodes:
            raise SystemExit("El arbol %d esta vacio." % t)
        lines.append("tree %d %d" % (t, len(nodes)))
        for nd in nodes:
            lines.append("node %d %s %d %d %s" % (nd["feature"], num(nd["threshold"]),
                                                 nd["left"], nd["right"], num(nd["value"])))

    payload = "\r\n".join(lines) + "\r\n"
    with open(out_path, "wb") as fh:
        fh.write(payload.encode("ascii", errors="strict"))


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def detect_format(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        return "xgb-json"
    if ext in (".ubj", ".model", ".pkl", ".pickle"):
        return "xgb"
    return "lightgbm"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Convierte un modelo XGBoost/LightGBM al formato ForgeAI-BoostedTrees (.fgb.txt).")
    ap.add_argument("--model", required=True, help="Modelo de entrada (.json nativo, .ubj, .model o .txt de LightGBM).")
    ap.add_argument("--out", required=True, help="Fichero de salida .fgb.txt (copialo a MQL5\\Files).")
    ap.add_argument("--format", default="auto", choices=["auto", "xgb-json", "xgb", "lightgbm"],
                    help="Formato de entrada (por defecto se deduce de la extension).")
    ap.add_argument("--base-score", type=float, default=None,
                    help="Margen inicial explicito (ya en espacio de logit para binario).")
    ap.add_argument("--max-bins", type=int, default=64, help="Valor informativo de la cabecera.")
    args = ap.parse_args(argv)

    fmt = detect_format(args.model) if args.format == "auto" else args.format
    if not os.path.isfile(args.model):
        raise SystemExit("No existe el modelo: %s" % args.model)

    if fmt == "xgb-json":
        trees, n_features, base, obj_name, n_class = load_xgb_native(args.model)
    elif fmt == "xgb":
        trees, n_features, base, obj_name, n_class = load_xgb_booster(args.model)
    else:
        trees, n_features, base, obj_name, n_class = load_lightgbm(args.model)

    objective, n_classes = classify_objective(obj_name, n_class)
    base_margin = args.base_score if args.base_score is not None else to_margin(objective, base)
    depth = max_depth_of(trees)

    write_model(args.out, trees, n_features, objective, n_classes, base_margin,
                depth, args.max_bins)

    nodes = sum(len(t) for t in trees)
    print("ForgeAI-BoostedTrees exportado -> %s" % args.out)
    print("  objetivo       : %s (ForgeAI objective=%d)" % (obj_name, objective))
    print("  n_features     : %d" % n_features)
    print("  n_classes      : %d" % n_classes)
    print("  arboles        : %d  (%d rondas)" % (len(trees), len(trees) // n_classes))
    print("  nodos          : %d" % nodes)
    print("  profundidad    : %d" % depth)
    print("  base_score     : %s (margen)" % num(base_margin))
    print("  learning_rate  : 1.0 (hojas ya encogidas por eta)")
    print("Siguiente paso: copia el fichero a la carpeta MQL5\\Files del terminal y usa")
    print("                CGBDTModel::LoadText(\"nombre.fgb.txt\").")
    return 0


if __name__ == "__main__":
    sys.exit(main())
