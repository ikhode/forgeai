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
  sobre la entrada redondeada a float32, por eso el puente baja el umbral al mayor
  double `t` con `x <= t`  <=>  `float32(x) < split_condition` (`x == thr` sigue
  yendo a la derecha, como en XGBoost).
  LightGBM ya usa `<=` y el umbral se copia tal cual.
* Un NaN en la entrada se enruta a la rama derecha (ultimo bin). Si el modelo original
  usa `default_left`, el enrutado del missing puede diferir: normaliza las features
  antes de predecir.
* `base_score` en XGBoost se guarda en el espacio de la prediccion; el puente lo pasa
  a margen con el enlace que usa XGBoost para ese objetivo: `logit()` para
  `binary:logistic` y `reg:logistic`; identidad para `binary:logitraw`, las regresiones
  `reg:*` soportadas y los multiclase. Verificado contra XGBoost 3.5 en
  `test_xgboost_bridge.py`.
* Objetivos que el consumidor MQL5 no puede representar sin cambios en MQL5 se
  **rechazan** con un error explicito y no se escribe ningun fichero: `binary:hinge`
  (la salida es una etiqueta 0/1), `count:poisson`, `reg:gamma`, `reg:tweedie`,
  `survival:cox`, `survival:aft` (la salida es `exp(margen)`) y `reg:quantileerror`.
  Los objetivos desconocidos tambien se rechazan.
* LightGBM: el margen inicial es 0 y ya es margen, por lo que no se aplica enlace.
  El objetivo `binary` se exporta como binario (sigmoide); `regression` como regresion.
* Desde XGBoost 3.1 `base_score` se guarda como vector (`"[5E-1]"`) y en `multi:*`
  trae un margen por clase: como la cabecera solo tiene un `base_score`, el puente
  suma el margen de cada clase a las hojas de su primer arbol. Usa `--base-score`
  para forzar un margen concreto.
* Solo se admiten splits numericos. Los splits categoricos de LightGBM se rechazan.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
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
    Un valor no finito no tiene representacion: se rechaza en lugar de escribir 0.0.
    """
    v = float(value)
    if not math.isfinite(v):
        raise SystemExit("Valor no finito (%r) en el modelo: no se puede exportar a ForgeAI." % value)
    return repr(v)


def to_f32(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def prev_f32(v: float) -> float:
    """Mayor float32 estrictamente menor que `v` (float32 finito)."""
    bits = struct.unpack("<I", struct.pack("<f", v))[0]
    if v > 0.0:
        bits -= 1
    elif v < 0.0:
        bits += 1
    else:
        bits = 0x80000001
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def shift_left(thr: float) -> float:
    """Convierte  `float32(x) < thr`  (XGBoost) en  `x <= thr'`  (MQL5, double).

    `float32(x) < thr` equivale a que `x` quede por debajo del punto medio entre
    `thr` y el float32 anterior (un empate redondea al de mantisa par).
    """
    if not math.isfinite(thr):
        raise SystemExit("Umbral de split no finito (%r): no exportable." % thr)
    thr = to_f32(thr)
    lo = prev_f32(thr)
    mid = (lo + thr) / 2.0
    return mid if to_f32(mid) == lo else nextafter(mid, -inf)


def parse_base_score(raw) -> list:
    """`base_score` de XGBoost: escalar (`"5E-1"`) o vector desde 3.1 (`"[5E-1]"`)."""
    s = str(raw).strip()
    if s.startswith("[") and s.endswith("]"):
        return [float(v) for v in s[1:-1].split(",") if v.strip()]
    return [float(s)]


def fold_class_margins(trees: list, margins: list, n_classes: int) -> None:
    """Suma el margen inicial de cada clase a las hojas del primer arbol de esa clase."""
    if len(margins) == 1:
        margins = margins * n_classes
    if len(margins) != n_classes:
        raise SystemExit("base_score tiene %d valores para %d clases." % (len(margins), n_classes))
    for k in range(min(n_classes, len(trees))):
        for nd in trees[k]:
            if nd["feature"] < 0:
                nd["value"] += margins[k]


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
def parse_xgb_native_tree(t: dict):
    """Devuelve (nodos, divisiones con default_left=true). Ver `nan_unsafe` en main()."""
    left = t["left_children"]
    right = t["right_children"]
    feat = t["split_indices"]
    cond = t["split_conditions"]
    default_left = t.get("default_left", [0] * len(feat))

    nodes = []
    unsafe = 0
    for i in range(len(feat)):
        if left[i] < 0 or right[i] < 0:
            nodes.append(leaf(cond[i]))
        else:
            nodes.append(split(feat[i], shift_left(cond[i]), left[i], right[i]))
            if default_left[i]:
                unsafe += 1
    return nodes, unsafe


def load_xgb_native(path: str):
    with open(path, "r", encoding="utf-8") as fh:
        doc = json.load(fh)

    learner = doc["learner"]
    trees_raw = learner["gradient_booster"]["model"]["trees"]
    param = learner["learner_model_param"]
    objective = learner["objective"]

    n_features = int(param["num_feature"])
    base_score = parse_base_score(param["base_score"])
    obj_name = str(objective.get("name", "reg:squarederror"))
    n_class = int(param.get("num_class", 0) or 0)

    parsed = [parse_xgb_native_tree(t) for t in trees_raw]
    trees = [p[0] for p in parsed]
    nan_unsafe = sum(p[1] for p in parsed)
    return trees, n_features, base_score, obj_name, n_class, nan_unsafe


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


def parse_xgb_dump_tree(root: dict, feature_names):
    """Devuelve (nodos, divisiones con NaN yendo a la rama `yes`)."""
    nodes: list = []
    unsafe = [0]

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
        if int(node["missing"]) == int(node["yes"]):
            unsafe[0] += 1
        return me

    visit(root)
    return nodes, unsafe[0]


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
    base_score = parse_base_score(param["base_score"])
    n_class = int(param.get("num_class", 0) or 0)

    dumps = booster.get_dump(dump_format="json")
    parsed = [parse_xgb_dump_tree(json.loads(d), booster.feature_names) for d in dumps]
    trees = [p[0] for p in parsed]
    nan_unsafe = sum(p[1] for p in parsed)
    return trees, n_features, base_score, obj_name, n_class, nan_unsafe


# ----------------------------------------------------------------------
# LightGBM
# ----------------------------------------------------------------------
def parse_lgb_node(root: dict):
    """Devuelve (nodos, divisiones cuyo tratamiento de NaN difiere de ForgeAI).

    ForgeAI envia NaN a la derecha. LightGBM solo coincide si `missing_type` es "NaN"
    y `default_left` es false; con "None" o "Zero" convierte NaN en 0.
    """
    nodes: list = []
    unsafe = [0]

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
        if not (str(node.get("missing_type", "None")) == "NaN" and node.get("default_left") is False):
            unsafe[0] += 1
        return me

    if is_leaf(root):
        return [leaf(root["leaf_value"])], 0
    visit(root)
    return nodes, unsafe[0]


def load_lightgbm(path: str):
    try:
        import lightgbm as lgb
    except ImportError:
        raise SystemExit("lightgbm no esta instalado:  pip install lightgbm")

    booster = lgb.Booster(model_file=path)
    dump = booster.dump_model()

    parsed = [parse_lgb_node(t["tree_structure"]) for t in dump["tree_info"]]
    trees = [p[0] for p in parsed]
    nan_unsafe = sum(p[1] for p in parsed)
    obj_name = str(dump.get("objective", "regression"))
    n_class = int(dump.get("num_class", 1) or 1)
    n_features = int(booster.num_feature())
    # LightGBM no guarda base_score: la prediccion arranca en 0 (margen).
    return trees, n_features, [0.0], obj_name, n_class, nan_unsafe


# ----------------------------------------------------------------------
# Objetivo y margen inicial
# ----------------------------------------------------------------------
# Salida de ForgeAI: OBJ_REGRESSION = identidad, OBJ_BINARY = sigmoide,
# OBJ_MULTICLASS = softmax. El enlace indica como pasar base_score a margen.
#   "logit"    -> margen = logit(base_score)   (base_score en espacio de probabilidad)
#   "identity" -> margen = base_score
XGB_SUPPORTED = {
    "binary:logistic":      (OBJ_BINARY, "logit"),
    "reg:logistic":         (OBJ_BINARY, "logit"),
    "binary:logitraw":      (OBJ_REGRESSION, "identity"),
    "reg:squarederror":     (OBJ_REGRESSION, "identity"),
    "reg:absoluteerror":    (OBJ_REGRESSION, "identity"),
    "reg:pseudohubererror": (OBJ_REGRESSION, "identity"),
    "multi:softprob":       (OBJ_MULTICLASS, "identity"),
    "multi:softmax":        (OBJ_MULTICLASS, "identity"),  # PredictClass coincide; PredictProba no es la salida de etiqueta
}

# Objetivos cuya prediccion no puede expresarse en ForgeAI sin cambios en MQL5.
XGB_REJECTED = {
    "binary:hinge": "la prediccion es una etiqueta 0/1, no una probabilidad ni un margen",
    "count:poisson": "la prediccion es exp(margen) y la regresion de ForgeAI no aplica exp",
    "reg:gamma": "la prediccion es exp(margen) y la regresion de ForgeAI no aplica exp",
    "reg:tweedie": "la prediccion es exp(margen) y la regresion de ForgeAI no aplica exp",
    "survival:cox": "la prediccion es exp(margen) y la regresion de ForgeAI no aplica exp",
    "survival:aft": "la prediccion es exp(margen) y la regresion de ForgeAI no aplica exp",
    "reg:quantileerror": "la salida tiene un valor por cuantil",
}

# LightGBM: primer token de `objective` en dump_model() (p. ej. "binary sigmoid:1").
# Su margen inicial es 0 y ya esta en espacio de margen: el enlace es "identity".
LGB_SUPPORTED = {
    "regression": (OBJ_REGRESSION, "identity"),
    "regression_l2": (OBJ_REGRESSION, "identity"),
    "l2": (OBJ_REGRESSION, "identity"),
    "binary": (OBJ_BINARY, "identity"),
    "multiclass": (OBJ_MULTICLASS, "identity"),
}


def classify_objective(obj_name: str, n_class: int, source: str = "xgboost"):
    """Devuelve (objetivo ForgeAI, n_classes, enlace de base_score).

    Lanza SystemExit si el objetivo no puede exportarse con exactitud; en ese caso
    no se escribe ningun fichero.
    """
    if source == "lightgbm":
        tokens = obj_name.split()
        name = tokens[0].lower() if tokens else ""
        params = tokens[1:]
        if name not in LGB_SUPPORTED:
            raise SystemExit("LightGBM: objetivo '%s' no soportado. Soportados: %s."
                             % (obj_name, ", ".join(sorted(LGB_SUPPORTED))))
        # Parametros que cambian la salida: sigmoid distinto de 1, sqrt, etc. -> rechazo.
        for p in params:
            if name == "binary" and p == "sigmoid:1":
                continue
            if name == "multiclass" and p.startswith("num_class:"):
                continue
            raise SystemExit("LightGBM: parametro de objetivo '%s' no soportado en '%s'." % (p, obj_name))
        obj, link = LGB_SUPPORTED[name]
        if obj == OBJ_MULTICLASS:
            return OBJ_MULTICLASS, max(2, n_class), link
        if n_class > 1:
            raise SystemExit("LightGBM: objetivo '%s' con n_class=%d no soportado." % (obj_name, n_class))
        return obj, 1, link

    name = obj_name.lower()
    if name.startswith("multi:") or n_class > 1:
        if name not in XGB_SUPPORTED or XGB_SUPPORTED[name][0] != OBJ_MULTICLASS:
            raise SystemExit("XGBoost: objetivo multiclase '%s' no soportado." % obj_name)
        return OBJ_MULTICLASS, max(2, n_class), "identity"
    if name in XGB_REJECTED:
        raise SystemExit("XGBoost: objetivo '%s' no exportable a ForgeAI: %s. "
                         "No se ha escrito ningun fichero." % (obj_name, XGB_REJECTED[name]))
    if name in XGB_SUPPORTED:
        obj, link = XGB_SUPPORTED[name]
        return obj, 1, link
    if name.startswith("rank:"):
        print("AVISO: %s se exporta como regresion identidad: la salida es el score de ranking "
              "(margen), no una probabilidad." % obj_name)
        return OBJ_REGRESSION, 1, "identity"
    raise SystemExit("XGBoost: objetivo '%s' no soportado. Soportados: %s."
                     % (obj_name, ", ".join(sorted(XGB_SUPPORTED))))


def to_margin(link: str, base: float) -> float:
    """Pasa base_score al margen inicial segun el enlace del objetivo."""
    if link == "logit":
        if not (0.0 < base < 1.0):
            raise SystemExit("base_score=%r debe estar en (0, 1) para un objetivo logistico." % base)
        return log(base / (1.0 - base))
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

    payload = ("\r\n".join(lines) + "\r\n").encode("ascii", errors="strict")
    tmp_path = out_path + ".tmp"
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(payload)
        os.replace(tmp_path, out_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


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
    ap.add_argument("--finite-inputs-only", action="store_true",
                    help="Acepta modelos con divisiones que usan la rama por defecto para NaN, "
                         "SOLO si el consumidor garantiza entradas finitas. Sin este flag se rechazan.")
    args = ap.parse_args(argv)

    fmt = detect_format(args.model) if args.format == "auto" else args.format
    if not os.path.isfile(args.model):
        raise SystemExit("No existe el modelo: %s" % args.model)

    if fmt == "xgb-json":
        trees, n_features, base, obj_name, n_class, nan_unsafe = load_xgb_native(args.model)
    elif fmt == "xgb":
        trees, n_features, base, obj_name, n_class, nan_unsafe = load_xgb_booster(args.model)
    else:
        trees, n_features, base, obj_name, n_class, nan_unsafe = load_lightgbm(args.model)

    source = "lightgbm" if fmt == "lightgbm" else "xgboost"
    objective, n_classes, link = classify_objective(obj_name, n_class, source)
    if nan_unsafe and not args.finite_inputs_only:
        raise SystemExit("%d divisiones tratan NaN de forma distinta a ForgeAI (que envia NaN a la "
                         "derecha). Si el consumidor solo recibira entradas finitas, exporta con "
                         "--finite-inputs-only. No se ha escrito ningun fichero." % nan_unsafe)
    if nan_unsafe:
        print("AVISO: %d divisiones con tratamiento de NaN distinto. El consumidor debe garantizar "
              "entradas finitas (NaN y +-Inf no son equivalentes)." % nan_unsafe)
    if args.base_score is not None:
        base_margin = args.base_score
    elif objective == OBJ_MULTICLASS:
        fold_class_margins(trees, [to_margin(link, b) for b in base], n_classes)
        base_margin = 0.0
    else:
        base_margin = to_margin(link, base[0])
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
