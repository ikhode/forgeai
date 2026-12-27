# Equivalencia MQL5 del puente XGBoost / LightGBM

Arnés que compara `CGBDTModel::LoadText` + `PredictRaw` / `PredictProba` / `PredictClass`
(en `models/GradientBoosting.mqh`) con referencias reales de XGBoost y LightGBM.

> **Estado: PENDIENTE DE EJECUCIÓN.** Estos ficheros se han preparado en local. El script
> MQL5 **no está compilado ni ejecutado** (no hay MetaEditor ni MetaTrader 5 en este entorno).
> Ningún resultado de este directorio cuenta como prueba aprobada hasta que `AUDIT SUMMARY`
> de MT5 y el informe `ForgeAI_Bridge_Report.txt` se hayan generado y verificado.

## Contenido

| Fichero | Función |
|---|---|
| `gen_fixtures.py` | Entrena modelos reales con semilla fija, exporta con el puente y escribe entradas y referencias. |
| `fixtures/` | Salida generada y versionada: modelos nativos, `.fgb.txt`, `.in.csv`, `.exp.csv`, `cases.txt`, `manifest.json`, `SHA256SUMS.txt`. |
| `ForgeAI_BridgeEquivalence.mq5` | Script MQL5: carga cada `.fgb.txt`, evalúa fila a fila y compara con la referencia. |
| `check_report.py` | Verifica el informe `ForgeAI_Bridge_Report.txt`. Un caso ausente o no aprobado es fallo. |

## Qué se valida y qué no

| Caso (`cases.txt`) | Tipo | Comparación | Notas |
|---|---|---|---|
| `xgb_reg_squared_json`, `xgb_reg_squared_ubj` | regresión | margen = predicción | ruta `.json` y `.ubj` |
| `xgb_reg_boundaries` | regresión | margen = predicción | filas en fronteras de split |
| `xgb_binary_logistic`, `xgb_binary_boundaries` | binario | probabilidad y margen; clase | |
| `xgb_softprob`, `xgb_softprob_boundaries` | multiclase | probabilidades y clase | **Las probabilidades no se declaran equivalentes hasta ejecutarlo en MT5.** |
| `xgb_softmax_labels` | multiclase | **solo etiquetas** | `multi:softmax` no declara probabilidades. |
| `lgb_regression`, `lgb_regression_boundaries` | regresión | predicción | |
| `lgb_binary` | binario | probabilidad y margen; clase | |
| `lgb_multiclass` | multiclase | probabilidades y clase | igual que `xgb_softprob` respecto a probabilidades |

Tolerancia: error absoluto `<= 1e-5` (`InpTolerance`). Las etiquetas y clases deben coincidir exactamente.

## Contrato de entradas (obligatorio)

1. **Entradas finitas.** Ningún valor puede ser NaN ni ±Inf. El consumidor manda NaN e ±Inf a la rama
   derecha; XGBoost manda NaN por la rama `default` (`default_left`) y `-Inf` a la izquierda.
   Por eso el exportador rechaza modelos con `default_left` salvo `--finite-inputs-only`, y LightGBM
   se exporta con esa misma opción porque sus modelos sin NaN de entrenamiento convierten NaN en 0.
   El arnés solo genera entradas finitas y el script MQL5 rechaza filas que no lo sean.
2. **Longitud exacta.** `ArraySize(x) == NFeatures()`. `TreePredictAbs` devuelve `0.0` en silencio si
   el índice de feature es mayor que el tamaño del array, así que una longitud incorrecta no falla: da
   una predicción falsa. El script verifica `NFeatures()` y `NClasses()` antes de evaluar y pasa siempre
   un array de longitud `n_features`.
3. **Precisión de entrada en XGBoost.** XGBoost compara en float32. Las entradas de los casos XGBoost
   son valores float32 exactos, escritos como decimal de 17 cifras. Los casos LightGBM usan double.
4. **Fronteras.** Las filas de frontera usan el umbral exacto y sus dos vecinos inmediatos
   (`nextafter`). La regla del consumidor es `x <= threshold` a la izquierda.

## Generar los fixtures

Desde la raíz del repositorio, con xgboost 3.5.0, lightgbm 4.7.0 y numpy (ver «Versiones y fixtures» abajo):

```bash
python tools/bridge/mt5/gen_fixtures.py
sha256sum -c tools/bridge/mt5/fixtures/SHA256SUMS.txt   # comprueba la integridad
```

El generador comprueba cada caso con el evaluador de referencia de Python antes de escribir.
Es una autocomprobación del exportador, no una prueba del consumidor MQL5. Dos ejecuciones
producen ficheros idénticos (verificado en local con xgboost 3.5.0 y lightgbm 4.7.0).

**Versiones y fixtures.** El conjunto versionado en `fixtures/` se genera con **Python 3.13,
xgboost 3.5.0, lightgbm 4.7.0**. Los casos LightGBM salen idénticos con Python 3.10. Los casos
XGBoost no: con **xgboost 3.2.0** (la última versión instalable en Python 3.10, porque 3.5.0 exige
3.12 o superior) el entrenamiento produce otros modelos, por ejemplo 570 frente a 576 filas de
frontera en `xgb_softprob_boundaries`. Por eso:

- La prueba en MT5 usa **solo** el conjunto versionado (3.5.0). No mezcle fixtures de versiones distintas.
- En Python 3.10 la suite unitaria y el generador se ejecutan, pero generan en un directorio
  temporal (`--out`) y no sustituyen a `fixtures/`.
- La semántica de XGBoost se verificó de forma empírica contra 3.5.0. La suite de 3.2.0 pasa,
  pero no se ha ejecutado un oraculo de semántica sobre 3.2.0.

## Copiar a MetaTrader 5

1. Copie el contenido de `tools/bridge/mt5/fixtures/` a `MQL5\Files\forgeai_bridge\`.
   `LoadText` abre los ficheros relativos a `MQL5\Files`, y el script lee `cases.txt` de esa carpeta.
2. Compruebe la copia: `certutil -hashfile` por fichero, o compare con `SHA256SUMS.txt`.
3. El script debe compilarse desde su ubicación en el repositorio, porque incluye por ruta relativa
   `../../../Scripts/ForgeAI_Audit/AuditHarness.mqh` y `<ForgeAI/ForgeAI.mqh>`. Ese layout es el mismo
   que usan las suites de auditoría existentes.
   **Pendiente:** confirmar que MetaEditor resuelve la ruta relativa con `..`. Si no lo hace, copie
   `AuditHarness.mqh` junto al script y cambie la línea de `#include` (no se ha probado).

## Ejecutar

1. Compile `ForgeAI_BridgeEquivalence.mq5` con MetaEditor (0 errores, 0 advertencias) y ejecútelo como
   script en un gráfico con `InpFixtureDir = forgeai_bridge`.
2. Salidas en `MQL5\Files`:
   - `ForgeAI_Audit_Log.txt`: líneas `PASS`/`FAIL` por caso y `AUDIT SUMMARY [BRIDGE_EQUIVALENCE]`.
   - `ForgeAI_Bridge_Report.txt`: una línea por caso con error máximo, fallos y estado.
   - `ForgeAI_Audit_Matrix.txt`: `AUDIT SUMMARY` añadido, igual que el resto de suites.
3. Copie el informe a este directorio, por ejemplo `tools/bridge/mt5/results/`, y verifíquelo:

```bash
python tools/bridge/mt5/check_report.py tools/bridge/mt5/results/ForgeAI_Bridge_Report.txt
```

Un resultado aprobado requiere las dos cosas: `check_report.py` aprobado **y** `AUDIT SUMMARY` con
`failed=0`. Si falta cualquier caso en el informe, el verificador lo marca como fallo.

## Integración en CI (job `bridge-python`)

El job de `.github/workflows/forgeai-ci.yml` ejecuta solo Python, sin MetaTrader 5. Usa
`requirements-py310.txt` y `requirements-py313.txt` en `tools/bridge/`:

| Pata | Dependencias | Comprobación |
|---|---|---|
| 3.13 | xgboost 3.5.0, lightgbm 4.7.0, numpy 2.5.5 | `compare_fixtures.py --mode strict`: mismo inventario de ficheros y mismo SHA-256 que `fixtures/`. |
| 3.10 | xgboost 3.2.0, lightgbm 4.7.0, numpy 2.2.6 | `compare_fixtures.py --mode cases-only`: mismos nombres de caso y autocomprobación del exportador dentro de tolerancia. No exige identidad de ficheros. |

Ambas patas ejecutan la suite `test_xgboost_bridge.py` y regeneran los fixtures en un directorio
temporal. El job **no** ejecuta el script MQL5 ni sustituye la prueba en MetaTrader 5.

## Estado actual

| Paso | Estado |
|---|---|
| Generar fixtures y reproducibilidad (Python 3.13, xgboost 3.5.0, lightgbm 4.7.0) | Hecho en local |
| Autocomprobación del exportador frente a referencias reales (12 casos) | Hecho en local, error máximo 4.97e-07 |
| Verificador del informe (`check_report.py`) | Probado con informes sintéticos: detecta caso ausente y error alto. **No es un resultado de MT5.** |
| Compilar `ForgeAI_BridgeEquivalence.mq5` | **Pendiente** (sin MetaEditor) |
| Ejecutar en MetaTrader 5 y generar `AUDIT SUMMARY` | **Pendiente** |
| Confirmar equivalencia de probabilidades multiclase | **Pendiente** (sin ejecución en MT5) |
| Pruebas nativas de MQL5 con enlace de consumidor y resultado en `results/` | **Pendiente** |
| Job `bridge-python` en GitHub Actions | **Pendiente**: solo ejecutado en local con venvs limpios |

No se ha modificado `models/GradientBoosting.mqh` ni ninguna fuente productiva.
