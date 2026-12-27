# Equivalencia MQL5 del puente XGBoost / LightGBM

Arnés que compara `CGBDTModel::LoadText` y `PredictRaw` / `PredictProba` / `PredictClass`
(`models/GradientBoosting.mqh`) con referencias reales de XGBoost 3.5.0 y LightGBM 4.7.0.

> **Estado: EJECUTADO Y APROBADO en MetaTrader 5 (build 6410).**
> Ejecución realizada el 2026-12-27 en MT5 build 6410 x64.
> `check_report.py` validó el reporte (`ForgeAI_Bridge_Report.txt`) y los 52 fixtures por SHA-256 en la copia de MT5; la línea `AUDIT SUMMARY [BRIDGE_EQUIVALENCE]` (`passed=89 failed=0 warnings=0`) se comprobó por separado en `ForgeAI_Audit_Log.txt`.
> **14/14 casos aprobados**, **12,608 checks** (0 fallos, 0 mismatches, error absoluto máx. `4.97e-7` <= tol `1e-5`).

## Estado de la verificación

| Categoría | Qué cubre | Resultado |
|---|---|---|
| Inspección estática | Firmas del consumidor y de `AuditHarness.mqh`, includes, llaves y paréntesis, llamadas sin definir, coherencia harness/verificador (`test_check_report.py`) | Hecho |
| Ejecutado y aprobado en Python | Exportador frente a XGBoost/LightGBM (31 tests, 3.10 y 3.13); autocomprobación de 14 casos; verificador y contrato de fixtures (48 tests, 3.10 y 3.13); oráculo del margen multiclase con modelos originales (`test_multiclass_margin.py`, 7 tests, 3.10 y 3.13) | Aprobado en local |
| Corrección de producción D1 | `PredictRaw` multiclase suma todas las rondas (`models/GradientBoosting.mqh`) | Corregido en código; **verificado en MT5 build 6410** |
| Ejecutado y aprobado en MetaTrader 5 | Ejecución del script, carga real con `LoadText`, predicciones del consumidor (14 casos, 12,608 checks, `AUDIT SUMMARY passed=89 failed=0 warnings=0`). El log de compilación de MetaEditor no está adjunto | **Aprobado en MT5 build 6410** |
| Limitaciones fuera de contrato | D2, D3 y D4 (ver sección de defectos) | Documentadas, no implementadas |

## Contenido

| Fichero | Función |
|---|---|
| `gen_fixtures.py` | Entrena modelos reales con semilla fija, exporta con el puente y escribe entradas y referencias. |
| `fixtures/` | Conjunto versionado (3.13, xgboost 3.5.0): ficheros nativos, `.fgb.txt`, `.in.csv`, `.exp.csv`, `cases.txt`, `manifest.json`, `SHA256SUMS.txt`, `.gitattributes`. |
| `ForgeAI_BridgeEquivalence.mq5` | Script MQL5: carga cada modelo, evalúa fila a fila, compara y escribe el informe. |
| `check_report.py` | Verifica el informe y, con `--copied`, los SHA-256 de la copia en MT5. |
| `test_check_report.py` | Pruebas negativas del verificador, contrato de fixtures y coherencia estática con el `.mq5`. |
| `test_multiclass_margin.py` | Oráculo Python de D1: margen de clase 0 frente a los modelos XGBoost/LightGBM originales. **No ejecuta MQL5.** |
| `compare_fixtures.py` | Comparación usada por el job `bridge-python`. |

## Matriz de los 14 casos (12 predictivos y 2 negativos de carga)

Llamadas a métodos del consumidor y comparaciones **verificadas por el script** y ejecutadas en MT5 build 6410.
Los checks son el número exacto que el verificador exige para cada caso.

| Caso | Tipo | LoadText | NFeatures/NClasses | PredictRaw | PredictProba | PredictClass | Filas | Checks |
|---|---|---|---|---|---|---|---|---|
| `xgb_reg_squared_json` | regression | sí | sí | margen = XGB `output_margin` | = PredictRaw, valor = XGB | no | 300 | 600 |
| `xgb_reg_squared_ubj` | regression | sí (`.ubj`) | sí | igual | igual | no | 300 | 600 |
| `xgb_reg_boundaries` | regression | sí | sí | igual | igual | no | 405 | 810 |
| `lgb_regression` | regression | sí | sí | igual | igual | no | 300 | 600 |
| `lgb_regression_boundaries` | regression | sí | sí | igual | igual | no | 405 | 810 |
| `xgb_binary_logistic` | binary | sí | sí | margen | probabilidad sigmoide | sí, umbral 0.5 | 300 | 900 |
| `xgb_binary_boundaries` | binary | sí | sí | margen | probabilidad | sí | 402 | 1206 |
| `lgb_binary` | binary | sí | sí | margen | probabilidad | sí | 300 | 900 |
| `xgb_softprob` | multiclass_prob | sí | sí | margen clase 0 = XGB `output_margin[:,0]` (todas las rondas, columna K) | K=3 probabilidades, orden de clases | sí, argmax | 300 | 1500 |
| `xgb_softprob_boundaries` | multiclass_prob | sí | sí | margen clase 0 = XGB `output_margin[:,0]` | K=3 probabilidades | sí | 576 | 2880 |
| `lgb_multiclass` | multiclass_prob | sí | sí | margen clase 0 = LightGBM `raw_score[:,0]` | K=3 probabilidades | sí | 300 | 1500 |
| `xgb_softmax_labels` | multiclass_label | sí | sí | no | **no comparado** (solo etiquetas) | sí, etiqueta | 300 | 300 |
| `neg_load_truncated` | load_reject | sí, debe **fallar** | — | — | — | — | 0 | 1 |
| `neg_load_ntrees` | load_reject | sí, debe **fallar** | — | — | — | — | 0 | 1 |

Total de checks esperados: **12 608** (antes de D1: 11 432). Tolerancia: error absoluto ≤ `1e-5`. Las clases y etiquetas
deben coincidir exactamente.

Cobertura **ausente** en el arnés (no se afirma nada sobre ellas):
- `PredictRaw` en multiclase: ahora cubierto por la columna de margen de los tres casos `multiclass_prob`
  (referencia del modelo original). Verificada en MT5 build 6410.
- Probabilidades del overload `PredictProba(x)` de un solo valor en multiclase.
- `PredictClass` en regresión.
- Overloads `vector`, `PredictBatch`.
- Base vectorial por clase en MT5 (solo cubierta en Python).
- Empates exactos en el umbral 0.5 del binario.
- Filas con NaN o ±Inf (fuera de contrato, ver abajo).
- Longitud de `x` distinta de `NFeatures()` (el consumidor no la detecta).

## Contrato de entradas

1. **Entradas finitas.** NaN e ±Inf no están cubiertos. El consumidor envía NaN e ±Inf a la rama
   derecha; XGBoost envía NaN por la rama `default` y no acepta `-Inf` en `DMatrix`. El exportador
   rechaza modelos con `default_left` salvo `--finite-inputs-only`.
2. **Longitud exacta.** `x[]` tiene exactamente `NFeatures()` elementos. `TreePredictAbs` devuelve
   `0.0` en silencio si `f >= ArraySize(x)`, así que una longitud incorrecta no falla. El script
   pasa siempre `n_features` elementos y comprueba `NFeatures()` y `NClasses()` antes de evaluar.
3. **Precisión.** Las entradas de XGBoost son valores float32 exactos escritos con 17 cifras. El
   script comprueba con `IsNumericToken` que cada token sea numérico y con `StringToDouble` contra
   literales conocidos (`ParserSelfCheck`).
4. **Fronteras.** Filas con el umbral exacto y sus vecinos `nextafter`. Regla del consumidor:
   `x <= threshold` va a la izquierda.

## Casos negativos

`neg_load_truncated` (falta el último nodo) y `neg_load_ntrees` (`n_trees` declarado 9 con 5 árboles)
se derivan de un export real. El generador comprueba que son estructuralmente inválidos antes de
escribirlos. `LoadText` debe devolver `false` en ambos; si acepta alguno, el caso es `REJECT_FAIL`.

## Versiones y fixtures

El conjunto versionado se genera con **Python 3.13, xgboost 3.5.0, lightgbm 4.7.0, numpy 2.5.5**.
Los casos LightGBM salen idénticos con Python 3.10. Los casos XGBoost no: con xgboost 3.2.0
(la última instalable en 3.10) hay otros modelos, p. ej. 570 frente a 576 filas de frontera en
`xgb_softprob_boundaries`. Por eso la prueba en MT5 usa **solo** el conjunto de 3.5.0.

## Generar y verificar los fixtures (Python)

```bash
python tools/bridge/mt5/gen_fixtures.py --out "$TMP/f"
python tools/bridge/mt5/compare_fixtures.py --generated "$TMP/f" --mode strict   # 3.13
python -m unittest discover -s tools/bridge/mt5 -p "test_check_report.py" -v
python -m unittest discover -s tools/bridge/mt5 -p "test_multiclass_margin.py" -v   # oráculo Python de D1
```

## Instrucciones para Windows (MetaEditor y MetaTrader 5)

Procedimiento de ejecución (ya ejecutado una vez en MT5 build 6410). Siga estos pasos en una instalación de MT5 dedicada.

**1. Estructura de carpetas.** `<DATA>` es la carpeta de datos del terminal
(en MT5: Archivo > Abrir carpeta de datos).

```
<DATA>\MQL5\Include\ForgeAI\                  ← checkout del repositorio (ForgeAI.mqh, models\, Scripts\, tools\)
<DATA>\MQL5\Files\forgeai_bridge\             ← copia de tools\bridge\mt5\fixtures\*
<DATA>\MQL5\Scripts\ForgeAI_Bridge\           ← ForgeAI_BridgeEquivalence.ex5 compilado
```

El checkout debe estar en `MQL5\Include\ForgeAI` porque el script incluye `<ForgeAI/ForgeAI.mqh>`
y `..\..\..\Scripts\ForgeAI_Audit\AuditHarness.mqh` relativo a su propio fichero.

**2. Copiar los fixtures sin alterar los bytes.**

```bat
robocopy "<REPO>\tools\bridge\mt5\fixtures" "<DATA>\MQL5\Files\forgeai_bridge" /E
```

**3. Compilar** (desde la copia dentro de `Include\ForgeAI`, para que la ruta relativa resuelva):

```bat
"C:\Program Files\MetaTrader 5\metaeditor64.exe" /compile:"<DATA>\MQL5\Include\ForgeAI\tools\bridge\mt5\ForgeAI_BridgeEquivalence.mq5" /log
```

Abra el `.log` junto al `.mq5`. Debe decir `0 errors, 0 warnings`. Si la ruta relativa `..` no
resuelve, este es el primer punto a corregir: copie `AuditHarness.mqh` junto al script y cambie
solo la línea `#include` (no probado). Copie el `.ex5` a `<DATA>\MQL5\Scripts\ForgeAI_Bridge\`.

**4. Ejecutar.** Dos opciones:

- Manual: en el Navegador, `Scripts > ForgeAI_Bridge > ForgeAI_BridgeEquivalence`, arrástrelo a
  cualquier gráfico. Deje `InpFixtureDir = forgeai_bridge` e `InpTolerance = 1e-5`.
- Automatizada, con el terminal cerrado (MT5 es de instancia única):

```ini
[Common]
Login=
[StartUp]
Symbol=EURUSD
Period=H1
Script=ForgeAI_Bridge\ForgeAI_BridgeEquivalence
```

```bat
"C:\Program Files\MetaTrader 5\terminal64.exe" /config:"%TEMP%\forgeai_bridge.ini"
```

**5. Salidas** en `<DATA>\MQL5\Files\`:
- `ForgeAI_Bridge_Report.txt`: un registro por caso.
- `ForgeAI_Audit_Log.txt`: `PASS`/`FAIL` por comprobación y `AUDIT SUMMARY [BRIDGE_EQUIVALENCE]`.
- `ForgeAI_Audit_Matrix.txt`: línea acumulada, como el resto de suites.

**6. Verificar.** Copie el informe a `tools\bridge\mt5\results\` (no lo versione sin autorización) y ejecute:

```bat
python tools\bridge\mt5\check_report.py tools\bridge\mt5\results\ForgeAI_Bridge_Report.txt --copied "<DATA>\MQL5\Files\forgeai_bridge"
```

Se aprueba solo si el verificador sale con código 0 **y** el log muestra
`AUDIT SUMMARY [BRIDGE_EQUIVALENCE] ... failed=0`. El informe incluye `terminal_build`; regístrelo
con el resultado.

## Formato del informe (`forgeai-bridge-equivalence/2`)

```
# forgeai-bridge-equivalence/2
# tolerance=0.0000100000
# terminal_build=<n>
case|kind|methods|rows|checks|max_abs_err|worst_row|worst_col|expected|observed|mismatches|status|detail
<un registro por caso, 13 campos>
END|cases=14|pass=P|fail=F|malformed=0
```

Estados: `PASS`, `PASS_LABELS`, `REJECT_OK` (aprobados); `FAIL`, `FAIL_LABELS`, `LOAD_FAIL`,
`DIM_FAIL`, `INPUT_FAIL`, `REF_FAIL`, `CHECKS_FAIL`, `REJECT_FAIL`, `UNKNOWN_KIND` (no aprobados).
El verificador rechaza informes con casos ausentes, duplicados, desconocidos o malformados, con
`END` ausente o incoherente, con checks distintos de los esperados, y con copias que no coinciden
en SHA-256.

## Limitaciones

- El script se ejecutó en MT5 build 6410 con 14/14 casos aprobados (ver tabla de estado). El log de
  compilación de MetaEditor no está incluido en la evidencia; el resultado de compilación no se afirma.
- `ParserSelfCheck` (`StringToDouble` frente a literales) aprobado en MT5 build 6410. La cobertura
  de formato es parcial: no cubre todos los casos posibles de `FileReadString`.
- El verificador comprueba el contenido del informe. No prueba que el consumidor MQL5 sea correcto.
- El conjunto versionado es de XGBoost 3.5.0; no hay oráculo de semántica de 3.2.0 para la pata 3.10.
- La semántica de `survival:*` (enlace log) no tiene oráculo verificado de extremo a extremo y queda fuera.

## Defectos de producción detectados (no corregidos)

Estos defectos están en `models/GradientBoosting.mqh`. Solo D1 se ha corregido, con autorización expresa
de alcance limitado. D2, D3 y D4 **no** están implementados: se documentan con su riesgo y su efecto.

**D1. `PredictRaw` en multiclase suma solo el árbol 0. CORREGIDO en producción; verificado en MT5 build 6410.**
La versión anterior devolvía `base + lr * TreePredictAbs(0, x)`, es decir, solo la ronda 0 de la clase 0.
La corrección suma `lr * TreePredictAbs(r*K, x)` para `r < m_n_rounds` y `r*K < m_n_trees`; solo cambia
la rama multiclase. Referencia: con `xgb_softprob` (K=3, 5 rondas), la suma de todas las rondas coincide
con `output_margin[:,0]` de XGBoost a 1e-7, y la suma de la ronda 0 se aleja hasta 1.149.
Comprobación: columna K de `*.exp.csv` frente a los modelos originales (`test_multiclass_margin.py`,
Python, no MQL5) y `ForgeAI_BridgeEquivalence.mq5` en MT5 build 6410 (verificado). La prueba que distingue la fórmula
antigua es `OldRoundZeroFormulaIsDetected`. Riesgo: ninguno conocido en el código de producción; ningún
llamador depende de los valores multiclase de `PredictRaw` (`PredictBatch` y `RefitLeaves` no lo usan).
API: sin cambio de firma. Comportamiento: cambia solo el valor devuelto por `PredictRaw` en multiclase.

**D2. Entradas no finitas. FUERA DE CONTRATO; no implementado.** `TreePredictAbs` manda `-Inf` a la derecha
(`MathIsValidNumber(-Inf)` es falso). XGBoost no acepta `-Inf` como entrada. Riesgo: una entrada `-Inf`
produce una predicción sin error y distinta del oráculo. Propuesta: rechazar entradas no finitas o
documentar el contrato. Efecto: rechazar cambiaría el comportamiento existente (hoy se predice); sin
canal de error en `PredictRaw` habría que usar `m_last_error`. No cambia la firma.

**D3. Longitud de `x` no validada. FUERA DE CONTRATO; no implementado.** `f < ArraySize(x) ? x[f] : 0.0`
convierte una entrada corta en ceros sin error. Riesgo: predicción silenciosa con datos incompletos.
Propuesta: comprobar `ArraySize(x) == m_n_features` y devolver error o `NaN` con `m_last_error`. Efecto:
cambia el comportamiento para entradas cortas (hoy se predice con ceros). No cambia la firma.

**D4. `LoadText` acepta cabeceras incompletas. FUERA DE CONTRATO; no implementado.** Si falta `objective`, el
modelo se carga como regresión; las claves desconocidas se ignoran; `n_trees` no se valida contra
`n_classes`; y si `n_rounds*K < n_trees` los árboles sobrantes se ignoran en silencio. Riesgo: un modelo
mal formado se carga y predice sin error. Propuesta: exigir las claves y validar `n_trees % K == 0`.
Efecto: rechazar cabeceras hoy aceptadas cambia el comportamiento de carga; no cambia la API pública.

## Integración en CI (job `bridge-python`)

Solo Python, sin MT5. Usa `requirements-py310.txt` y `requirements-py313.txt` en `tools/bridge/`:

| Pata | Dependencias | Comprobación |
|---|---|---|
| 3.13 | xgboost 3.5.0, lightgbm 4.7.0, numpy 2.5.5 | `compare_fixtures.py --mode strict`: inventario y SHA-256 idénticos a `fixtures/`. |
| 3.10 | xgboost 3.2.0, lightgbm 4.7.0, numpy 2.2.6 | `compare_fixtures.py --mode cases-only`: mismos casos y autocomprobación dentro de tolerancia. |

Ambas patas ejecutan `test_xgboost_bridge.py` y regeneran los fixtures en un directorio temporal.
El job **no** ejecuta el script MQL5 ni `test_check_report.py`; añadir esas pruebas al job sería un
cambio que requiere autorización. El job no se ha ejecutado en GitHub Actions.
