# Tu Primera Red Neuronal LSTM dentro de MetaTrader 5: Entrenamiento, Validación e Inferencia con ForgeAI

**Descripción corta (anotación del artículo, ~150 caracteres):**
Un pipeline completo de deep learning sin fugas temporales escrito enteramente en MQL5: features, purged split, LSTM, evaluación e inferencia congelada.

**Palabras clave:** MQL5, redes neuronales, LSTM, deep learning, backpropagation, validación cruzada purgada, sesgo de anticipación, ONNX, MetaTrader 5.

*Desde barras puras hasta un modelo entrenado, validado y congelado. La ruta de entrenamiento e inferencia es MQL5 puro: sin DLL, sin Python, sin runtime externo.*

![ForgeAI — deep learning dentro de MetaTrader 5](./img/fig00_cover.png)
*Portada: la librería, la garantía y la licencia en un solo marco.*

---

## Introducción

MetaTrader 5 puede ejecutar modelos ONNX de forma nativa, y para muchos proyectos el mejor flujo de trabajo sigue siendo entrenar en Python y exportar. Pero existen situaciones donde mantener todo dentro del terminal es simplemente más práctico: reentrenar en un VPS sin un stack de Python instalado, actualizaciones walk-forward impulsadas por el propio EA, o código que deseas leer, depurar y auditar línea por línea.

En este artículo construimos un pipeline completo con [ForgeAI](https://github.com/ikhode/forgeai), una librería de deep learning de código abierto escrita completamente en MQL5. En él vamos a:

1. Convertir barras de precios en un dataset normalizado por ventanas sin filtrar información del futuro (fugas temporales).
2. Definir un clasificador LSTM con una API estilo Keras.
3. Entrenarlo y comprobar que realmente está aprendiendo.
4. Evaluarlo en datos que nunca ha visto, utilizando una división temporalmente consistente (purged split).
5. Congelarlo en un motor de inferencia ultra-rápido y guardarlo en disco.

> **Importante:** este tutorial demuestra las herramientas y el flujo de validación correcto. No es una estrategia de trading y no se debe esperar que el modelo construido aquí sea rentable directamente.

### Lo que necesitarás

| Requisito | Detalle |
| --- | --- |
| Terminal | MetaTrader 5, cualquier build reciente (los snippets fueron comprobados en build 6380, x64) |
| Editor | MetaEditor, MQL5 estilo C++ puro — sin DLL, sin Python, sin OpenCL necesario |
| Datos | Cualquier símbolo con unos pocos miles de barras de historial (5,000 barras H1 son suficientes) |
| Tiempo | Unos 15 minutos para ejecutar los fragmentos de código; el entrenamiento en sí toma milisegundos |

### El pipeline de un vistazo

![Pipeline de ForgeAI: de barras a features, LSTM y softmax](./img/fig01_pipeline.png)
*Figura 1 — Las cinco etapas del pipeline. Todo lo que está a la izquierda de la flecha de congelación se ejecuta dentro de MetaTrader 5, incluyendo el paso hacia atrás (backpropagation).*

---

## ¿Está algo de esto realmente verificado?

Respuesta corta: sí, y la evidencia se encuentra en la sección 10. ForgeAI incluye una matriz de verificación ejecutable en lugar de una lista de características — 13 suites de auditoría más un harness de benchmarks. La ejecución del 2026-12-05 registró 617 comprobaciones en sus doce suites más el benchmark, y todas pueden volver a ejecutarse por ti mismo. La suite añade una línea por ejecución a un único artefacto, `MQL5/Files/ForgeAI_Audit_Matrix.txt`, por lo que la afirmación se puede verificar en lugar de tomarse por fe.

La parte que importa: esas comprobaciones han detectado errores reales. La puerta de reseteo de la GRU se calculaba y nunca se aplicaba, por lo que su paso hacia adelante era incorrecto y el benchmark publicado estaba midiendo código defectuoso. `CChampionChallenger` en modo win-rate nunca podía promover un modelo. `CReplayBuffer` descartaba silenciosamente su conjunto de anclaje al guardar. Una suite de pruebas que nunca ha detectado nada es trivial o no está evaluando las partes difíciles.

---

## 1. Instalación

Descarga el último release del repositorio y extráelo en la carpeta de datos de tu terminal (MetaEditor: *Archivo → Abrir carpeta de datos*):

```
MQL5/Include/ForgeAI/          <- la librería (esto es todo lo que necesitas)
MQL5/Scripts/ForgeAI_Audit/    <- la matriz de verificación
MQL5/Include/ForgeAI/examples/ <- EAs de ejemplo (copia a MQL5/Experts/ para compilar)
```

Antes de escribir cualquier código, compila y ejecuta `Audit01_Core.mq5` desde la carpeta Scripts. Si todas las comprobaciones pasan, la librería compila y se comporta correctamente en la versión de tu terminal, descartando problemas de instalación desde el principio.

![Un gráfico real de MetaTrader 5 utilizado como fuente de datos](./img/fig07_terminal_gold.png)
*Figura 2 — Un feed real de broker (GOLD, M15). Nada en este artículo se entrena sobre datos sintéticos: las features de la sección 2 se calculan exactamente a partir de barras como estas.*

> **Lo que el repositorio NO contiene.** Ninguna estrategia de trading. El framework
> incluye la librería, las suites de auditoría, las pruebas y un conjunto pequeño de ejemplos.
> Son material didáctico, no plantillas para una cuenta real.
> `MultiClassLSTM_EA.mq5` es la versión terminada de todo lo construido en este
> artículo, y se niega a inicializarse a menos que tanto el stop loss como el take profit
> sean mayores que cero. `KNNQLearningSignalEA.mq5` también requiere parámetros de SL y TP.
> `SimpleSignalEA.mq5` y `Ejemplo1.mq5` son deliberadamente mínimos y solo gestionan un trailing stop —
> abren posiciones sin stop loss adjunto, por lo que deben leerse como fontanería/ejemplos, no como código de producción. `PluginFeatureDemo.mq5` no opera en absoluto. Cualquier otra cosa que veas en la comunidad bajo el nombre "ForgeAI EA" es la estrategia de alguien, no parte del framework.

> **Sobre el resto del repositorio.** `tools/bridge/` contiene utilidades offline en Python opcionales (importación de pesos numpy ↔ ForgeAI) y `tools/mcp/` alberga un servidor de herramientas MCP. Ninguno de ellos es invocado por la librería en tiempo de ejecución; son comodidades para quienes también trabajan fuera del terminal.

---

## 2. De barras a características (features)

A las redes neuronales no les gustan los precios brutos: no son estacionarios y su escala cambia con el tiempo. Alimentamos a la red con cantidades relativas. Para cada barra calculamos cuatro características:

- retorno logarítmico del cierre
- rango alto-bajo relativo al cierre
- cuerpo de la vela relativo al cierre
- cambio logarítmico del volumen de ticks

```cpp
#include <ForgeAI/ForgeAI.mqh>

#define TIMESTEPS 10   // barras por muestra
#define FEATURES  4    // características por barra
#define CLASSES   3    // COMPRA, VENTA, ESPERAR
#define HORIZON   5    // barras futuras usadas para etiquetar la muestra

bool BuildFeatures(const MqlRates &r[], const int i, double &f[])
{
   if(i < 1) return false;
   if(r[i].tick_volume <= 0 || r[i-1].tick_volume <= 0) return false;

   f[0] = MathLog(r[i].close / r[i-1].close);
   f[1] = (r[i].high - r[i].low) / r[i].close;
   f[2] = (r[i].close - r[i].open) / r[i].close;
   f[3] = MathLog((double)r[i].tick_volume / (double)r[i-1].tick_volume);
   return true;
}
```

Cada característica es *invariante a la escala*. Esto no es un detalle menor: un nivel de precio de 1.07 y un nivel de 3,650 deben producir características de la misma magnitud, o la red aprenderá el precio del instrumento en lugar de su comportamiento.

---

## 3. Etiquetas y ventanas

Cada muestra es una ventana de `TIMESTEPS` barras consecutivas, aplanada en una fila de `TIMESTEPS × FEATURES` valores. La etiqueta depende de lo que haga el precio durante las siguientes `HORIZON` barras: subir por encima de un umbral es COMPRA, bajar por debajo del umbral es VENTA, cualquier otra cosa es ESPERAR.

![La ventana de entrada y el horizonte de la etiqueta](./img/gif01_sliding_window.gif)
*Figura 3 (animada) — Cómo se construye una muestra. Una ventana de 10 barras a la izquierda se convierte en la matriz de 10 × 4 a la derecha; la región discontinua es el horizonte de la etiqueta. La animación utiliza datos generados por claridad, no datos de mercado: el objetivo es la geometría de la muestra, no los precios.*

```cpp
input double InpThreshold = 0.0005;   // movimiento mínimo para contar como COMPRA/VENTA

bool BuildDataset(const string symbol, const ENUM_TIMEFRAMES tf, const int bars,
                  matrix &X, matrix &Y)
{
   MqlRates r[];
   if(CopyRates(symbol, tf, 0, bars, r) != bars) return false;   // r[0] = más antigua

   int first = TIMESTEPS;                 // requiere TIMESTEPS barras de historial
   int last  = bars - HORIZON - 1;        // requiere HORIZON barras de futuro
   int n     = last - first + 1;
   if(n <= 0) return false;

   X.Resize(n, TIMESTEPS * FEATURES);
   Y.Resize(n, CLASSES);
   Y.Fill(0.0);

   int row = 0;
   for(int i = first; i <= last; i++)
   {
      bool ok = true;
      for(int t = 0; t < TIMESTEPS && ok; t++)
      {
         double f[FEATURES];
         ok = BuildFeatures(r, i - TIMESTEPS + 1 + t, f);
         if(ok)
            for(int k = 0; k < FEATURES; k++)
               X[row][t * FEATURES + k] = f[k];
      }
      if(!ok) continue;

      double fwd = MathLog(r[i + HORIZON].close / r[i].close);
      int cls = (fwd >  InpThreshold) ? 0 :      // COMPRA
                (fwd < -InpThreshold) ? 1 : 2;   // VENTA : ESPERAR
      Y[row][cls] = 1.0;
      row++;
   }
   X.Resize(row, TIMESTEPS * FEATURES);
   Y.Resize(row, CLASSES);
   return row > 0;
}
```

El umbral es un parámetro, no una constante. El ejemplo completo en el repositorio expone el mismo valor como `InpLabelThresh` con un valor por defecto de `0.0008`, porque un instrumento diferente con diferente volatilidad necesita una línea distinta entre "se movió" y "no se movió". Elige un valor y usa exactamente el mismo valor tanto para las etiquetas de entrenamiento como para las de tiempo real.

ForgeAI también incluye utilidades para las partes que no deberías escribir manualmente: `CZScoreNormalizer` y `CMinMaxNormalizer` para escalado, `COutOfSampleScaler` para ajustar en entrenamiento y transformar cualquier otra cosa, y `CDataPipelineUtils::AssertNoLookAheadTime()` para fallar ruidosamente si un array de timestamps no es monotónico. Escribir el enventanado a mano aquí hace visible cada paso; en producción, envuelve la misma lógica en una función y compruébala con pruebas unitarias.

---

## 4. División por tiempo, no al azar

Este es el paso en el que se equivocan la mayoría de los tutoriales. Mezclar (shuffle) muestras en conjuntos de entrenamiento y prueba aleatorios es un error para series temporales: las ventanas vecinas se solapan y cada etiqueta mira varias barras hacia el futuro, por lo que una división aleatoria filtra la respuesta al entrenamiento y produce resultados que parecen excelentes pero no significan nada.

![División cronológica con márgenes de purgado (purge gap)](./img/fig02_purge_split.png)
*Figura 4 — Dos márgenes de purgado de `TIMESTEPS + HORIZON` muestras separan entrenamiento, validación y prueba. Sin ellos, las últimas ventanas de entrenamiento compartirían barras con las primeras de validación.*

Dividimos cronológicamente y dejamos un margen (gap) entre segmentos, de al menos `TIMESTEPS + HORIZON` muestras, para que ninguna ventana de entrenamiento comparta barras ni horizonte de etiqueta con una ventana de validación:

```cpp
// División cronológica con Purge Gap
int n     = (int)X.Rows();
int gap   = TIMESTEPS + HORIZON;
int i_tr  = (int)(n * 0.70);
int i_va  = (int)(n * 0.85);

// Segmento de entrenamiento
matrix X_train, Y_train;
X_train.Init(i_tr, TIMESTEPS * FEATURES);
Y_train.Init(i_tr, CLASSES);
for(int r = 0; r < i_tr; r++) {
   X_train.Row(X.Row(r), r);
   Y_train.Row(Y.Row(r), r);
}

// Segmento de validación (tras el purge gap)
int n_val = i_va - (i_tr + gap);
matrix X_val, Y_val;
if(n_val > 0) {
   X_val.Init(n_val, TIMESTEPS * FEATURES);
   Y_val.Init(n_val, CLASSES);
   for(int r = 0; r < n_val; r++) {
      X_val.Row(X.Row(i_tr + gap + r), r);
      Y_val.Row(Y.Row(i_tr + gap + r), r);
   }
}

// Segmento de prueba (tras el purge gap)
int n_test = n - (i_va + gap);
matrix X_test, Y_test;
if(n_test > 0) {
   X_test.Init(n_test, TIMESTEPS * FEATURES);
   Y_test.Init(n_test, CLASSES);
   for(int r = 0; r < n_test; r++) {
      X_test.Row(X.Row(i_va + gap + r), r);
      Y_test.Row(Y.Row(i_va + gap + r), r);
   }
}
```

> **Nota sobre la API:** `matrix` aquí es el tipo nativo de MQL5, no una clase de ForgeAI.
> Tiene `Row(i)` para leer una fila y `Row(vector, i)` para escribirla; no existen
> `GetRow`/`SetRow`. Cada bloque de código en este artículo se reproduce en
> `tests/ArticleSnippetCheck.mq5` dentro del repositorio, el cual compila con
> 0 errores / 0 advertencias en MetaTrader 5 build 6380.

> **Cuidado con la aritmética.** El margen se resta del contenedor de validación, por lo que
> con una división 70/85 y `gap = TIMESTEPS + HORIZON = 15`, el segmento de validación
> necesita aproximadamente `gap / 0.15` (unas 100 muestras) antes de dejar de estar vacío. Por debajo
> de eso, la protección `if(n_val > 0)` lo omite silenciosamente y `X_val` se queda con 0 filas.
> Con `5,000` barras estás lejos del límite; con un historial de símbolo corto o un `TIMESTEPS`
> grande, no lo estás. Imprime `X_val.Rows()` antes de confiar en una cifra de validación.

Esas matrices `X_val` / `Y_val` se construyen aquí para que puedas inspeccionarlas, pero la llamada de entrenamiento en la sección 6 no las toma: `Fit` realiza su propia división cronológica basada en `valFraction`, y `SetTemporalSplit(true)` mantiene esa partición en orden temporal. Dos formas de mantener un bloque de validación apartado; no consumas ambas sin saber cuál está protegiendo tu early stopping.

**Normaliza después de dividir.** Calcula la media y desviación estándar de cada característica solo en el segmento de entrenamiento usando `CZScoreNormalizer`, y luego aplica esos mismos valores a los datos de validación, prueba y tiempo real. Calcularlos sobre el conjunto completo filtra información del futuro.

Para una evaluación más rigurosa, ForgeAI incluye `CPurgedKFold`, que aplica la misma lógica de purga y embargo en múltiples pliegues (folds).

---

## 5. Definir el modelo

```cpp
CSequential model;
model.Add(new CLSTMLayer(16, TIMESTEPS, FEATURES, false, INIT_GLOROT_UNIFORM, "lstm1"));
model.Add(new CDenseLayer(16, AF_RELU,   INIT_GLOROT_UNIFORM, "dense1"));
model.Add(new CDenseLayer(CLASSES, AF_LINEAR, INIT_GLOROT_UNIFORM, "logits"));
model.Add(new CSoftmaxLayer("softmax"));

CAdam                    optimizer(0.005);
CCategoricalCrossEntropy loss;
CCategoricalAccuracy     metric;

model.Compile(&optimizer, &loss, &metric);
model.Build(TIMESTEPS * FEATURES);
model.SetTemporalSplit(true);
```

La red LSTM lee la ventana de 10 barras y emite su estado final (`false` significa solo el último paso, no la secuencia completa). Dos capas densas mapean ese estado a tres logits, y softmax los convierte en probabilidades que suman 1.

Mantén softmax en su propia capa en lugar de fusionarla en la salida densa. Una capa `CDenseLayer` con `AF_SOFTMAX` retropropaga la derivada elemento a elemento `y*(1-y)`, la cual solo es correcta cuando está fusionada con entropía cruzada; la librería reporta ese desajuste como una advertencia y `CSoftmaxLayer` es la ruta segura cuando deseas extraer probabilidades de la red.

---

## 6. Entrenar y verificar que aprende

```cpp
CEarlyStopping stop(8, 0.0001);
model.AddCallback(&stop);
model.Fit(X_train, Y_train, /* batchSize */ 32, /* epochs */ 100, /* valSplit */ 0.2);
```

Antes de confiar en cualquier resultado, ejecuta dos comprobaciones básicas de cordura:

1. **Sobreajusta (overfit) un subconjunto diminuto.** Entrena sobre 50 muestras durante muchas épocas. La pérdida debe caer cerca de cero. Si no lo hace, algo está mal en tu pipeline de datos o en las dimensiones, no en el modelo. ForgeAI incluye esta comprobación: `CDataPipelineUtils::TestOverfitOneBatch(&model, X_batch, y_batch, ...)` devuelve si el modelo puede reducir la pérdida a casi cero en un solo batch.
2. **Compara contra un baseline.** En un problema de 3 clases con etiquetas desequilibradas (ESPERAR suele ser la mayoría), predecir siempre ESPERAR ya puede obtener una precisión alta. Un modelo que no supere ese baseline no ha aprendido nada útil.

El ejemplo terminado en el repositorio realiza exactamente esta comprobación, y vale la pena mostrar el resultado porque no es halagador. A continuación se muestra una ejecución en el Strategy Tester de `MultiClassLSTM_EA.mq5` en EURUSD H1 con sus entradas por defecto (`InpBars = 5000`, `InpEpochs = 40`), evaluada en el segmento apartado:

```text
ForgeAI | test loss 1.1959 | accuracy 44.47% | majority-class baseline 45.57% | edge -1.09 pp
ForgeAI | labels: BUY=179 SELL=220 HOLD=334 (test segment)
ForgeAI | WARNING: the model did not beat the majority-class baseline. Trading is DISABLED. Tune the threshold, the features or the horizon.
```

![Precisión del modelo frente al baseline de la clase mayoritaria](./img/fig06_honest_result.png)
*Figura 5 — El punto de partida honesto. La plantilla no supera al "siempre ESPERAR" en EURUSD H1 con configuraciones por defecto, por lo que realiza cero operaciones.*

Tus cifras diferirán — otro feed, otra fecha de inicio y otro umbral darán otra matriz de confusión. Lo que se traslada es la comparación, no el número.

La plantilla ejecuta entonces **cero operaciones**. No porque esté rota, sino porque 44.47% es peor que responder siempre ESPERAR, y un framework que oculte eso te está mintiendo. Introduce tus propias características, tu propio horizonte y tu propio instrumento; la protección te permitirá operar solo cuando el modelo se lo haya ganado.

---

## 7. Evaluar en datos no vistos

```cpp
double test_loss = model.EvaluateLoss(X_test, Y_test);
double test_acc  = model.EvaluateMetric(X_test, Y_test);
PrintFormat("Test loss: %.4f  accuracy: %.2f%%", test_loss, test_acc * 100.0);
```

> **Sobre no publicar un número de precisión ficticio.** Borradores anteriores de este artículo
> citaban una precisión de prueba para este modelo. Esa cifra fue eliminada: fue producida en el
> feed de un broker con un umbral concreto, ningún script la distribuía y ningún lector podía
> reproducirla. Una afirmación de precisión que no puedes volver a ejecutar en tus propios datos
> no es evidencia, es una historia. Mide tu propio baseline y tu propio modelo, en tu propio símbolo,
> y confía únicamente en la diferencia entre ambos.
>
> Las únicas cifras de precisión en este artículo son las mostradas arriba, procedentes de una ejecución
> que puedes repetir tú mismo lanzando el ejemplo en un gráfico con las mismas entradas, y dicen que
> la plantilla no funciona en EURUSD H1 con la configuración por defecto. Ese es el punto de partida honesto.

---

## 8. Congelar, predecir y guardar

Una vez completado el entrenamiento, congela el modelo en un motor de inferencia. Este elimina todo lo necesario únicamente para el entrenamiento y te ofrece una ruta de predicción ligera para uso tick a tick:

```cpp
CInferenceEngine engine;
engine.Freeze(&model);

vector probs;
engine.PredictFastVector(x_live, probs);   // probs[0]=COMPRA, probs[1]=VENTA, probs[2]=ESPERAR
```

Recuerda que `x_live` debe construirse exactamente igual que las filas de entrenamiento: mismas características, misma longitud de ventana y los mismos parámetros de normalización calculados a partir del segmento de entrenamiento. Guarda esos parámetros junto al archivo del modelo.

La persistencia adopta dos formas:

```cpp
// Binario plano: rápido, legible, sin secreto. Ideal para tu propio VPS.
model.SaveWeights("model.bin", true);          // true = incluir estado del optimizador

// Autenticado: flujo de claves en modo contador SHA-256 + tag, derivado de un secreto
// compilado en el .ex5. Ideal para distribuir un modelo que no deseas que sea
// leído o editado por accidente.
model.SaveWeightsSecure("model.sec", "tu-secreto", "etiqueta-modelo", true);
```

Sé preciso sobre lo que aporta la segunda opción. Evita la copia casual y la corrupción silenciosa, y falla ruidosamente si el archivo es modificado o abierto con el secreto o la etiqueta incorrectos. **No** detiene a alguien que descompile el ejecutable — la clave tiene que estar ahí para que el EA se ejecute — y ningún esquema dentro del proceso puede solucionar eso. La propia librería lo advierte una vez, la primera vez que se utiliza el almacenamiento seguro. Si tu modelo vale dinero real, mantenlo en un servidor bajo tu control.

---

## 9. Trampas comunes

- **Fugas del futuro (Look-ahead leakage):** divisiones aleatorias, normalizar sobre todos los datos o etiquetas que miran más allá del límite de separación.
- **Desajuste de características en vivo:** cualquier diferencia entre el código de características en entrenamiento y en tiempo real arruina silenciosamente las predicciones.
- **Desequilibrio de clases:** comprueba la distribución de etiquetas; considera un umbral más grande, pesos de clase o re-muestreo.
- **Sobreajuste a un solo régimen:** un modelo que funciona en un año de datos puede fallar en el siguiente. Utiliza walk-forward o validación cruzada purgada.
- **Tratar la precisión como rentabilidad:** la precisión de clasificación ignora spreads, deslizamiento (slippage) y tamaño de posición.
- **Asumir que ocurrió una división:** un margen de purga (purge gap) más ancho que tu contenedor de retención lo deja vacío y silencioso. Asegura el recuento de filas.

---

## 10. Cómo juzgar cualquier librería de ML en MQL5 — incluida esta

La comunidad de MQL5 no carece de código que dice "machine learning" en el título. Parte es bueno, parte es un perceptrón con un nombre confiado. No puedes distinguirlos por la descripción, así que utiliza criterios que sean verificables. Aplícalos a ForgeAI exactamente igual que a cualquier otra opción:

| Criterio | La pregunta que debes hacer | Cómo responde ForgeAI |
| --- | --- | --- |
| **Compila en tu versión** | ¿Construye con 0 errores en el terminal que usas actualmente? | `tools/ci/run_audits.ps1` compila cada suite y sale con código distinto de cero ante cualquier error o advertencia. |
| **Los gradientes están verificados independientemente** | ¿Se comprueba el backprop contra algo que no sea el mismo código? | `Audit04`: backprop verificado contra OLS / IRLS / Newton y una regla de la cadena derivada a mano. `Audit05` y `Audit09`: gradientes recurrentes contra diferencias finitas. |
| **Realmente aprende** | ¿Cae la pérdida en un dataset real no trivial? | `Audit02` y `Audit05` entrenan modelos y aseguran la trayectoria de pérdida. |
| **La validación no filtra** | ¿Están realmente implementados purga y embargo, o solo se mencionan? | `CPurgedKFold` y `CWalkForwardEngine`, ejercitados en `Audit03`, `Audit07` y `Audit10`. |
| **Los benchmarks son reproducibles** | ¿Se incluye el arnés de pruebas y muestra su propio hardware? | `Bench_Inference.mq5` imprime build, núcleos y RAM, y luego mide. |
| **Los números son rangos, no los mejores casos** | ¿Publican la dispersión? | `docs/benchmarks.md` publica tres ejecuciones: la inferencia densa abarca 1.20–1.58 µs, no "1.2 µs". |
| **Los fallos están documentados** | ¿Registra el changelog errores que encontró en sí misma? | Sí: puerta de reseteo GRU, promoción campeón/desafiante, anclas de replay buffer. |
| **La afirmación de seguridad es exacta** | ¿Dice "encriptado" y lo deja ahí? | Especifica modo contador SHA-256 + tag de autenticación, y advierte que no resiste a un `.ex5` descompilado. |
| **El alcance es honesto** | ¿Pretende reemplazar a PyTorch? | No. Modelos de CPU pequeños a medianos dentro del terminal; ONNX sigue siendo la respuesta adecuada para modelos grandes. |

### La evidencia detrás de esos criterios

MetaTrader 5 build 6230 x64, 2026-12-05. Cada fila es el propio veredicto de un programa, añadido por `AuditHarness.mqh` a `MQL5/Files/ForgeAI_Audit_Matrix.txt`; las trece suites se recompilaron con 0 errores y 0 advertencias en la build 6380 inmediatamente antes de la publicación.

![Comprobaciones ejecutadas por suite de auditoría](./img/fig05_audit_matrix.png)
*Figura 6 — 617 afirmaciones en doce suites de auditoría más el harness de benchmark: 617 pasadas, 0 fallidas, 1 advertencia documentada.*

| Suite | Comprobaciones | Lo que demuestra |
| --- | ---: | --- |
| `Audit01_Core` | 70 | Numérica de pérdidas, optimizadores y activaciones frente a valores en forma cerrada |
| `Audit02_Models` | 45 | Aprendizaje de extremo a extremo: la pérdida realmente cae y el modelo realmente se ajusta |
| `Audit03_Prod` | 90 | Ciclos de persistencia, motor de inferencia, pipeline de datos |
| `Audit04_External` | 21 | Backprop verificado contra OLS / IRLS / Newton y gradientes derivados a mano |
| `Audit05_Recurrent` | 9 | Gradientes BPTT de LSTM y GRU contra diferencias finitas |
| `Audit06_ConvAndFunctional` | 8 | Padding/stride de Conv1D y el modelo DAG funcional |
| `Audit07_FinancialML` | 14 | Sharpe, Sortino, drawdown, factor de beneficio, walk-forward, campeón/desafiante |
| `Audit08_v060` | 14 | LayerNorm, atención, schedulers de LR, recorte de gradientes, pesos de clase |
| `Audit09_Bidirectional` | 23 | Dimensiones y gradientes de BiLSTM/BiGRU en ambas direcciones |
| `Audit10_Coverage` | 141 | Normalizadores, escalador fuera de muestra, replay buffer, SQLite, CV purgado, persistencia autenticada |
| `Audit11_Database` | 91 | Memoria de operaciones, estadísticas por símbolo/temporalidad, migración de esquema |
| `Audit12_RuntimeOptimizer` | 76 | Definición de parámetros en tiempo de ejecución, guardias, promoción, rollback, margen |
| `Bench_Inference` | 15 | Latencia de inferencia congelada y afirmaciones de rendimiento |
| **Total** | **617** | **617 pasadas, 0 fallidas, 1 advertencia** |

La única advertencia es `Audit01`, y es la única advertencia en toda la matriz — la misma línea en cada una de sus ejecuciones. La comprobación entrena una capa de salida softmax y compara su gradiente analítico con uno numérico: los dos discrepan por encima de `1e-4`, porque `AF_SOFTMAX` dentro de `CDenseLayer` utiliza la derivada elemento a elemento `y*(1-y)` en lugar del jacobiano completo, por lo que la suite lo indica en lugar de pasar silenciosamente. Esa es una limitación documentada de una configuración que la librería no recomienda (la sección 5 explica la ruta soportada), no un defecto en la ruta soportada — y es exactamente el tipo de hallazgo que una suite que oculta advertencias habría descartado.

Las comprobaciones que cuentan son las que podrían fallar. `Audit04` compara el backpropagation de la librería contra mínimos cuadrados ordinarios resueltos por el método de Newton — un algoritmo independiente que no sabe nada de redes neuronales. Si los gradientes fueran incorrectos, esa suite lo diría. `Audit05` y `Audit09` comparan gradientes recurrentes contra diferencias finitas a `relErr < 1e-8` y `1e-6`.

### Qué apariencia tiene realmente la latencia

![Latencia de inferencia congelada, tres ejecuciones](./img/fig03_bench_latency.png)
*Figura 7 — Inferencia congelada por llamada. Los círculos representan las tres ejecuciones independientes; la barra es el rango publicado, porque un host Windows de escritorio no es un instrumento de laboratorio.*

![Rendimiento (throughput), las mismas tres ejecuciones](./img/fig04_bench_throughput.png)
*Figura 8 — Las mismas ejecuciones expresadas como rendimiento. Tres ejecuciones consecutivas del mismo binario se dispersan un 20–32%, por lo que el artículo cita rangos.*

Dos consecuencias para tu EA: las capas recurrentes cuestan aproximadamente **8–10×** la capa densa porque la proyección se aplica una vez por paso temporal, y las variantes bidireccionales cuestan aproximadamente **2×** su equivalente unidireccional. Si una ventana aplanada se adapta a tu problema, resulta más económica. A unas pocas decenas de microsegundos por llamada, ninguna de estas arquitecturas es el cuello de botella en un controlador `OnTick()` — la extracción de características, las copias de historial y la lógica de trading suelen serlo.

### ¿Por qué no usar simplemente ONNX?

MetaTrader 5 ejecuta modelos ONNX de forma nativa, y para un modelo congelado entrenado en otro lugar es la herramienta adecuada. ForgeAI existe porque tres cosas son imposibles con un gráfico ONNX congelado dentro del terminal:

1. **Entrenamiento in situ.** Sin pipeline de Python, sin paso de exportación, sin deriva de versiones entre el modelo que validaste y el que desplegaste. El EA se reentrena en un VPS donde solo MetaTrader está instalado.
2. **Aprendizaje continuo (Online learning).** `CAutoFeedback` y `CReplayBuffer` actualizan los pesos a partir de resultados reales en vivo. Un gráfico ONNX es inmutable por diseño; el aprendizaje continuo necesita el paso hacia atrás (backward pass), y ese paso es la parte que la inferencia ONNX no proporciona.
3. **Iteración dentro del Strategy Tester.** Puedes cambiar una capa y ver el efecto en una carrera walk-forward sin salir del terminal.

Si tu modelo ya está entrenado, es estático y es grande, usa ONNX. ForgeAI es para modelos que deseas entrenar, reentrenar y adaptar allí donde se ejecutan.

**Lo que ForgeAI deliberadamente no afirma.** No hace que una estrategia sea rentable por sí sola. No supera a PyTorch en modelos grandes. No tiene ruta por GPU. Su persistencia autenticada protege los archivos de modelo frente a copias casuales, no frente a alguien que descompile el ejecutable. Cada uno de esos límites está en el README y en los comentarios del código, porque un framework que oculta sus fronteras te está pidiendo que confíes en él en lugar de leerlo.

---

## Conclusión

Hemos construido un pipeline completo íntegramente dentro de MetaTrader 5: ingeniería de características, división respetuosa con el tiempo, un clasificador LSTM, evaluación honesta y un motor de inferencia congelado. El valor principal no reside en este modelo en particular, sino en el flujo de trabajo y la disciplina de validación.

La versión terminada de todo lo expuesto en este artículo se encuentra en `Include/ForgeAI/examples/MultiClassLSTM_EA.mq5` dentro del repositorio. Léelo, ejecútalo en el Strategy Tester y luego modifícalo — las características, el horizonte, el umbral. Ese es todo el propósito de un framework que puedes depurar paso a paso.

ForgeAI es código abierto (AGPLv3 / doble licencia) y está en desarrollo activo. Si encuentras un error, deseas una nueva capa o tienes benchmarks de tu hardware, las contribuciones y los issues son muy bienvenidos. Los informes de errores que vienen acompañados de un test que falla son lo más útil que puedes enviar.

**Repositorio:** https://github.com/ikhode/forgeai

---

## Reproduciendo este artículo

1. Extrae el release en `MQL5/Include/ForgeAI/` y `MQL5/Scripts/ForgeAI_Audit/`.
2. Compila `Audit01_Core.mq5` y confirma que todas las comprobaciones pasan en tu build.
3. Compila `examples/MultiClassLSTM_EA.mq5` (copiándolo previamente a `MQL5/Experts/`).
4. Ejecútalo en el Strategy Tester sobre EURUSD H1 con las entradas por defecto y lee el journal de `Experts`: la precisión, el baseline y el edge se imprimen allí.
5. Compila `Bench_Inference.mq5` y ejecútalo tres veces. Compara tu dispersión con la publicada en `docs/benchmarks.md`, y publica la hora de servidor y SLA si deseas que se añada.

## Adjuntos

| Archivo | Propósito |
| --- | --- |
| `include/ForgeAI` | La librería: capas, pérdidas, optimizadores, pipeline de datos, motor de inferencia |
| `scripts/ForgeAI_Audit` | Doce suites de auditoría más el arnés de benchmark |
| `experts/MultiClassLSTM_EA.mq5` | El EA terminado de este artículo, con protecciones SL/TP |

*Todos los archivos están también en el repositorio público en https://github.com/ikhode/forgeai.*
