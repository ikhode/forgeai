# Guía de Inicio Rápido — ForgeAI (v0.9.0-rc1)

**Native Machine Learning Infrastructure for MQL5**
*De Cero a tu Primer Expert Advisor con Red Neuronal en menos de 10 minutos.*

---

## 📋 Requisitos Previos
- **MetaTrader 5** (Build 4000 o superior recomendado, arquitectura x64).
- Terminal MetaTrader 5 y MetaEditor 5 activos.

---

## ⚡ 1. Instalación (30 segundos)

1. Descarga el paquete oficial o copia la carpeta `ForgeAI/` dentro de tu directorio de inclusión de MetaTrader 5:
   ```text
   MQL5/Include/ForgeAI/
   ```
2. Incluye el framework principal en tu código MQL5:
   ```mql5
   #include <ForgeAI/ForgeAI.mqh>
   ```

---

## 🛠️ 2. Flujo de Trabajo en 4 Pasos

### Paso 1: Definir y Normalizar las Características de Mercado
ForgeAI incluye normalizadores seguros fuera de muestra (`COutOfSampleScaler`, `CMinMaxNormalizer`, `CZScoreNormalizer`) para escalar precios e indicadores sin sesgo futuro.

```mql5
#include <ForgeAI/ForgeAI.mqh>

void ExtractFeatures(vector &outFeatures)
{
   const int timesteps = 10;
   const int numFeatures = 4; // Returns, RSI, Body Ratio, Volume
   outFeatures.Init((ulong)(timesteps * numFeatures));

   MqlRates rates[];
   ArraySetAsSeries(rates, true);
   CopyRates(_Symbol, _Period, 0, timesteps + 10, rates);

   CMinMaxNormalizer normalizer;
   double closes[];
   ArrayResize(closes, timesteps + 10);
   for(int i = 0; i < timesteps + 10; i++) closes[i] = rates[i].close;
   normalizer.Fit(closes, timesteps + 10);

   ulong vIdx = 0;
   for(int i = 0; i < timesteps; i++) {
      outFeatures[vIdx++] = normalizer.Transform(rates[i].close);
      outFeatures[vIdx++] = (rates[i].close - rates[i+1].close) / (rates[i+1].close + 1e-8);
      outFeatures[vIdx++] = (rates[i].close - rates[i].open) / (rates[i].high - rates[i].low + 1e-8);
      outFeatures[vIdx++] = (double)rates[i].tick_volume / 1000.0;
   }
}
```

---

### Paso 2: Construir la Arquitectura de la Red Neuronal
Soporta capas Densas, Recurrentes (**LSTM**, **GRU** con BPTT), Convolucionales 1D (**Conv1D**), **LayerNorm**, y **Self-Attention 1D**.

```mql5
CSequential *BuildNeuralModel()
{
   CSequential *model = new CSequential();

   // 1. Capa Recurrente LSTM con BPTT
   model.Add(new CLSTMLayer(16, 10, 4, false, INIT_GLOROT_UNIFORM, "lstm1"));

   // 2. Capa de Normalización e Interconexión Densa
   model.Add(new CLayerNorm(1e-5, "norm1"));
   model.Add(new CDenseLayer(16, AF_RELU, INIT_GLOROT_UNIFORM, "dense1"));

   // 3. Salida Multiclase 3-Estados (COMPRA, VENTA, ESPERA) con Softmax
   model.Add(new CDenseLayer(3, AF_LINEAR, INIT_GLOROT_UNIFORM, "output_logits"));
   model.Add(new CSoftmaxLayer("softmax_head"));

   // 4. Compilación con Adam, Categorical Cross Entropy y Métrica
   model.Compile(new CAdam(0.005), new CCategoricalCrossEntropy(), new CCategoricalAccuracy());
   model.Build(40); // 10 timesteps x 4 features

   return model;
}
```

---

### Paso 3: Congelar el Modelo en el Motor de Inferencia (`CInferenceEngine`)
Para utilizar el modelo dentro de `OnTick()` con latencia de microsegundos y asignación ligera, congelamos la red en `CInferenceEngine` (1,2–1,6 µs para un MLP denso; 11–27 µs para modelos recurrentes — ver `docs/benchmarks.md`).

```mql5
CInferenceEngine g_engine;

int OnInit()
{
   CSequential *model = BuildNeuralModel();
   
   if(!g_engine.Freeze(model)) {
      Print("Error congelando el modelo en CInferenceEngine!");
      return INIT_FAILED;
   }
   
   PrintFormat("ForgeAI %s inicializado correctamente.", FORGEAI_VERSION_STRING);
   return INIT_SUCCEEDED;
}
```

---

### Paso 4: Ejecución Nativa en `OnTick()`
Ejecución de predicciones en tiempo real y disparo de señales de trading:

```mql5
#include <Trade/Trade.mqh>
CTrade g_trade;

void OnTick()
{
   vector features;
   ExtractFeatures(features);

   vector probs;
   if(g_engine.PredictFastVector(features, probs)) {
      double pBuy  = probs[0];
      double pSell = probs[1];
      double pHold = probs[2];

      if(pBuy > 0.60 && PositionsTotal() == 0) {
         g_trade.Buy(0.01, _Symbol, SymbolInfoDouble(_Symbol, SYMBOL_ASK), 0, 0, "ForgeAI Buy");
      }
      else if(pSell > 0.60 && PositionsTotal() == 0) {
         g_trade.Sell(0.01, _Symbol, SymbolInfoDouble(_Symbol, SYMBOL_BID), 0, 0, "ForgeAI Sell");
      }
   }
}
```

---

## 📈 3. Herramientas Cuantitativas Financieras
ForgeAI incluye herramientas avanzadas para evitar el sobreajuste (overfitting) y las fugas de datos temporales (data leakage):

1. **`CPurgedKFold`**: Validación cruzada purged con ventana embargo para series temporales financieras.
2. **`CWalkForwardEngine`**: Motor de simulación Walk-Forward Out-of-Sample.
3. **`CFeatureImportance`**: Importancia de características mediante permutación sin sesgo.
4. **`CSharpeRatio`, `CSortinoRatio`, `CMaxDrawdown`, `CProfitFactor`**: Métricas de evaluación orientadas al trading cuantitativo.

---

## 📚 Más Recursos y Ejemplos
- **Ejemplo Multiclase Completo**: `examples/MultiClassLSTM_EA.mq5` (copia el archivo a `MQL5/Experts/` para compilarlo como EA)
- **Generador Visual Web**: Abre `website/index.html` para diseñar arquitecturas de red y exportar código MQL5 / JSON.
- **Suite de Auditoría**: Ejecuta `Scripts/ForgeAI_Audit/Audit01_Core.mq5` a `Audit13_Vision2D.mq5` (mÃ¡s `Bench_Inference.mq5`) para validar la precisión matemática.
