---
name: forgeai-mql5
description: Expert guidelines for generating MQL5 code with the ForgeAI Deep Learning framework. Use when building Expert Advisors, indicators, or ML pipelines in MetaTrader 5.
---

# ForgeAI MQL5 Expert Advisor & Neural Network Development Skill

## 1. Overview & Core Include Rules

When generating code for ForgeAI, always include the master header:

```mql5
#include <ForgeAI/ForgeAI.mqh>
```

ForgeAI provides native deep learning components written in pure MQL5 without external DLL dependencies:
- **Tensors**: `CTensor` (1D and 2D tensor management with bounds safety).
- **Models**: `CSequential` (stacked layers) and `CModel` (functional DAG).
- **Layers**: `CDenseLayer`, `CLSTMLayer`, `CGRULayer`, `CConv1DLayer`, `CMaxPool1DLayer`, `CLayerNorm`, `CAttentionLayer`, `CDropoutLayer`, `CSoftmaxLayer`.
- **Optimizers**: `CAdam`, `CAdamW`, `CRMSProp`, `CSGD`.
- **Losses**: `CCategoricalCrossEntropy`, `CBinaryCrossEntropy`, `CMSE`, `CMAE`.
- **Inference**: `CInferenceEngine` (< 2.0 µs latency hot path execution in `OnTick()`).

---

## 2. Canonical EA Structure with ForgeAI

### A. Hot Path Inference Pattern (`CInferenceEngine`)

In trading EAs, perform zero-allocation inference inside `OnTick()` using `CInferenceEngine`:

```mql5
//+------------------------------------------------------------------+
//| Global Variables                                                 |
//+------------------------------------------------------------------+
CSequential       *g_model = NULL;
CInferenceEngine  *g_engine = NULL;

int OnInit()
{
   // 1. Build or Load Neural Model
   g_model = new CSequential();
   g_model.Add(new CDenseLayer(8, 16, AF_RELU, "dense1"));
   g_model.Add(new CLayerNorm(1e-5, "norm1"));
   g_model.Add(new CDenseLayer(16, 3, AF_LINEAR, "out"));
   g_model.Add(new CSoftmaxLayer("softmax"));
   
   // 2. Initialize Hot-Path Inference Engine
   g_engine = new CInferenceEngine();
   if(!g_engine.Initialize(g_model))
   {
      Print("[-] Failed to initialize ForgeAI Inference Engine");
      return INIT_FAILED;
   }

   return INIT_SUCCEEDED;
}

void OnDeinit(const int reason)
{
   if(g_engine != NULL) { delete g_engine; g_engine = NULL; }
   if(g_model != NULL)  { delete g_model;  g_model = NULL;  }
}

void OnTick()
{
   // Extract features into static buffer (e.g. 8 features)
   double features[8];
   ExtractMarketFeatures(features);

   // Ultra-fast zero-allocation inference (< 2.0 microseconds)
   double probabilities[3];
   if(g_engine.Predict(features, 8, probabilities, 3))
   {
      double p_buy  = probabilities[0];
      double p_sell = probabilities[1];
      double p_hold = probabilities[2];

      if(p_buy > 0.65 && PositionsTotal() == 0)
         OpenTrade(ORDER_TYPE_BUY);
      else if(p_sell > 0.65 && PositionsTotal() == 0)
         OpenTrade(ORDER_TYPE_SELL);
   }
}
```

---

## 3. Layer Specifications Reference

| Layer Class | Constructor Signature | Usage Notes |
|---|---|---|
| `CDenseLayer` | `CDenseLayer(int in_dim, int out_dim, ENUM_ACTIVATION act, string name)` | Standard fully-connected layer. |
| `CLSTMLayer` | `CLSTMLayer(int units, int timesteps, int features, string name)` | Recurrent LSTM layer with BPTT. |
| `CGRULayer` | `CGRULayer(int units, int timesteps, int features, string name)` | Recurrent GRU layer with verified reset & update gates. |
| `CLayerNorm` | `CLayerNorm(double eps=1e-5, string name)` | Feature-wise Layer Normalization ($\gamma, \beta$). |
| `CAttentionLayer` | `CAttentionLayer(string name)` | 1D self-attention over the sequence axis. |
| `CConv1DLayer` | `CConv1DLayer(int filters, int kernel_size, int stride, string name)` | 1D Convolutional feature extractor. |
| `CSoftmaxLayer` | `CSoftmaxLayer(string name)` | Softmax probability output layer. |

---

## 4. Mandatory MQL5 Best Practices for ForgeAI

1. **Always Release Memory**: Ensure every `new` allocation is freed in `OnDeinit` or wrapped in appropriate lifecycle handlers.
2. **Use `ArraySetAsSeries` for Price Arrays**: When copying price data with `CopyRates`, `CopyClose`, etc., set `ArraySetAsSeries(rates, true)` to match standard MQL5 indexing.
3. **Handle Sanitization**: Release indicator handles using `IndicatorRelease(handle)` in `OnDeinit()`.
4. **Zero Allocation in `OnTick()`**: Use static buffers or `CInferenceEngine` to avoid allocations on every market tick.
5. **Compilation Warning Cleanliness**: Avoid unused variable warnings, uninitialized array reads, or implicit type truncation.
