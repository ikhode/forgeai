//+------------------------------------------------------------------+
//|                                                      MathOps.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_MATHOPS_MQH
#define FORGEAI_MATHOPS_MQH

#define FORGEAI_EPSILON 1e-8
#define FORGEAI_HUGE_VAL 1e15

//+------------------------------------------------------------------+
//| Funciones de Estabilidad Numérica y Prevención de NaN / Inf     |
//+------------------------------------------------------------------+
// SafeDiv: returns 0 when the denominator is below eps. A previous version
// returned a/(sign*eps) (~1e8 for eps=1e-8), which turned a near-zero
// denominator into an enormous gradient instead of a bounded value.
inline double SafeDiv(const double a, const double b, const double eps = FORGEAI_EPSILON) {
   if(MathAbs(b) < eps) return 0.0;
   return a / b;
}

inline double SafeClamp(const double val, const double minVal, const double maxVal) {
   if(!MathIsValidNumber(val)) return minVal;
   return MathMax(minVal, MathMin(maxVal, val));
}

inline double SanitizeValue(const double val, const double fallback = 0.0) {
   return MathIsValidNumber(val) ? val : fallback;
}

inline bool SanitizeVector(vector &v, const double fallback = 0.0) {
   bool hadInvalid = false;
   ulong size = v.Size();
   for(ulong i = 0; i < size; i++) {
      if(!MathIsValidNumber(v[i])) {
         v[i] = fallback;
         hadInvalid = true;
      }
   }
   return hadInvalid;
}

inline bool SanitizeMatrix(matrix &m, const double fallback = 0.0) {
   bool hadInvalid = false;
   ulong rows = m.Rows();
   ulong cols = m.Cols();
   for(ulong r = 0; r < rows; r++) {
      for(ulong c = 0; c < cols; c++) {
         if(!MathIsValidNumber(m[r][c])) {
            m[r][c] = fallback;
            hadInvalid = true;
         }
      }
   }
   return hadInvalid;
}

//+------------------------------------------------------------------+
//| Softmax y Log-Sum-Exp Numéricamente Estables                     |
//+------------------------------------------------------------------+
inline void SafeSoftmax(const vector &x, vector &out) {
   ulong n = x.Size();
   if(n == 0) { out.Resize(0); return; }
   out.Resize(n);

   double maxVal = x[0];
   for(ulong i = 1; i < n; i++) {
      if(x[i] > maxVal) maxVal = x[i];
   }
   if(!MathIsValidNumber(maxVal)) maxVal = 0.0;

   double sumExp = 0.0;
   for(ulong i = 0; i < n; i++) {
      double val = MathExp(SafeClamp(x[i] - maxVal, -700.0, 700.0));
      out[i] = val;
      sumExp += val;
   }

   sumExp = MathMax(sumExp, FORGEAI_EPSILON);
   for(ulong i = 0; i < n; i++) {
      out[i] /= sumExp;
   }
}

inline double SafeLogSumExp(const vector &x) {
   ulong n = x.Size();
   if(n == 0) return 0.0;

   double maxVal = x[0];
   for(ulong i = 1; i < n; i++) {
      if(x[i] > maxVal) maxVal = x[i];
   }
   if(!MathIsValidNumber(maxVal)) return 0.0;

   double sumExp = 0.0;
   for(ulong i = 0; i < n; i++) {
      sumExp += MathExp(SafeClamp(x[i] - maxVal, -700.0, 700.0));
   }
   return maxVal + MathLog(MathMax(sumExp, FORGEAI_EPSILON));
}

//+------------------------------------------------------------------+
//| Funciones de Activación Numéricamente Estables                   |
//+------------------------------------------------------------------+
inline double ActGELU(const double x) {
   // Aproximación rápida GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
   double x3 = x * x * x;
   double inner = 0.7978845608028654 * (x + 0.044715 * x3);
   return 0.5 * x * (1.0 + MathTanh(SafeClamp(inner, -30.0, 30.0)));
}

inline double ActSwish(const double x, const double beta = 1.0) {
   double sig = 1.0 / (1.0 + MathExp(-SafeClamp(beta * x, -500.0, 500.0)));
   return x * sig;
}

inline double ActLeakyReLU(const double x, const double alpha = 0.01) {
   return (x >= 0.0) ? x : (alpha * x);
}

inline double ActELU(const double x, const double alpha = 1.0) {
   return (x >= 0.0) ? x : alpha * (MathExp(SafeClamp(x, -500.0, 500.0)) - 1.0);
}

//+------------------------------------------------------------------+
//| Control de Semilla Numérica Determinista                        |
//+------------------------------------------------------------------+
static uint g_forgeai_seed = 42;

inline void ForgeAI_SetSeed(uint seed) {
   g_forgeai_seed = (seed == 0) ? 1 : seed;
   MathSrand(g_forgeai_seed);
}

inline double ForgeAI_RandomUniform(double minVal = 0.0, double maxVal = 1.0) {
   double r = (double)MathRand() / 32767.0;
   return minVal + r * (maxVal - minVal);
}

inline double ForgeAI_RandomNormal(double mean = 0.0, double stddev = 1.0) {
   // Transformación Box-Muller para distribución normal exacta
   double u1 = MathMax((double)MathRand() / 32767.0, 1e-10);
   double u2 = (double)MathRand() / 32767.0;
   double z0 = MathSqrt(-2.0 * MathLog(u1)) * MathCos(2.0 * M_PI * u2);
   return mean + z0 * stddev;
}

#endif
