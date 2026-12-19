//+------------------------------------------------------------------+
//|                                                   Normalizer.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai       |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_NORMALIZER_MQH
#define FORGEAI_NORMALIZER_MQH

//+------------------------------------------------------------------+
//|  Normalizer.mqh — Min-Max and Z-Score normalisation              |
//|  Fit() valida n > 0: con serie vacía los transformadores quedan   |
//|  en identidad en lugar de dividir por cero.                       |
//+------------------------------------------------------------------+
class CMinMaxNormalizer {
private:
   double m_min, m_max, m_range;
   bool   m_fitted;
public:
   CMinMaxNormalizer() : m_min(0.0), m_max(0.0), m_range(1.0), m_fitted(false) {}

   bool Fit(const double &data[], int n) {
      if(n <= 0 || ArraySize(data) < n) { m_min=0.0; m_max=0.0; m_range=1.0; m_fitted=false; return false; }
      m_min=data[0]; m_max=data[0];
      for(int i=1; i<n; i++) { if(data[i]<m_min) m_min=data[i]; if(data[i]>m_max) m_max=data[i]; }
      m_range=(m_max-m_min<1e-15)?1.0:m_max-m_min;
      m_fitted=true;
      return true;
   }
   double Transform(double x) const { return (x-m_min)/m_range; }
   double InvTransform(double x) const { return x*m_range+m_min; }
   void   TransformArray(double &data[], int n) { if(n<0) n=0; for(int i=0; i<n && i<ArraySize(data); i++) data[i]=Transform(data[i]); }
   bool   IsFitted() const { return m_fitted; }
   double Min() const { return m_min; }
   double Max() const { return m_max; }
};

class CZScoreNormalizer {
private:
   double m_mean, m_std;
   bool   m_fitted;
public:
   CZScoreNormalizer() : m_mean(0.0), m_std(1.0), m_fitted(false) {}

   bool Fit(const double &data[], int n) {
      if(n <= 0 || ArraySize(data) < n) { m_mean=0.0; m_std=1.0; m_fitted=false; return false; }
      m_mean=0; for(int i=0; i<n; i++) m_mean+=data[i]; m_mean/=n;
      double var=0; for(int i=0; i<n; i++) var+=(data[i]-m_mean)*(data[i]-m_mean);
      m_std=MathSqrt(var/n);
      if(m_std < 1e-15) m_std = 1.0;   // serie constante: identidad
      m_fitted=true;
      return true;
   }
   double Transform(double x) const { return (x-m_mean)/m_std; }
   double InvTransform(double x) const { return x*m_std+m_mean; }
   bool   IsFitted() const { return m_fitted; }
   double Mean() const { return m_mean; }
   double Std()  const { return m_std; }
};

//+------------------------------------------------------------------+
//| CMultiZScoreNormalizer — Contenedor de Z-Scores para vectores    |
//| multi-característica.                                           |
//+------------------------------------------------------------------+
class CMultiZScoreNormalizer {
private:
   CZScoreNormalizer m_norms[];
   int               m_count;
public:
   CMultiZScoreNormalizer() : m_count(0) {}

   void Init(int count)
   {
      m_count = MathMax(0, count);
      ArrayResize(m_norms, m_count);
   }

   bool Fit(int idx, const double &data[], int n)
   {
      if(idx < 0 || idx >= m_count) return false;
      return m_norms[idx].Fit(data, n);
   }

   double Transform(int idx, double val) const
   {
      if(idx < 0 || idx >= m_count || !m_norms[idx].IsFitted()) return val;
      return m_norms[idx].Transform(val);
   }

   bool IsFitted(int idx) const
   {
      if(idx < 0 || idx >= m_count) return false;
      return m_norms[idx].IsFitted();
   }

   double Mean(int idx) const { return (idx >= 0 && idx < m_count) ? m_norms[idx].Mean() : 0.0; }
   double Std(int idx)  const { return (idx >= 0 && idx < m_count) ? m_norms[idx].Std() : 1.0; }
};

#endif
