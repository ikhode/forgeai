//+------------------------------------------------------------------+
//|                                             FinancialMetrics.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_FINANCIALMETRICS_MQH
#define FORGEAI_FINANCIALMETRICS_MQH

#include "BaseMetric.mqh"
#include "../core/MathOps.mqh"

//+------------------------------------------------------------------+
//| CSharpeRatio — Annualized Sharpe Ratio                           |
//| Computa el ratio Sharpe a partir de un vector de retornos/PnLs   |
//+------------------------------------------------------------------+
class CSharpeRatio : public CBaseMetric {
private:
   double m_riskFreeRate;
   double m_annualPeriods;

public:
   CSharpeRatio(double riskFreeRate = 0.0, double annualPeriods = 252.0)
      : m_riskFreeRate(riskFreeRate), m_annualPeriods(annualPeriods) {}

   virtual double Compute(const vector &returns, const vector &targetUnused) {
      return ComputeReturns(returns);
   }

   double ComputeReturns(const vector &returns) const {
      ulong n = returns.Size();
      if(n < 2) return 0.0;

      double mean = returns.Mean();
      double sumSq = 0.0;
      for(ulong i = 0; i < n; i++) {
         double diff = returns[i] - mean;
         sumSq += diff * diff;
      }
      double stdDev = MathSqrt(sumSq / (double)(n - 1));
      if(stdDev <= FORGEAI_EPSILON) return 0.0;

      double periodRiskFree = m_riskFreeRate / m_annualPeriods;
      double excessReturn = mean - periodRiskFree;
      return (excessReturn / stdDev) * MathSqrt(m_annualPeriods);
   }

   virtual string Name() const { return "sharpe_ratio"; }
};

//+------------------------------------------------------------------+
//| CSortinoRatio — Downside Risk-Adjusted Return Ratio              |
//| Evalua la rentabilidad ajustada por la desviacion a la baja      |
//+------------------------------------------------------------------+
class CSortinoRatio : public CBaseMetric {
private:
   double m_targetReturn;
   double m_annualPeriods;

public:
   CSortinoRatio(double targetReturn = 0.0, double annualPeriods = 252.0)
      : m_targetReturn(targetReturn), m_annualPeriods(annualPeriods) {}

   virtual double Compute(const vector &returns, const vector &targetUnused) {
      return ComputeReturns(returns);
   }

   double ComputeReturns(const vector &returns) const {
      ulong n = returns.Size();
      if(n < 2) return 0.0;

      double mean = returns.Mean();
      double downsideSumSq = 0.0;
      ulong downsideCount = 0;

      for(ulong i = 0; i < n; i++) {
         if(returns[i] < m_targetReturn) {
            double diff = returns[i] - m_targetReturn;
            downsideSumSq += diff * diff;
            downsideCount++;
         }
      }

      if(downsideCount == 0 || downsideSumSq <= FORGEAI_EPSILON) return 0.0;
      double downsideDev = MathSqrt(downsideSumSq / (double)n);

      double excessReturn = mean - (m_targetReturn / m_annualPeriods);
      return (excessReturn / downsideDev) * MathSqrt(m_annualPeriods);
   }

   virtual string Name() const { return "sortino_ratio"; }
};

//+------------------------------------------------------------------+
//| CMaxDrawdown — Maximum Peak-to-Trough Drawdown                   |
//| Computa el Maximo Drawdown Porcentual o Absoluto de una curva    |
//+------------------------------------------------------------------+
class CMaxDrawdown : public CBaseMetric {
private:
   bool m_percentage;

public:
   CMaxDrawdown(bool percentage = true) : m_percentage(percentage) {}

   virtual double Compute(const vector &equityCurve, const vector &targetUnused) {
      return ComputeEquity(equityCurve);
   }

   double ComputeEquity(const vector &equity) const {
      ulong n = equity.Size();
      if(n < 2) return 0.0;

      double peak = equity[0];
      double maxDD = 0.0;

      for(ulong i = 0; i < n; i++) {
         if(equity[i] > peak) {
            peak = equity[i];
         }
         double dd = peak - equity[i];
         if(m_percentage && peak > FORGEAI_EPSILON) {
            dd = (dd / peak) * 100.0;
         }
         if(dd > maxDD) {
            maxDD = dd;
         }
      }
      return maxDD;
   }

   virtual string Name() const { return m_percentage ? "max_drawdown_pct" : "max_drawdown_abs"; }
};

//+------------------------------------------------------------------+
//| CProfitFactor — Ratio de Ganancia Bruta / Loss Bruta             |
//+------------------------------------------------------------------+
class CProfitFactor : public CBaseMetric {
public:
   virtual double Compute(const vector &pnlVector, const vector &targetUnused) {
      return ComputePnL(pnlVector);
   }

   double ComputePnL(const vector &pnl) const {
      ulong n = pnl.Size();
      if(n == 0) return 0.0;

      double grossProfit = 0.0;
      double grossLoss = 0.0;

      for(ulong i = 0; i < n; i++) {
         if(pnl[i] > 0.0) grossProfit += pnl[i];
         else if(pnl[i] < 0.0) grossLoss += MathAbs(pnl[i]);
      }

      if(grossLoss <= FORGEAI_EPSILON) return (grossProfit > 0.0) ? 999.0 : 0.0;
      return grossProfit / grossLoss;
   }

   virtual string Name() const { return "profit_factor"; }
};

//+------------------------------------------------------------------+
//| CExpectancy — Esperanza Matematica por Operacion                 |
//+------------------------------------------------------------------+
class CExpectancy : public CBaseMetric {
public:
   virtual double Compute(const vector &pnlVector, const vector &targetUnused) {
      return ComputePnL(pnlVector);
   }

   double ComputePnL(const vector &pnl) const {
      ulong n = pnl.Size();
      if(n == 0) return 0.0;
      return pnl.Mean();
   }

   virtual string Name() const { return "expectancy"; }
};

//+------------------------------------------------------------------+
//| CRecoveryFactor — Total Net Profit / Maximum Drawdown            |
//+------------------------------------------------------------------+
class CRecoveryFactor : public CBaseMetric {
public:
   virtual double Compute(const vector &equityCurve, const vector &targetUnused) {
      return ComputeEquity(equityCurve);
   }

   double ComputeEquity(const vector &equity) const {
      ulong n = equity.Size();
      if(n < 2) return 0.0;

      double netProfit = equity[n - 1] - equity[0];
      CMaxDrawdown ddCalc(false);
      double maxDD = ddCalc.ComputeEquity(equity);

      if(maxDD <= FORGEAI_EPSILON) return (netProfit > 0.0) ? 999.0 : 0.0;
      return netProfit / maxDD;
   }

   virtual string Name() const { return "recovery_factor"; }
};

#endif

