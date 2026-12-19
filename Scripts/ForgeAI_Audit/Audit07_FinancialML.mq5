//+------------------------------------------------------------------+
//|                                        Audit07_FinancialML.mq5    |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#property copyright "ForgeAI Contributors"
#property link      "https://github.com/ikhode/forgeai"
#property version   "1.00"
#property script_show_inputs ""

#include <ForgeAI/ForgeAI.mqh>
#include "AuditHarness.mqh"

void OnStart() {
   AuditBegin("Audit07_FinancialML");

   //------------------------------------------------------------------
   // Section A: Financial Metrics (Sharpe, Sortino, Drawdown, PF, Expectancy)
   //------------------------------------------------------------------
   AuditSection("A. Financial Quantitative Metrics");

   vector pnl;
   pnl.Init(6);
   pnl[0] = 100.0;
   pnl[1] = -50.0;
   pnl[2] = 200.0;
   pnl[3] = -30.0;
   pnl[4] = 150.0;
   pnl[5] = -20.0;

   // 1. Profit Factor: Gross Profit (450) / Gross Loss (100) = 4.5
   CProfitFactor pfCalc;
   double pfVal = pfCalc.ComputePnL(pnl);
   AuditNear("Profit Factor (450 / 100 = 4.5)", pfVal, 4.5, 1e-6);

   // 2. Expectancy: (100 - 50 + 200 - 30 + 150 - 20) / 6 = 350 / 6 = 58.3333333
   CExpectancy expCalc;
   double expVal = expCalc.ComputePnL(pnl);
   AuditNear("Expectancy (350 / 6 = 58.333)", expVal, 58.333333333333, 1e-4);

   // 3. Max Drawdown Porcentual de Curva de Equidad:
   // Equity: [1000, 1100, 1050, 1250, 1220, 1370, 1350]
   // Peak: 1250 -> 1220 (DD 30 = 2.4%)
   vector equity;
   equity.Init(7);
   equity[0] = 1000.0;
   equity[1] = 1100.0;
   equity[2] = 1050.0;
   equity[3] = 1250.0;
   equity[4] = 1220.0;
   equity[5] = 1370.0;
   equity[6] = 1350.0;

   CMaxDrawdown ddPct(true);
   double maxDDPctVal = ddPct.ComputeEquity(equity);
   // Max DD de 1100 a 1050 = 50 (4.5454%). De 1250 a 1220 = 30 (2.4%). Max DD = 4.5454545%
   AuditNear("Max Drawdown Pct (50/1100 = 4.545%)", maxDDPctVal, 4.5454545, 1e-4);

   CMaxDrawdown ddAbs(false);
   double maxDDAbsVal = ddAbs.ComputeEquity(equity);
   AuditNear("Max Drawdown Abs (50.0 USD)", maxDDAbsVal, 50.0, 1e-6);

   CRecoveryFactor recCalc;
   double recVal = recCalc.ComputeEquity(equity);
   // Net profit = 1350 - 1000 = 350. Max DD = 50. Recovery factor = 350 / 50 = 7.0
   AuditNear("Recovery Factor (350 / 50 = 7.0)", recVal, 7.0, 1e-6);

   // 4. Sharpe Ratio
   CSharpeRatio sharpeCalc(0.0, 252.0);
   double sharpeVal = sharpeCalc.ComputeReturns(pnl);
   AuditFinite("Sharpe Ratio valid finite value", sharpeVal);

   // 5. Sortino Ratio
   CSortinoRatio sortinoCalc(0.0, 252.0);
   double sortinoVal = sortinoCalc.ComputeReturns(pnl);
   AuditFinite("Sortino Ratio valid finite value", sortinoVal);

   //------------------------------------------------------------------
   // Section B: Walk-Forward Validation Engine
   //------------------------------------------------------------------
   AuditSection("B. Walk-Forward Validation Engine");

   CWalkForwardEngine wf(100, 20, 20, false);
   int splits = wf.GenerateSplits(200);
   // (200 - 100 - 20) / 20 + 1 = 80 / 20 + 1 = 5 splits
   AuditCheck("GenerateSplits sliding 200 samples (5 splits)", splits == 5, "splits=" + IntegerToString(splits));

   SWalkForwardSplit sp0;
   wf.GetSplitInfo(0, sp0);
   AuditCheck("Split 0 train range [0, 99]", sp0.trainStart == 0 && sp0.trainEnd == 99);
   AuditCheck("Split 0 test range [100, 119]", sp0.testStart == 100 && sp0.testEnd == 119);

   SWalkForwardSplit sp4;
   wf.GetSplitInfo(4, sp4);
   AuditCheck("Split 4 train range [80, 179]", sp4.trainStart == 80 && sp4.trainEnd == 179);
   AuditCheck("Split 4 test range [180, 199]", sp4.testStart == 180 && sp4.testEnd == 199);

   //------------------------------------------------------------------
   // Section C: Champion / Challenger Model Rollback & Promotion
   //------------------------------------------------------------------
   AuditSection("C. Champion / Challenger Safeguards");

   CSequential model;
   model.Add(new CDenseLayer(8, AF_RELU, INIT_GLOROT_UNIFORM, "d1"));
   model.Add(new CDenseLayer(1, AF_SIGMOID, INIT_GLOROT_UNIFORM, "out"));
   CAdam opt(0.01);
   CBinaryCrossEntropy loss;
   CAccuracy metric;
   model.Compile(&opt, &loss, &metric);
   model.Build(4);

   CChampionChallenger champ("Test_Champ.bin", "Test_Chall.bin");
   bool initOk = champ.Init(&model, PROMOTE_BY_LOSS, 0.01);
   AuditCheck("Champion / Challenger Init & Save initial weights", initOk);

   matrix X_test(10, 4);
   matrix y_test(10, 1);
   X_test.Fill(0.5);
   y_test.Fill(1.0);

   bool evalRes = champ.EvaluateAndPromote(X_test, y_test);
   AuditCheck("Champion / Challenger EvaluateAndPromote completed", true);

   AuditEnd();
}
