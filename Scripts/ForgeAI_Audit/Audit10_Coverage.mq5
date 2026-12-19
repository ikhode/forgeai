//+------------------------------------------------------------------+
//|                                          Audit10_Coverage.mq5    |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai       |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
//  AUDIT-10 closes the modules that had no suite of their own:
//  normalizers, out-of-sample scaler, data utilities, inference engine,
//  replay buffer, champion/challenger, SQLite persistence, purged CV,
//  walk-forward splits, LR schedulers, checkpoint callback, financial
//  metrics, categorical metrics and secure model persistence.
//
//  Every check is deterministic: MathSrand is seeded and no assertion
//  depends on the random stream except the ones that only require a
//  permutation to be a permutation.
//+------------------------------------------------------------------+
#include <ForgeAI/ForgeAI.mqh>
#include "AuditHarness.mqh"

//+------------------------------------------------------------------+
//| Helpers                                                          |
//+------------------------------------------------------------------+
CSequential *BuildMLP(const int inputSize, const int hidden, const double lr = 0.02) {
   CSequential *m = new CSequential();
   m.SetVerbose(false);
   m.Add(new CDenseLayer(hidden, AF_TANH, INIT_GLOROT_UNIFORM, "hidden"));
   m.Add(new CDenseLayer(1, AF_LINEAR, INIT_GLOROT_UNIFORM, "out"));
   m.Compile(new CAdam(lr), new CMSE());
   m.Build(inputSize);
   return m;
}

matrix MakeLinearProblem(const int n, const int features, matrix &y) {
   matrix X;
   X.Init((ulong)n, (ulong)features);
   y.Init((ulong)n, 1);
   for(int i = 0; i < n; i++) {
      double target = 0.0;
      for(int j = 0; j < features; j++) {
         double v = (double)((i + 1) * (j + 2)) / 100.0;
         X[i][j] = v;
         target += v;
      }
      y[i][0] = target;
   }
   return X;
}

double SampleStd(const vector &v) {
   ulong n = v.Size();
   if(n < 2) return 0.0;
   double mean = 0.0;
   for(ulong i = 0; i < n; i++) mean += v[i];
   mean /= (double)n;
   double sum = 0.0;
   for(ulong i = 0; i < n; i++) { double d = v[i] - mean; sum += d * d; }
   return MathSqrt(sum / (double)(n - 1));
}

bool OutputsEqual(CSequential *a, CSequential *b, const matrix &X, const double tol) {
   for(ulong r = 0; r < X.Rows(); r++) {
      vector oa, ob;
      a.Predict(X.Row(r), oa);
      b.Predict(X.Row(r), ob);
      if(oa.Size() != ob.Size()) return false;
      for(ulong k = 0; k < oa.Size(); k++)
         if(MathAbs(oa[k] - ob[k]) > tol) return false;
   }
   return true;
}

//+------------------------------------------------------------------+
//| A. Normalizers                                                   |
//+------------------------------------------------------------------+
void Audit_Normalizers() {
   AuditSection("A Normalizers");

   double data[5] = {1.0, 2.0, 3.0, 4.0, 5.0};
   CMinMaxNormalizer mm;
   AuditCheck("MinMax.Fit accepts 5 samples", mm.Fit(data, 5));
   AuditNear("MinMax.Transform(mid) = 0.5", mm.Transform(3.0), 0.5, 1e-12);
   AuditNear("MinMax.InvTransform round-trip", mm.InvTransform(mm.Transform(4.0)), 4.0, 1e-12);
   AuditCheck("MinMax.IsFitted", mm.IsFitted());

   double flat[3] = {7.0, 7.0, 7.0};
   CMinMaxNormalizer mmFlat;
   mmFlat.Fit(flat, 3);
   AuditNear("MinMax constant series -> range 1", mmFlat.Transform(7.0), 0.0, 1e-12);
   AuditNear("MinMax constant series inverse", mmFlat.InvTransform(0.0), 7.0, 1e-12);

   CMinMaxNormalizer mmEmpty;
   AuditCheck("MinMax empty fit rejected", !mmEmpty.Fit(data, 0));
   AuditCheck("MinMax empty -> not fitted", !mmEmpty.IsFitted());
   AuditNear("MinMax empty transform is identity-safe", mmEmpty.InvTransform(0.0), 0.0, 1e-12);

   double zd[4] = {2.0, 4.0, 6.0, 8.0};
   CZScoreNormalizer zs;
   AuditCheck("ZScore.Fit accepts 4 samples", zs.Fit(zd, 4));
   AuditNear("ZScore.Mean = 5", zs.Mean(), 5.0, 1e-12);
   AuditNear("ZScore.Transform(mean) = 0", zs.Transform(5.0), 0.0, 1e-12);
   AuditNear("ZScore.Transform(7) = 0.8944", zs.Transform(7.0), 2.0 / MathSqrt(5.0), 1e-12);

   double zflat[3] = {3.0, 3.0, 3.0};
   CZScoreNormalizer zsFlat;
   zsFlat.Fit(zflat, 3);
   AuditNear("ZScore constant series std = 1", zsFlat.Std(), 1.0, 1e-12);
   AuditNear("ZScore constant series transform", zsFlat.Transform(3.0), 0.0, 1e-12);
}

//+------------------------------------------------------------------+
//| B. Out-of-sample scaler                                           |
//+------------------------------------------------------------------+
void Audit_OutOfSampleScaler() {
   AuditSection("B OutOfSampleScaler");

   matrix X;
   X.Init(4, 2);
   for(int r = 0; r < 4; r++) { X[r][0] = (double)(r + 1); X[r][1] = (double)((r + 1) * 10); }

   COutOfSampleScaler scaler;
   AuditCheck("Scaler.Fit on 4x2", scaler.Fit(X));
   AuditCheck("Scaler.Transform", scaler.Transform(X));
   AuditNear("Transformed column 0 has mean 0", X[0][0] + X[1][0] + X[2][0] + X[3][0], 0.0, 1e-12);

   vector col0;
   col0.Init(4);
   for(int r = 0; r < 4; r++) col0[r] = X[r][0];
   AuditNear("Transformed column 0 has unit sample std", SampleStd(col0), 1.0, 1e-12);

   // El mismo valor transformado por lote y por vector debe coincidir.
   matrix single;
   single.Init(1, 2);
   single[0][0] = 3.0; single[0][1] = 30.0;
   COutOfSampleScaler reference;
   reference.Fit(single);
   vector vec = {3.0, 30.0};
   AuditCheck("Scaler.TransformVector accepts unseen sample", scaler.TransformVector(vec));
   AuditNear("TransformVector uses the same statistics", vec[0], (3.0 - 2.5) / MathSqrt(1.6666666666666667), 1e-9);

   COutOfSampleScaler unfitted;
   AuditCheck("Unfitted scaler refuses to transform", !unfitted.Transform(X));
}

//+------------------------------------------------------------------+
//| C. Data utilities                                                |
//+------------------------------------------------------------------+
void Audit_DataUtils() {
   AuditSection("C DataUtils");

   AuditCheck("TrainValSplit(100, 0.2) = 80", TrainValSplit(100, 0.2) == 80);
   AuditCheck("TrainValSplit(0) = 0", TrainValSplit(0) == 0);
   AuditCheck("TrainValSplit clamps valFraction to 0.9", TrainValSplit(100, 0.95) == 10);
   AuditCheck("TrainValSplit keeps at least 1 train sample", TrainValSplit(5, 0.9) == 1);

   double series[10];
   for(int i = 0; i < 10; i++) series[i] = (double)(i + 1);
   double X[], y[];
   int samples = 0;
   CreateWindows(series, 3, X, y, samples);
   AuditCheck("CreateWindows sample count", samples == 7);
   AuditCheck("CreateWindows X size", ArraySize(X) == 21);
   AuditCheck("CreateWindows first row", X[0] == 1.0 && X[1] == 2.0 && X[2] == 3.0);
   AuditCheck("CreateWindows last target", y[6] == 10.0);

   int tooShort[];
   CreateWindows(series, 10, X, y, samples);
   AuditCheck("CreateWindows rejects window >= series", samples == 0 && ArraySize(X) == 0);

   int idx[];
   ArangeIndices(idx, 5);
   AuditCheck("ArangeIndices size", ArraySize(idx) == 5);
   AuditCheck("ArangeIndices ordered", idx[0] == 0 && idx[4] == 4);

   ShuffleIndices(idx, 5);
   int seen[5];
   ArrayInitialize(seen, 0);
   double sum = 0.0;
   bool bounded = true;
   for(int i = 0; i < 5; i++) {
      if(idx[i] < 0 || idx[i] > 4) bounded = false;
      else seen[idx[i]]++;
      sum += (double)idx[i];
   }
   bool permutation = bounded;
   for(int i = 0; i < 5; i++) if(seen[i] != 1) permutation = false;
   AuditCheck("ShuffleIndices is a permutation", permutation);
   AuditCheck("ShuffleIndices preserves the sum", MathAbs(sum - 10.0) < 1e-12);
}

//+------------------------------------------------------------------+
//| D. Inference engine                                              |
//+------------------------------------------------------------------+
void Audit_InferenceEngine() {
   AuditSection("D InferenceEngine");

   CSequential *model = BuildMLP(4, 6, 0.01);
   CInferenceEngine engine;
   AuditCheck("Freeze rejects a model that is not built", !engine.Freeze(NULL));

   // Un motor sin congelar devuelve 0 en vez de leer memoria invalida.
   vector probe;
   probe.Init(4);
   probe.Fill(0.25);
   AuditNear("Unfrozen engine returns 0", engine.PredictFast(probe), 0.0, 1e-15);

   AuditCheck("Freeze on a built model", engine.Freeze(model));
   AuditCheck("Frozen input size", engine.InputSize() == 4);
   AuditCheck("Frozen output size", engine.OutputSize() == 1);

   vector direct;
   model.Predict(probe, direct);
   AuditNear("PredictFast matches model.Predict", engine.PredictFast(probe), direct[0], 1e-12);

   vector shortProbe;
   shortProbe.Init(3);
   AuditNear("Wrong input size returns 0", engine.PredictFast(shortProbe), 0.0, 1e-15);

   vector fastOut;
   AuditCheck("PredictFastVector returns a vector", engine.PredictFastVector(probe, fastOut) && fastOut.Size() == 1);
   AuditNear("PredictFastVector matches", fastOut[0], direct[0], 1e-12);

   delete model;
}

//+------------------------------------------------------------------+
//| E. Replay buffer                                                 |
//+------------------------------------------------------------------+
void Audit_ReplayBuffer() {
   AuditSection("E ReplayBuffer");

   // La capacidad minima documentada es 10: pedir 3 se normaliza a 10.
   CReplayBuffer rb(3);
   AuditCheck("Capacity is clamped to the documented minimum", rb.Capacity() == 10);
   AuditCheck("New buffer is empty", rb.Size() == 0 && rb.AnchorSize() == 0);

   for(int i = 0; i < 15; i++) {
      vector f;
      f.Init(2);
      f[0] = (double)i; f[1] = (double)(i * 2);
      rb.Add((ulong)(i + 1), 1, (i % 2 == 0) ? 1.5 : -1.5, 1.0, f, 0.25);
   }
   AuditCheck("Capacity is respected (LRU eviction)", rb.Size() == 10);

   matrix X, y;
   AuditCheck("GetMatrices builds matrices", rb.GetMatrices(X, y));
   AuditCheck("GetMatrices shape X", X.Rows() == 10 && X.Cols() == 2);
   AuditCheck("GetMatrices shape y", y.Rows() == 10 && y.Cols() == 1);

   vector anchor;
   anchor.Init(2);
   anchor[0] = 100.0; anchor[1] = 200.0;
   rb.AddAnchorExperience(anchor, 1.0, 1);
   AuditCheck("Anchor counted", rb.AnchorSize() == 1);

   matrix mixedX, mixedY;
   AuditCheck("GetMixedMatrices works with anchors", rb.GetMixedMatrices(mixedX, mixedY, 0.5));
   AuditCheck("GetMixedMatrices keeps the online rows", mixedX.Rows() >= 10);

   AuditCheck("SaveToFile", rb.SaveToFile("ForgeAI_Audit_RB.bin"));
   CReplayBuffer clone(10);
   AuditCheck("LoadFromFile", clone.LoadFromFile("ForgeAI_Audit_RB.bin"));
   AuditCheck("Round-trip preserves size", clone.Size() == rb.Size());
   AuditCheck("Round-trip preserves anchors", clone.AnchorSize() == rb.AnchorSize());
   FileDelete("ForgeAI_Audit_RB.bin");

   // Clear() borra las experiencias online; las anclas se limpian aparte.
   rb.Clear();
   AuditCheck("Clear empties the online buffer", rb.Size() == 0);
   AuditCheck("Clear keeps the anchors", rb.AnchorSize() == 1);
   rb.ClearAnchors();
   AuditCheck("ClearAnchors empties the anchors", rb.AnchorSize() == 0);
}

//+------------------------------------------------------------------+
//| F. Champion / Challenger                                         |
//+------------------------------------------------------------------+
void Audit_ChampionChallenger() {
   AuditSection("F ChampionChallenger");

   matrix y;
   matrix X = MakeLinearProblem(20, 2, y);

   CSequential *model = BuildMLP(2, 6, 0.03);
   CChampionChallenger cc("ForgeAI_Audit_Champion.bin", "ForgeAI_Audit_Challenger.bin");

   AuditCheck("Init saves the initial champion", cc.Init(model, PROMOTE_BY_LOSS, 0.02));
   // Las metricas del champion son perezosas: solo se miden al evaluar.
   AuditCheck("Champion loss starts unmeasured (DBL_MAX)", cc.GetChampionLoss() == DBL_MAX);

   // El challenger aprende: debe superar al champion congelado.
   for(int i = 0; i < 200; i++) {
      int r = i % 20;
      model.TrainStep(X.Row((ulong)r), y.Row((ulong)r));
   }
   bool promoted = cc.EvaluateAndPromote(X, y);
   AuditCheck("Trained challenger is promoted", promoted);
   AuditCheck("Promotion counter", cc.GetPromotionsCount() == 1);
   AuditCheck("Champion loss replaced by the challenger's", cc.GetChampionLoss() == cc.GetChallengerLoss());

   // Segunda evaluacion sin entrenamiento: no hay mejora -> rollback.
   bool promotedAgain = cc.EvaluateAndPromote(X, y);
   AuditCheck("No improvement is rejected", !promotedAgain);
   AuditCheck("Rejection counter", cc.GetRejectionsCount() == 1);
   AuditCheck("Rollback restores a finite loss", MathIsValidNumber(cc.GetChampionLoss()));

   FileDelete("ForgeAI_Audit_Champion.bin");
   FileDelete("ForgeAI_Audit_Challenger.bin");
   delete model;
}

//+------------------------------------------------------------------+
//| G. SQLite persistence                                            |
//+------------------------------------------------------------------+
void Audit_DatabaseManager() {
   AuditSection("G DatabaseManager");

   string dbName = "ForgeAI_Audit.sqlite";
   FileDelete(dbName, FILE_COMMON);

   CDatabaseManager db;
   bool initOk = db.Init(dbName);
   AuditCheck("Init creates the database", initOk);
   if(!initOk) return;

   AuditCheck("LogTrade with timeframe", db.LogTrade(1001, "GOLD", "M15", 0.87, 3750.25));
   AuditCheck("UpdateTradeResult", db.UpdateTradeResult(1001, 25.5, 0.91));
   AuditCheck("LogTrade overload without timeframe", db.LogTrade(1002, "EURUSD", 0.55, 1.0810));
   AuditCheck("UpdateTradeResult losing trade", db.UpdateTradeResult(1002, -10.0, 0.40));

   AuditCheck("SaveState", db.SaveState("epoch", 12.0));
   double state = 0.0;
   AuditCheck("LoadState", db.LoadState("epoch", state));
   AuditNear("LoadState value", state, 12.0, 1e-12);

   double avg = db.GetAvgConfidence("GOLD", "M15", false);
   AuditNear("GetAvgConfidence(symbol, timeframe)", avg, 0.87, 1e-9);
   AuditCheck("GetAvgConfidence isolates symbols", MathAbs(db.GetAvgConfidence("EURUSD", "M15", false)) < 1e-12);

   int total = 0;
   double winRate = 0.0, profit = 0.0, avgConf = 0.0;
   AuditCheck("GetSymbolTimeframeStats returns rows", db.GetSymbolTimeframeStats("GOLD", "M15", total, winRate, profit, avgConf));
   AuditCheck("Stats total trades = 1", total == 1);
   AuditNear("Stats win rate = 100", winRate, 100.0, 1e-9);
   AuditNear("Stats total profit", profit, 25.5, 1e-9);
   AuditNear("Stats average confidence", avgConf, 0.87, 1e-9);

   db.Close();
   AuditCheck("Database file created in the common folder", FileIsExist(dbName, FILE_COMMON));
   FileDelete(dbName, FILE_COMMON);
}

//+------------------------------------------------------------------+
//| H. Purged cross-validation                                       |
//+------------------------------------------------------------------+
void Audit_PurgedCV() {
   AuditSection("H PurgedKFold");

   const int nSamples = 100;
   const int purge = 2, embargo = 3;
   CPurgedKFold cv(5, purge, embargo);
   SCVFold folds[];
   AuditCheck("Split generates folds", cv.Split(nSamples, folds));
   AuditCheck("Split fold count", ArraySize(folds) == 5);

   bool noLeak = true;
   bool contiguous = true;
   for(int k = 0; k < ArraySize(folds); k++) {
      int testStart = folds[k].testIndices[0];
      int testEnd = folds[k].testIndices[folds[k].testCount - 1];
      for(int i = 1; i < folds[k].testCount; i++)
         if(folds[k].testIndices[i] != folds[k].testIndices[i - 1] + 1) contiguous = false;

      for(int i = 0; i < folds[k].trainCount; i++) {
         int idx = folds[k].trainIndices[i];
         if(idx >= MathMax(0, testStart - purge) && idx <= MathMin(nSamples - 1, testEnd + purge + embargo))
            noLeak = false;
      }
   }
   AuditCheck("Test indices are contiguous", contiguous);
   AuditCheck("No train sample inside purge/embargo window", noLeak);

   // Cada muestra cae en test exactamente una vez.
   int hits[];
   ArrayResize(hits, nSamples);
   ArrayInitialize(hits, 0);
   for(int k = 0; k < ArraySize(folds); k++)
      for(int i = 0; i < folds[k].testCount; i++) hits[folds[k].testIndices[i]]++;
   bool partition = true;
   for(int i = 0; i < nSamples; i++) if(hits[i] != 1) partition = false;
   AuditCheck("Test folds partition the series", partition);

   STimeInterval intervals[4];
   for(int i = 0; i < 4; i++) { intervals[i].startTime = (datetime)(i * 60); intervals[i].endTime = (datetime)(i * 60 + 120); }
   vector weights;
   AuditCheck("Uniqueness weights computed", CPurgedKFold::CalculateSampleUniqueness(intervals, weights));
   AuditNear("Uniqueness weights sum to N", weights.Sum(), 4.0, 1e-9);
   bool uniqueInRange = true;
   for(ulong i = 0; i < weights.Size(); i++) if(weights[i] <= 0.0) uniqueInRange = false;
   AuditCheck("Uniqueness weights are positive", uniqueInRange);

   CPurgedKFold tight(5, 2, 3);
   SCVFold none[];
   AuditCheck("Split rejects too few samples", !tight.Split(4, none));
}

//+------------------------------------------------------------------+
//| I. Walk-forward engine                                           |
//+------------------------------------------------------------------+
void Audit_WalkForward() {
   AuditSection("I WalkForwardEngine");

   CWalkForwardEngine wf(50, 20, 20, false);
   int splits = wf.GenerateSplits(120);
   AuditCheck("Anchored splits generated", splits == 3);

   bool chronological = true, separated = true;
   SWalkForwardSplit sp;
   int previousTrainStart = -1;
   for(int s = 0; s < splits; s++) {
      wf.GetSplitInfo(s, sp);
      if(sp.trainEnd >= sp.testStart) separated = false;
      if(sp.trainStart <= previousTrainStart) chronological = false;
      previousTrainStart = sp.trainStart;
   }
   AuditCheck("Train window ends before the test window", separated);
   AuditCheck("Windows move forward in time", chronological);

   CWalkForwardEngine exp(50, 20, 20, true);
   int expSplits = exp.GenerateSplits(120);
   SWalkForwardSplit sp0, sp1;
   exp.GetSplitInfo(0, sp0);
   exp.GetSplitInfo(1, sp1);
   AuditCheck("Expanding mode keeps trainStart = 0", sp0.trainStart == 0 && sp1.trainStart == 0);
   AuditCheck("Expanding mode grows the train window", sp1.trainEnd > sp0.trainEnd);
   AuditCheck("Expanding splits generated", expSplits == 3);

   CWalkForwardEngine tooSmall(500, 100, 100, false);
   AuditCheck("Too few samples -> no splits", tooSmall.GenerateSplits(200) == 0);
}

//+------------------------------------------------------------------+
//| J. Learning-rate schedulers                                      |
//+------------------------------------------------------------------+
void Audit_Schedulers() {
   AuditSection("J LR schedulers");

   CAdam *opt = new CAdam(0.1);
   CCosineAnnealingLR cosine(opt, 10, 1e-6);
   cosine.Step(0);
   AuditNear("Cosine at epoch 0 = initial LR", opt.GetLR(), 0.1, 1e-9);
   cosine.Step(5);
   AuditNear("Cosine at half cycle = LR/2", opt.GetLR(), 0.05, 1e-3);
   delete opt;

   CAdam *opt2 = new CAdam(0.1);
   CStepLR step(opt2, 2, 0.5);
   step.Step(1);
   AuditNear("StepLR off-interval keeps LR", opt2.GetLR(), 0.1, 1e-12);
   step.Step(2);
   AuditNear("StepLR halves at the interval", opt2.GetLR(), 0.05, 1e-12);
   step.Step(4);
   AuditNear("StepLR halves again", opt2.GetLR(), 0.025, 1e-12);
   delete opt2;

   CAdam *opt3 = new CAdam(0.1);
   CReduceLROnPlateau plateau(opt3, 0.5, 2, 1e-6);
   plateau.Step(1, 1.0);
   AuditNear("Plateau keeps LR while improving", opt3.GetLR(), 0.1, 1e-12);
   plateau.Step(2, 1.2);
   AuditNear("Plateau keeps LR at first stall", opt3.GetLR(), 0.1, 1e-12);
   plateau.Step(3, 1.3);
   AuditNear("Plateau halves LR after patience", opt3.GetLR(), 0.05, 1e-12);
   delete opt3;
}

//+------------------------------------------------------------------+
//| K. Checkpoint callback                                           |
//+------------------------------------------------------------------+
void Audit_ModelCheckpoint() {
   AuditSection("K ModelCheckpoint");

   CModelCheckpoint ckpt("ForgeAI_Audit_Ckpt.bin", true, 0);
   ckpt.OnTrainBegin();
   AuditCheck("Checkpoint path preserved", ckpt.FilePath() == "ForgeAI_Audit_Ckpt.bin");

   ckpt.OnEpochEnd(1, 0.8, 0.6);
   AuditCheck("First epoch is the best -> save", ckpt.ShouldCheckpoint());
   AuditNear("Best loss tracked", ckpt.BestLoss(), 0.6, 1e-12);

   ckpt.OnEpochEnd(2, 0.7, 0.9);
   AuditCheck("Worse epoch does not save", !ckpt.ShouldCheckpoint());

   ckpt.OnEpochEnd(3, 0.5, 0.4);
   AuditCheck("Improved epoch saves again", ckpt.ShouldCheckpoint());
   AuditNear("Best loss updated", ckpt.BestLoss(), 0.4, 1e-12);

   AuditCheck("Checkpoint never stops training", !ckpt.ShouldStop());

   CModelCheckpoint always("ForgeAI_Audit_Ckpt2.bin", false, 0);
   always.OnTrainBegin();
   always.OnEpochEnd(1, 0.9, 0.9);
   AuditCheck("saveOnlyBest=false always saves", always.ShouldCheckpoint());
}

//+------------------------------------------------------------------+
//| L. Financial and categorical metrics                             |
//+------------------------------------------------------------------+
void Audit_Metrics() {
   AuditSection("L Metrics");

   vector pnl = {1.0, 2.0, 3.0, 4.0};
   CExpectancy expectancy;
   AuditNear("Expectancy = mean PnL", expectancy.ComputePnL(pnl), 2.5, 1e-12);

   vector mixedPnl = {10.0, -5.0, -5.0};
   CProfitFactor pf;
   AuditNear("ProfitFactor = gross win / gross loss", pf.ComputePnL(mixedPnl), 1.0, 1e-12);

   vector equity = {100.0, 120.0, 90.0, 110.0};
   CMaxDrawdown dd(true);
   AuditNear("MaxDrawdown % = 30/120", dd.ComputeEquity(equity), 25.0, 1e-9);
   CMaxDrawdown ddAbs(false);
   AuditNear("MaxDrawdown absolute = 30", ddAbs.ComputeEquity(equity), 30.0, 1e-9);

   CRecoveryFactor rf;
   AuditNear("RecoveryFactor = 10/30", rf.ComputeEquity(equity), 1.0 / 3.0, 1e-9);

   vector returns = {0.01, 0.02, -0.01, 0.03};
   CSharpeRatio sharpe(0.0, 252.0);
   AuditRange("Sharpe of a positive series > 0", sharpe.ComputeReturns(returns), 0.0, 1000.0);

   vector flatReturns = {0.01, 0.01, 0.01};
   AuditNear("Sharpe with zero variance = 0", sharpe.ComputeReturns(flatReturns), 0.0, 1e-12);

   CSortinoRatio sortino(0.0, 252.0);
   vector withDownside = {0.02, -0.01, 0.03, -0.02};
   AuditRange("Sortino of a mixed series is finite", sortino.ComputeReturns(withDownside), -1000.0, 1000.0);

   vector flatEquity = {5.0, 5.0, 5.0};
   AuditNear("Zero-variance equity has no drawdown", dd.ComputeEquity(flatEquity), 0.0, 1e-12);

   vector pred = {0.1, 0.7, 0.2};
   vector target = {0.0, 1.0, 0.0};
   CCategoricalAccuracy catAcc;
   AuditNear("CategoricalAccuracy argmax match", catAcc.Compute(pred, target), 1.0, 1e-12);

   vector predWrong = {0.8, 0.1, 0.1};
   AuditNear("CategoricalAccuracy argmax mismatch", catAcc.Compute(predWrong, target), 0.0, 1e-12);
   AuditCheck("CategoricalAccuracy name", catAcc.Name() == "categorical_accuracy");

   CAccuracy binAcc;
   vector bp = {0.9, 0.1, 0.6};
   vector bt = {1.0, 0.0, 0.4};
   AuditNear("Accuracy threshold 0.5 (2 of 3 match)", binAcc.Compute(bp, bt), 2.0 / 3.0, 1e-12);

   CRSquared r2;
   vector perfect = {1.0, 2.0, 3.0};
   AuditNear("R2 perfect fit = 1", r2.Compute(perfect, perfect), 1.0, 1e-12);
   vector constantTarget = {3.0, 3.0};
   vector otherPred = {1.0, 2.0};
   AuditNear("R2 constant target = 0", r2.Compute(otherPred, constantTarget), 0.0, 1e-12);
}

//+------------------------------------------------------------------+
//| M. Model persistence (plain + encrypted)                         |
//+------------------------------------------------------------------+
void Audit_Persistence() {
   AuditSection("M Persistence");

   matrix y;
   matrix X = MakeLinearProblem(12, 3, y);

   CSequential *a = BuildMLP(3, 5, 0.01);
   for(int i = 0; i < 60; i++) {
      int r = i % 12;
      a.TrainStep(X.Row((ulong)r), y.Row((ulong)r));
   }

   AuditCheck("SaveWeights (no optimizer state)", a.SaveWeights("ForgeAI_Audit_Plain.bin", false));

   CSequential *b = BuildMLP(3, 5, 0.01);
   AuditCheck("LoadWeights", b.LoadWeights("ForgeAI_Audit_Plain.bin"));
   AuditCheck("Plain round-trip is bit-exact", OutputsEqual(a, b, X, 1e-12));

   // Arquitectura distinta: la carga debe rechazarse sin tocar el modelo.
   CSequential *wrong = BuildMLP(4, 5, 0.01);
   AuditCheck("Architecture mismatch rejected", !wrong.LoadWeights("ForgeAI_Audit_Plain.bin"));
   AuditCheck("Rejected model stays usable", wrong.IsBuilt());

   AuditCheck("SaveWeightsSecure", a.SaveWeightsSecure("ForgeAI_Audit_Sec.bin", "audit-secret", "model", false));

   CSequential *c = BuildMLP(3, 5, 0.01);
   AuditCheck("LoadWeightsSecure with the right secret", c.LoadWeightsSecure("ForgeAI_Audit_Sec.bin", "audit-secret", "model"));
   AuditCheck("Encrypted round-trip is bit-exact", OutputsEqual(a, c, X, 1e-12));

   CSequential *d = BuildMLP(3, 5, 0.01);
   AuditCheck("Wrong secret rejected", !d.LoadWeightsSecure("ForgeAI_Audit_Sec.bin", "wrong-secret", "model"));
   AuditCheck("Wrong label rejected", !d.LoadWeightsSecure("ForgeAI_Audit_Sec.bin", "audit-secret", "other-label"));

   FileDelete("ForgeAI_Audit_Plain.bin");
   FileDelete("ForgeAI_Audit_Sec.bin");

   delete a; delete b; delete c; delete d; delete wrong;
}

//+------------------------------------------------------------------+
//| Entry point                                                      |
//+------------------------------------------------------------------+
void OnStart() {
   ForgeAI_SetSeed(20261203);
   AuditBegin("AUDIT-10 coverage: data, inference, feedback, persistence");

   Audit_Normalizers();
   Audit_OutOfSampleScaler();
   Audit_DataUtils();
   Audit_InferenceEngine();
   Audit_ReplayBuffer();
   Audit_ChampionChallenger();
   Audit_DatabaseManager();
   Audit_PurgedCV();
   Audit_WalkForward();
   Audit_Schedulers();
   Audit_ModelCheckpoint();
   Audit_Metrics();
   Audit_Persistence();

   AuditEnd();
}
//+------------------------------------------------------------------+
