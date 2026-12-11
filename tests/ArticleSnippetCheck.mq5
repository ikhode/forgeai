//+------------------------------------------------------------------+
//| Compiles and runs the exact code published in docs/mql5_article_draft.md, |
//| so that the claim "every snippet in this article compiles" is reproducible |
//| by any reader on any MT5 build. Expected: 0 errors, 0 warnings.           |
//+------------------------------------------------------------------+
#include <ForgeAI/ForgeAI.mqh>

#define TIMESTEPS 10
#define FEATURES  4
#define CLASSES   3
#define HORIZON   5

input double InpThreshold = 0.0005;

//--- Section 2 -------------------------------------------------------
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

//--- Section 3 -------------------------------------------------------
bool BuildDataset(const string symbol, const ENUM_TIMEFRAMES tf, const int bars,
                  matrix &X, matrix &Y)
{
   MqlRates r[];
   if(CopyRates(symbol, tf, 0, bars, r) != bars) return false;

   int first = TIMESTEPS;
   int last  = bars - HORIZON - 1;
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
      int cls = (fwd >  InpThreshold) ? 0 :
                (fwd < -InpThreshold) ? 1 : 2;
      Y[row][cls] = 1.0;
      row++;
     }
   X.Resize(row, TIMESTEPS * FEATURES);
   Y.Resize(row, CLASSES);
   return row > 0;
}

//--- Section 4: chronological split with purge gap --------------------
void SplitChronological(const matrix &X, const matrix &Y,
                        matrix &X_train, matrix &Y_train,
                        matrix &X_val,   matrix &Y_val,
                        matrix &X_test,  matrix &Y_test)
{
   int n    = (int)X.Rows();
   int gap  = TIMESTEPS + HORIZON;
   int i_tr = (int)(n * 0.70);
   int i_va = (int)(n * 0.85);

   X_train.Init(i_tr, TIMESTEPS * FEATURES);
   Y_train.Init(i_tr, CLASSES);
   for(int r = 0; r < i_tr; r++)
     {
      X_train.Row(X.Row(r), r);
      Y_train.Row(Y.Row(r), r);
     }

   int n_val = i_va - (i_tr + gap);
   if(n_val > 0)
     {
      X_val.Init(n_val, TIMESTEPS * FEATURES);
      Y_val.Init(n_val, CLASSES);
      for(int r = 0; r < n_val; r++)
        {
         X_val.Row(X.Row(i_tr + gap + r), r);
         Y_val.Row(Y.Row(i_tr + gap + r), r);
        }
     }

   int n_test = n - (i_va + gap);
   if(n_test > 0)
     {
      X_test.Init(n_test, TIMESTEPS * FEATURES);
      Y_test.Init(n_test, CLASSES);
      for(int r = 0; r < n_test; r++)
        {
         X_test.Row(X.Row(i_va + gap + r), r);
         Y_test.Row(Y.Row(i_va + gap + r), r);
        }
     }
}

//--- Section 5, 6, 7, 8 ----------------------------------------------
void OnStart()
{
   ForgeAI_SetSeed(20261203);

   matrix X, Y;
   if(!BuildDataset(_Symbol, PERIOD_M5, 10000, X, Y))
     {
      Print("BuildDataset failed (no history?)");
      return;
     }

   matrix X_train, Y_train, X_val, Y_val, X_test, Y_test;
   SplitChronological(X, Y, X_train, Y_train, X_val, Y_val, X_test, Y_test);

   //--- Normalize after splitting, on the training segment only
   CZScoreNormalizer z;
   double col[];
   ArrayResize(col, (int)X_train.Rows());
   for(int c = 0; c < TIMESTEPS * FEATURES; c++)
     {
      for(int r = 0; r < (int)X_train.Rows(); r++) col[r] = X_train[r][c];
      z.Fit(col, (int)X_train.Rows());
      for(int r = 0; r < (int)X_train.Rows(); r++) X_train[r][c] = z.Transform(X_train[r][c]);
      for(int r = 0; r < (int)X_val.Rows();   r++) X_val[r][c]   = z.Transform(X_val[r][c]);
      for(int r = 0; r < (int)X_test.Rows();  r++) X_test[r][c]  = z.Transform(X_test[r][c]);
     }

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

   CEarlyStopping stop(8, 0.0001);
   model.AddCallback(&stop);
   model.Fit(X_train, Y_train, /* batchSize */ 32, /* epochs */ 100, /* valSplit */ 0.2);

   double test_loss = model.EvaluateLoss(X_test, Y_test);
   double test_acc  = model.EvaluateMetric(X_test, Y_test);
   PrintFormat("Test loss: %.4f  accuracy: %.2f%%", test_loss, test_acc * 100.0);

   CInferenceEngine engine;
   engine.Freeze(&model);

   vector x_live, probs;
   x_live = X_test.Row(0);
   engine.PredictFastVector(x_live, probs);
   PrintFormat("probs: %.4f %.4f %.4f", probs[0], probs[1], probs[2]);

   bool saved = model.SaveWeights("ArticleSnippetCheck_model.bin", true);
   bool secure = model.SaveWeightsSecure("ArticleSnippetCheck_model.sec", "secret", "label", true);
   PrintFormat("saved=%s secure=%s", saved ? "true" : "false", secure ? "true" : "false");

   //--- Purged K-Fold is available for stricter evaluation
   CPurgedKFold cv(5, 2, 5);
   SCVFold folds[];
   bool cvOk = cv.Split((int)X.Rows(), folds);
   PrintFormat("CPurgedKFold Split=%s folds=%d", cvOk ? "true" : "false", ArraySize(folds));
}
//+------------------------------------------------------------------+
