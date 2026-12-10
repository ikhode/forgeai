//+------------------------------------------------------------------+
//|                                         TestGradientBoosting.mq5 |
//|     CGBDTModel: regresion, binario, multiclase, persistencia      |
//|                                                                  |
//|  Comprueba que el GBDT nativo aprende patrones separables, que    |
//|  las probabilidades son validas, que el modelo es determinista y  |
//|  que sobrevive a los round-trips binario (.fgb) y texto (.txt),   |
//|  que es el formato que escribe el puente XGBoost/LightGBM.        |
//+------------------------------------------------------------------+
#property copyright "ForgeAI"
#property version   "1.00"

#include <ForgeAI/ForgeAI.mqh>

#define TGB_N      600
#define TGB_FEATS  4

int g_failures = 0;

void Check(const string what, const bool ok)
{
   if(!ok) g_failures++;
   PrintFormat("[%s] %s", (ok ? "OK  " : "FAIL"), what);
}

//--- RNG local determinista (no toca MathSrand del terminal)
uint g_rng = 123456789;

uint Rnd()
{
   g_rng ^= (g_rng << 13);
   g_rng ^= (g_rng >> 17);
   g_rng ^= (g_rng << 5);
   return g_rng;
}

double RndUniform()
{
   return (double)(Rnd() & 0x00FFFFFF) / 16777216.0;
}

//+------------------------------------------------------------------+
//| Dataset sintetico                                                |
//+------------------------------------------------------------------+
void MakeData(matrix &X, vector &yBin, vector &yReg, vector &yMulti)
{
   X.Resize(TGB_N, TGB_FEATS);
   yBin.Init(TGB_N);
   yReg.Init(TGB_N);
   yMulti.Init(TGB_N);

   for(int i = 0; i < TGB_N; i++)
     {
      double x0 = RndUniform() * 2.0 - 1.0;
      double x1 = RndUniform() * 2.0 - 1.0;
      double x2 = RndUniform() * 2.0 - 1.0;
      double x3 = RndUniform() * 2.0 - 1.0;
      X[i][0] = x0;
      X[i][1] = x1;
      X[i][2] = x2;
      X[i][3] = x3;

      //--- frontera no lineal en x0/x1
      yBin[i] = ((x0 * x0 + x1 > 0.15) ? 1.0 : 0.0);

      //--- regresion lineal + interaccion
      yReg[i] = 2.0 * x0 - 3.0 * x1 + 0.5 * x2 + 0.8 * x0 * x3;

      //--- 3 clases por argmax de scores lineales
      double s0 =  1.5 * x0 + 0.4 * x2;
      double s1 = -1.2 * x0 + 1.6 * x1;
      double s2 =  0.3 * x0 - 1.1 * x1 + 0.9 * x3;
      int lbl = 0;
      if(s1 > s0 && s1 >= s2) lbl = 1;
      else if(s2 > s0 && s2 > s1) lbl = 2;
      yMulti[i] = (double)lbl;
     }
}

//+------------------------------------------------------------------+
//| Prediccion por fila                                              |
//+------------------------------------------------------------------+
double RowOf(const matrix &X, const int i, double &row[])
{
   int nf = (int)X.Cols();
   ArrayResize(row, nf);
   for(int f = 0; f < nf; f++) row[f] = X[i][f];
   return 0.0;
}

int OnStart()
{
   PrintFormat("=== ForgeAI GBDT test (framework %s) ===", FORGEAI_VERSION_STRING);

   matrix X;
   vector yBin, yReg, yMulti;
   MakeData(X, yBin, yReg, yMulti);

   double row[];

   //------------------------------------------------------------------
   // 1. Clasificacion binaria
   //------------------------------------------------------------------
   CGBDTModel bin;
   bin.Configure(GBDT_BINARY, 80, 0.20, 4, 8, 1.0, 0.0, 1.0, 64, 7);
   bool trainedBin = bin.Fit(X, yBin);
   Check("bin: Fit()", trainedBin);
   Check("bin: Describe()", StringLen(bin.Describe()) > 0);

   int hits = 0;
   bool probaOk = true;
   for(int i = 0; i < TGB_N; i++)
     {
      RowOf(X, i, row);
      double p = bin.PredictProba(row);
      if(p < 0.0 || p > 1.0) probaOk = false;
      if(bin.PredictClass(row) == (int)yBin[i]) hits++;
     }
   double accBin = (double)hits / (double)TGB_N;
   PrintFormat("bin: accuracy in-sample = %.4f", accBin);
   Check("bin: accuracy > 0.90", accBin > 0.90);
   Check("bin: probabilidades en [0,1]", probaOk);
   Check("bin: NTrees() == 80", bin.NTrees() == 80);
   Check("bin: NFeatures() == 4", bin.NFeatures() == TGB_FEATS);

   //------------------------------------------------------------------
   // 2. Regresion
   //------------------------------------------------------------------
   CGBDTModel reg;
   reg.Configure(GBDT_REGRESSION, 120, 0.15, 5, 6, 1.0, 0.0, 1.0, 64, 11);
   Check("reg: Fit()", reg.Fit(X, yReg));

   double meanY = 0.0;
   for(int i = 0; i < TGB_N; i++) meanY += yReg[i];
   meanY /= (double)TGB_N;

   double ssRes = 0.0, ssTot = 0.0;
   for(int i = 0; i < TGB_N; i++)
     {
      RowOf(X, i, row);
      double p = reg.PredictRaw(row);
      ssRes += (yReg[i] - p) * (yReg[i] - p);
      ssTot += (yReg[i] - meanY) * (yReg[i] - meanY);
     }
   double r2 = (ssTot > 1e-12 ? 1.0 - ssRes / ssTot : 0.0);
   PrintFormat("reg: R2 in-sample = %.4f", r2);
   Check("reg: R2 > 0.90", r2 > 0.90);

   //--- importancia normalizada
   double impSum = 0.0;
   for(int f = 0; f < TGB_FEATS; f++) impSum += reg.FeatureImportance(f);
   PrintFormat("reg: importancia x0=%.3f x1=%.3f x2=%.3f x3=%.3f (suma %.4f)",
               reg.FeatureImportance(0), reg.FeatureImportance(1),
               reg.FeatureImportance(2), reg.FeatureImportance(3), impSum);
   Check("reg: importancia normalizada suma ~1", MathAbs(impSum - 1.0) < 0.02);
   Check("reg: x0/x1 dominan sobre x2", (reg.FeatureImportance(0) + reg.FeatureImportance(1)) > reg.FeatureImportance(2));

   //------------------------------------------------------------------
   // 3. Multiclase
   //------------------------------------------------------------------
   CGBDTModel multi;
   multi.Configure(GBDT_MULTICLASS, 60, 0.20, 4, 8, 1.0, 0.0, 1.0, 64, 13);
   Check("multi: Fit()", multi.Fit(X, yMulti));
   Check("multi: NClasses() == 3", multi.NClasses() == 3);
   Check("multi: NTrees() == 180", multi.NTrees() == 180);

   int hitsM = 0;
   bool multiProbaOk = true;
   double outP[];
   for(int i = 0; i < TGB_N; i++)
     {
      RowOf(X, i, row);
      if(multi.PredictClass(row) == (int)yMulti[i]) hitsM++;
      if(!multi.PredictProba(row, outP)) multiProbaOk = false;
      else
        {
         if(ArraySize(outP) != 3) multiProbaOk = false;
         double s = 0.0;
         for(int k = 0; k < ArraySize(outP); k++) s += outP[k];
         if(MathAbs(s - 1.0) > 1e-6) multiProbaOk = false;
        }
     }
   double accM = (double)hitsM / (double)TGB_N;
   PrintFormat("multi: accuracy in-sample = %.4f", accM);
   Check("multi: accuracy > 0.85", accM > 0.85);
   Check("multi: softmax suma 1", multiProbaOk);

   //------------------------------------------------------------------
   // 4. Determinismo (misma semilla, mismo modelo)
   //------------------------------------------------------------------
   CGBDTModel bin2;
   bin2.Configure(GBDT_BINARY, 80, 0.20, 4, 8, 1.0, 0.0, 1.0, 64, 7);
   bin2.Fit(X, yBin);
   bool same = true;
   for(int i = 0; i < 50; i++)
     {
      RowOf(X, i, row);
      if(MathAbs(bin.PredictRaw(row) - bin2.PredictRaw(row)) > 1e-12) { same = false; break; }
     }
   Check("determinismo con la misma semilla", same);

   //------------------------------------------------------------------
   // 5. Persistencia binaria
   //------------------------------------------------------------------
   string fbin = "forgeai_test_gbdt.fgb";
   Check("save: binario", bin.Save(fbin));

   CGBDTModel loadedBin;
   Check("load: binario", loadedBin.Load(fbin));
   bool sameBin = (loadedBin.NTrees() == bin.NTrees() && loadedBin.NFeatures() == bin.NFeatures());
   for(int i = 0; sameBin && i < 100; i++)
     {
      RowOf(X, i, row);
      if(MathAbs(bin.PredictRaw(row) - loadedBin.PredictRaw(row)) > 1e-12) sameBin = false;
     }
   Check("binario: predicciones identicas tras round-trip", sameBin);

   //------------------------------------------------------------------
   // 6. Persistencia en texto (formato del puente Python)
   //------------------------------------------------------------------
   string ftxt = "forgeai_test_gbdt.fgb.txt";
   Check("save: texto", bin.SaveText(ftxt));

   CGBDTModel loadedTxt;
   Check("load: texto", loadedTxt.LoadText(ftxt));
   Check("texto: StringToDouble admite notacion cientifica", StringToDouble("1.2345e-6") == 0.0000012345);
   bool sameTxt = (loadedTxt.NTrees() == bin.NTrees() &&
                   loadedTxt.NFeatures() == bin.NFeatures() &&
                   loadedTxt.Objective() == GBDT_BINARY);
   for(int i = 0; sameTxt && i < 100; i++)
     {
      RowOf(X, i, row);
      if(MathAbs(bin.PredictRaw(row) - loadedTxt.PredictRaw(row)) > 1e-9) sameTxt = false;
     }
   Check("texto: predicciones identicas tras round-trip", sameTxt);

   //--- el texto importado debe seguir puntuando igual
   double maxDelta = 0.0;
   for(int i = 0; i < TGB_N; i++)
     {
      RowOf(X, i, row);
      double d = MathAbs(loadedTxt.PredictProba(row) - bin.PredictProba(row));
      if(d > maxDelta) maxDelta = d;
     }
   PrintFormat("texto: delta maximo de probabilidad = %.3e", maxDelta);
   Check("texto: probabilidades equivalentes al modelo original", maxDelta < 1e-9);

   //--- (el delta maximo impreso arriba acota cualquier divergencia)

   //------------------------------------------------------------------
   // 6b. Umbrales microscopicos: ejercita la ruta de notacion cientifica
   //------------------------------------------------------------------
   matrix Xs;
   vector ys;
   Xs.Resize(120, 2);
   ys.Init(120);
   g_rng = 987654321;
   for(int i = 0; i < 120; i++)
     {
      double a = (RndUniform() - 0.5) * 2e-6;
      double b = (RndUniform() - 0.5) * 2e-6;
      Xs[i][0] = a;
      Xs[i][1] = b;
      ys[i] = ((a + b) > 0.0 ? 1.0 : -1.0);
     }
   CGBDTModel tiny;
   tiny.Configure(GBDT_REGRESSION, 20, 0.3, 3);
   bool tinyOK = tiny.Fit(Xs, ys) && tiny.SaveText("forgeai_test_gbdt_tiny.fgb.txt");
   CGBDTModel tinyL;
   tinyOK = tinyOK && tinyL.LoadText("forgeai_test_gbdt_tiny.fgb.txt");
   double tinyDelta = 0.0;
   double tinyRow[2];
   for(int i = 0; tinyOK && i < 120; i++)
     {
      tinyRow[0] = Xs[i][0];
      tinyRow[1] = Xs[i][1];
      tinyDelta = MathMax(tinyDelta, MathAbs(tiny.PredictRaw(tinyRow) - tinyL.PredictRaw(tinyRow)));
     }
   Check("texto: round-trip exacto con umbrales microscopicos", tinyOK && tinyDelta == 0.0);

   //------------------------------------------------------------------
   // 6c. Ajuste OFFLINE de hojas (refit tipo LightGBM)
   //------------------------------------------------------------------
   int nodesBefore = bin.NNodes();
   double rawRef[];
   ArrayResize(rawRef, 100);
   for(int i = 0; i < 100; i++)
     {
      RowOf(X, i, row);
      rawRef[i] = bin.PredictRaw(row);
     }

   // decay = 1.0 mezcla al 100% con el valor previo: no debe cambiar nada.
   bool sameDecay = bin.RefitLeaves(X, yBin, 1.0);
   double maxDeltaDecay = 0.0;
   for(int i = 0; i < 100; i++)
     {
      RowOf(X, i, row);
      maxDeltaDecay = MathMax(maxDeltaDecay, MathAbs(bin.PredictRaw(row) - rawRef[i]));
     }
   Check("refit: decay=1.0 no altera el modelo", sameDecay && maxDeltaDecay < 1e-9);
   Check("refit: la estructura de arboles no cambia", bin.NNodes() == nodesBefore);

   // decay = 0.0 reestima las hojas con los MISMOS datos: el acierto debe seguir.
   Check("refit: recalculo completo con decay=0.0", bin.RefitLeaves(X, yBin, 0.0));
   int okRef = 0;
   for(int i = 0; i < TGB_N; i++)
     {
      RowOf(X, i, row);
      if(bin.PredictClass(row) == (int)MathRound(yBin[i])) okRef++;
     }
   double accRef = (double)okRef / (double)TGB_N;
   PrintFormat("refit: accuracy tras recalculo = %.4f", accRef);
   Check("refit: el acierto se mantiene (> 0.90)", accRef > 0.90);

   // Recalibracion con la cola reciente del dataset (ventana).
   Check("refit: ventana [N-200,N) valida", bin.RefitLeavesWindow(X, yBin, TGB_N - 200, 200, 0.5));

   // Los overloads con vector deben coincidir con los de array.
   RowOf(X, 0, row);
   double pArr = bin.PredictProba(row);
   vector vrow;
   vrow.Init(TGB_FEATS);
   for(int f = 0; f < TGB_FEATS; f++) vrow[f] = X[0][f];
   Check("vector: PredictProba(vector) coincide con el array",
         MathAbs(bin.PredictProba(vrow) - pArr) < 1e-12);

   //------------------------------------------------------------------
   // 7. Robustez de entrada
   //------------------------------------------------------------------
   double bad[];
   ArrayResize(bad, TGB_FEATS);
   bad[0] = MathLog(-1.0);   // NaN
   bad[1] = 1.0;
   bad[2] = -1.0;
   bad[3] = 0.5;
   double pBad = bin.PredictProba(bad);
   Check("NaN de entrada no rompe la inferencia", MathIsValidNumber(pBad) && pBad >= 0.0 && pBad <= 1.0);

   CGBDTModel empty;
   Check("modelo vacio: IsTrained() == false", !empty.IsTrained());
   Check("modelo vacio: PredictRaw() == 0", empty.PredictRaw(bad) == 0.0);

   //------------------------------------------------------------------
   PrintFormat("=== Resultado: %s (%d fallos) ===", (g_failures == 0 ? "PASS" : "FAIL"), g_failures);
   return (g_failures == 0 ? 0 : 1);
}
//+------------------------------------------------------------------+
