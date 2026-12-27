//+------------------------------------------------------------------+
//|                                ForgeAI_BridgeEquivalence.mq5     |
//|  Compara CGBDTModel::LoadText + Predict* con las referencias      |
//|  reales de XGBoost / LightGBM generadas por gen_fixtures.py.      |
//|                                                                   |
//|  ESTADO: NO COMPILADO NI EJECUTADO. Pendiente de MetaEditor y MT5.|
//|  Un resultado solo cuenta cuando AUDIT SUMMARY se genera en MT5.  |
//|                                                                   |
//|  Reglas de este arnes:                                            |
//|   - Un fallo de carga cuenta como FAIL, nunca como aprobado.      |
//|   - Longitud de entrada exacta: ArraySize(x) == NFeatures().      |
//|   - Entradas finitas; NaN/Inf no estan cubiertos por el contrato. |
//|   - multi:softmax / multiclass_label: solo se comparan etiquetas. |
//|   - multiclass_prob: se comparan probabilidades; hasta ejecutarlo |
//|     en MT5 NO se declara equivalencia de probabilidades.          |
//+------------------------------------------------------------------+
#property strict
#property script_show_inputs

#include <ForgeAI/ForgeAI.mqh>
#include "../../../Scripts/ForgeAI_Audit/AuditHarness.mqh"

input string InpFixtureDir = "forgeai_bridge";   // carpeta bajo MQL5\Files
input double InpTolerance  = 1e-5;               // abs. (las salidas son double)

#define BRIDGE_REPORT "ForgeAI_Bridge_Report.txt"

//+------------------------------------------------------------------+
//| Limpia fin de linea y espacios                                    |
//+------------------------------------------------------------------+
string CleanLine(string s)
  {
   StringReplace(s, "\r", "");
   StringTrimLeft(s);
   StringTrimRight(s);
   return s;
  }

//+------------------------------------------------------------------+
//| Lee una matriz CSV (sin cabecera) en un array plano row-major.    |
//| Devuelve filas leidas, o -1 (no abre) / -2 (forma o valor malo). |
//+------------------------------------------------------------------+
int ReadMatrix(const string path, const int cols, double &flat[], string &err, const bool require_finite)
  {
   ArrayResize(flat, 0);
   int h = FileOpen(path, FILE_READ | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE) { err = "no se pudo abrir " + path; return -1; }

   int rows = 0;
   string parts[];
   while(!FileIsEnding(h))
     {
      string line = CleanLine(FileReadString(h));
      if(StringLen(line) == 0) continue;
      int n = StringSplit(line, ',', parts);
      if(n != cols)
        {
         err = "fila " + IntegerToString(rows) + ": " + IntegerToString(n) +
               " columnas, esperadas " + IntegerToString(cols);
         FileClose(h);
         return -2;
        }
      int base = ArraySize(flat);
      ArrayResize(flat, base + cols);
      for(int j = 0; j < cols; j++)
        {
         flat[base + j] = StringToDouble(parts[j]);
         if(require_finite && !MathIsValidNumber(flat[base + j]))
           {
            err = "fila " + IntegerToString(rows) + ": valor no finito en columna " + IntegerToString(j);
            FileClose(h);
            return -2;
           }
        }
      rows++;
     }
   FileClose(h);
   return rows;
  }

//+------------------------------------------------------------------+
//| Linea del informe (caso, tipo, filas, error maximo, fallos)       |
//+------------------------------------------------------------------+
void WriteReport(const int rep, const string name, const string kind, const int rows,
                 const double maxerr, const long mismatches, const string status)
  {
   if(rep == INVALID_HANDLE) return;
   string err_txt = (maxerr < 0.0) ? "n/a" : DoubleToString(maxerr, 12);
   FileWriteString(rep, name + "|" + kind + "|" + IntegerToString(rows) + "|" + err_txt + "|" +
                   IntegerToString((int)mismatches) + "|" + status + "\r\n");
  }

//+------------------------------------------------------------------+
//| Ejecuta un caso. p[] = campos de cases.txt (10 columnas)          |
//+------------------------------------------------------------------+
void RunCase(const string &p[], const int rep)
  {
   string name = p[0];
   string kind = p[1];
   int nf      = (int)StringToInteger(p[3]);
   int K       = (int)StringToInteger(p[4]);
   int rows_d  = (int)StringToInteger(p[5]);
   int cols    = (int)StringToInteger(p[6]);
   string fgb  = InpFixtureDir + "/" + p[7];
   string inf  = InpFixtureDir + "/" + p[8];
   string expf = InpFixtureDir + "/" + p[9];

   AuditSection(name + " [" + kind + "]");

   //--- 1. carga: un fallo cuenta como FAIL y no se evalua nada mas
   CGBDTModel model;
   bool loaded = model.LoadText(fgb);
   AuditCheck(name + " carga LoadText", loaded, loaded ? fgb : model.LastError());
   if(!loaded) { WriteReport(rep, name, kind, rows_d, -1.0, -1, "LOAD_FAIL"); return; }

   bool dims = (model.NFeatures() == nf) && (model.NClasses() == K);
   AuditCheck(name + " dimensiones", dims,
              "nf=" + IntegerToString(model.NFeatures()) + "/" + IntegerToString(nf) +
              " K=" + IntegerToString(model.NClasses()) + "/" + IntegerToString(K));
   if(!dims) { WriteReport(rep, name, kind, rows_d, -1.0, -1, "DIM_FAIL"); return; }

   //--- 2. ficheros de entrada y referencia (longitud exacta de filas y columnas)
   double X[], E[];
   string err = "";
   int nin = ReadMatrix(inf, nf, X, err, true);
   bool in_ok = (nin == rows_d);
   AuditCheck(name + " entradas leidas y finitas", in_ok,
              in_ok ? IntegerToString(nin) + " filas" : "filas=" + IntegerToString(nin) + " " + err);
   if(!in_ok) { WriteReport(rep, name, kind, rows_d, -1.0, -1, "INPUT_FAIL"); return; }

   int nexp = ReadMatrix(expf, cols, E, err, false);
   bool exp_ok = (nexp == rows_d);
   AuditCheck(name + " referencias leidas", exp_ok,
              exp_ok ? IntegerToString(nexp) + " filas" : "filas=" + IntegerToString(nexp) + " " + err);
   if(!exp_ok) { WriteReport(rep, name, kind, rows_d, -1.0, -1, "REF_FAIL"); return; }

   //--- 3. evaluacion fila a fila (x de longitud exacta nf)
   double maxerr = 0.0;
   long   mism   = 0;
   double x[];
   ArrayResize(x, nf);
   double out[];

   for(int r = 0; r < rows_d; r++)
     {
      for(int j = 0; j < nf; j++) x[j] = X[r * nf + j];

      if(kind == "regression")
        {
         double e = E[r * cols];
         maxerr = MathMax(maxerr, MathAbs(model.PredictRaw(x) - e));
         maxerr = MathMax(maxerr, MathAbs(model.PredictProba(x) - e));
        }
      else if(kind == "binary")
        {
         double ep = E[r * cols];
         double em = E[r * cols + 1];
         maxerr = MathMax(maxerr, MathAbs(model.PredictProba(x) - ep));
         maxerr = MathMax(maxerr, MathAbs(model.PredictRaw(x) - em));
         int want = (ep >= 0.5) ? 1 : 0;
         if(model.PredictClass(x) != want) mism++;
        }
      else if(kind == "multiclass_prob")
        {
         ArrayResize(out, 0);
         if(!model.PredictProba(x, out) || ArraySize(out) != K) { mism++; continue; }
         int best = 0;
         for(int k = 0; k < K; k++)
           {
            maxerr = MathMax(maxerr, MathAbs(out[k] - E[r * cols + k]));
            if(E[r * cols + k] > E[r * cols + best]) best = k;   // empate -> menor indice
           }
         if(model.PredictClass(x) != best) mism++;
        }
      else if(kind == "multiclass_label")
        {
         // multi:softmax: solo etiquetas. No se compara la probabilidad.
         if(model.PredictClass(x) != (int)MathRound(E[r * cols])) mism++;
        }
      else
        {
         AuditCheck(name + " tipo conocido", false, "tipo desconocido: " + kind);
         return;
        }
     }

   //--- 4. veredicto del caso
   string status;
   if(kind == "multiclass_label")
     {
      AuditCheck(name + " etiquetas iguales a XGBoost", mism == 0,
                 "filas=" + IntegerToString(rows_d) + " fallos=" + IntegerToString((int)mism));
      status = (mism == 0) ? "PASS_LABELS" : "FAIL_LABELS";
      WriteReport(rep, name, kind, rows_d, -1.0, mism, status);
      return;
     }

   AuditNear(name + " error maximo numerico", maxerr, 0.0, InpTolerance);
   AuditCheck(name + " clases/etiquetas", mism == 0,
              "filas=" + IntegerToString(rows_d) + " fallos=" + IntegerToString((int)mism));

   bool ok = (maxerr <= InpTolerance) && (mism == 0);
   status = ok ? "PASS" : "FAIL";
   if(ok && kind == "multiclass_prob") status = "PASS_PROB_PENDING_REVIEW";
   WriteReport(rep, name, kind, rows_d, maxerr, mism, status);
  }

//+------------------------------------------------------------------+
//| Punto de entrada                                                  |
//+------------------------------------------------------------------+
void OnStart()
  {
   AuditBegin("BRIDGE_EQUIVALENCE");

   int h = FileOpen(InpFixtureDir + "/cases.txt", FILE_READ | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
     {
      AuditCheck("cases.txt legible", false,
                 "copie tools/bridge/mt5/fixtures/* a MQL5\\Files\\" + InpFixtureDir + "\\");
      AuditEnd();
      return;
     }

   int rep = FileOpen(BRIDGE_REPORT, FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(rep != INVALID_HANDLE)
      FileWriteString(rep, "case|kind|rows|max_abs_err|mismatches|status\r\n");

   int ncases = 0;
   string p[];
   while(!FileIsEnding(h))
     {
      string line = CleanLine(FileReadString(h));
      if(StringLen(line) == 0) continue;
      if(StringSplit(line, '|', p) != 10)
        {
         AuditCheck("cases.txt linea valida", false, line);
         continue;
        }
      RunCase(p, rep);
      ncases++;
     }
   FileClose(h);
   if(rep != INVALID_HANDLE) FileClose(rep);

   AuditCheck("casos ejecutados", ncases > 0, "casos=" + IntegerToString(ncases));
   AuditEnd();
  }
//+------------------------------------------------------------------+
