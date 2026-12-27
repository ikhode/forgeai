//+------------------------------------------------------------------+
//|                                ForgeAI_BridgeEquivalence.mq5     |
//|  Compara CGBDTModel::LoadText + Predict* con las referencias      |
//|  reales de XGBoost / LightGBM generadas por gen_fixtures.py.      |
//|                                                                   |
//|  ESTADO: NO COMPILADO NI EJECUTADO. Pendiente de MetaEditor y MT5.|
//|  Un resultado solo cuenta cuando AUDIT SUMMARY y el informe        |
//|  ForgeAI_Bridge_Report.txt se generan en MT5 y pasan check_report. |
//|                                                                   |
//|  Reglas de este arnes:                                            |
//|   - Un fallo de carga de un caso valido es FAIL (LOAD_FAIL).      |
//|   - Un caso negativo (load_reject) debe ser RECHAZADO por LoadText.|
//|   - Longitud de entrada exacta: x[] tiene NFeatures() elementos.  |
//|   - Entradas finitas; NaN/Inf no estan cubiertos por el contrato. |
//|   - Cada comparacion cuenta como check; el numero de checks debe  |
//|     coincidir con el esperado por el tipo de caso.               |
//|   - multi:softmax / multiclass_label: solo se comparan etiquetas. |
//|   - multiclass_prob: probabilidades, margen clase 0 y etiqueta;   |
//|     no se declara equivalencia hasta que el informe lo confirme  |
//|     en MT5.                                                      |
//+------------------------------------------------------------------+
#property strict
#property script_show_inputs

#include <ForgeAI/ForgeAI.mqh>
#include "../../../Scripts/ForgeAI_Audit/AuditHarness.mqh"

input string InpFixtureDir = "forgeai_bridge";   // carpeta bajo MQL5\Files
input double InpTolerance  = 1e-5;               // error absoluto maximo

#define BRIDGE_REPORT  "ForgeAI_Bridge_Report.txt"
#define REPORT_VERSION "forgeai-bridge-equivalence/2"
#define REPORT_HEADER  "case|kind|methods|rows|checks|max_abs_err|worst_row|worst_col|expected|observed|mismatches|status|detail"

//+------------------------------------------------------------------+
//| Estadisticas de un caso                                           |
//+------------------------------------------------------------------+
struct BridgeStats
  {
   long   checks;        // comparaciones ejecutadas
   long   mismatches;    // etiquetas/clases distintas o salidas no finitas
   double max_err;       // error absoluto maximo de las comparaciones numericas
   long   worst_row;     // fila del peor error (-1 si no hubo comparaciones)
   long   worst_col;     // columna del peor error
   double worst_exp;     // referencia en el peor caso
   double worst_obs;     // valor observado en el peor caso
   bool   has_numeric;   // true si hubo al menos una comparacion numerica
  };

void StatsInit(BridgeStats &s)
  {
   s.checks = 0;
   s.mismatches = 0;
   s.max_err = 0.0;
   s.worst_row = -1;
   s.worst_col = -1;
   s.worst_exp = 0.0;
   s.worst_obs = 0.0;
   s.has_numeric = false;
  }

//--- una comparacion numerica (cuenta como check)
void StatsNumeric(BridgeStats &s, const double obs, const double want, const int row, const int col)
  {
   s.checks++;
   s.has_numeric = true;
   if(!MathIsValidNumber(obs))
     {
      s.mismatches++;
      s.max_err = 1.0e308;
      s.worst_row = row;
      s.worst_col = col;
      s.worst_exp = want;
      s.worst_obs = obs;
      return;
     }
   double e = MathAbs(obs - want);
   if(s.worst_row < 0 || e > s.max_err)
     {
      s.max_err = e;
      s.worst_row = row;
      s.worst_col = col;
      s.worst_exp = want;
      s.worst_obs = obs;
     }
  }

//--- una comparacion de clase/etiqueta (cuenta como check)
void StatsClass(BridgeStats &s, const int got, const int want, const int row)
  {
   s.checks++;
   if(got != want)
     {
      s.mismatches++;
      if(!s.has_numeric && s.worst_row < 0)
        {
         s.worst_row = row;
         s.worst_exp = want;
         s.worst_obs = got;
        }
     }
  }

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
//| Token numerico estricto: solo digitos, signo, punto y exponente.  |
//| StringToDouble devuelve 0.0 en silencio ante texto basura; esto   |
//| evita que un fixture corrupto pase como valor valido.             |
//+------------------------------------------------------------------+
bool IsNumericToken(const string t)
  {
   int n = StringLen(t);
   if(n == 0) return false;
   for(int i = 0; i < n; i++)
     {
      ushort c = StringGetCharacter(t, i);
      bool ok = (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E';
      if(!ok) return false;
     }
   return true;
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
         if(!IsNumericToken(parts[j]))
           {
            err = "fila " + IntegerToString(rows) + " columna " + IntegerToString(j) + ": token no numerico";
            FileClose(h);
            return -2;
           }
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
//| Metodos que el arnes invoca por tipo de caso (tambien en informe) |
//+------------------------------------------------------------------+
string MethodsFor(const string kind)
  {
   if(kind == "regression")       return "LoadText;NFeatures;NClasses;PredictRaw;PredictProba";
   if(kind == "binary")           return "LoadText;NFeatures;NClasses;PredictProba;PredictRaw;PredictClass";
   if(kind == "multiclass_prob")  return "LoadText;NFeatures;NClasses;PredictProba(x,out);PredictRaw;PredictClass";
   if(kind == "multiclass_label") return "LoadText;NFeatures;NClasses;PredictClass";
   if(kind == "load_reject")      return "LoadText";
   return "none";
  }

//+------------------------------------------------------------------+
//| Checks que debe ejecutar cada tipo (-1 si el tipo es desconocido) |
//+------------------------------------------------------------------+
long ExpectedChecks(const string kind, const int rows, const int K)
  {
   if(kind == "regression")       return 2 * rows;
   if(kind == "binary")           return 3 * rows;
   if(kind == "multiclass_prob")  return (long)(K + 2) * rows;
   if(kind == "multiclass_label") return rows;
   if(kind == "load_reject")      return 1;
   return -1;
  }

//+------------------------------------------------------------------+
//| Columnas de la referencia por tipo (-1 si el tipo es desconocido)  |
//+------------------------------------------------------------------+
int ExpectedCols(const string kind, const int K)
  {
   if(kind == "regression")       return 1;
   if(kind == "binary")           return 2;
   if(kind == "multiclass_prob")  return K + 1;
   if(kind == "multiclass_label") return 1;
   return -1;
  }

//+------------------------------------------------------------------+
//| Escribe una linea del informe (13 campos, ver REPORT_HEADER)      |
//+------------------------------------------------------------------+
void WriteRecord(const int rep, const string name, const string kind, const string methods,
                 const int rows, const BridgeStats &s, const string status, const string detail)
  {
   if(rep == INVALID_HANDLE) return;

   string det = detail;
   StringReplace(det, "|", "/");
   StringReplace(det, "\r", " ");
   StringReplace(det, "\n", " ");

   string maxtxt = s.has_numeric ? DoubleToString(s.max_err, 12) : "n/a";
   string ex = "n/a";
   string ob = "n/a";
   if(s.has_numeric)
     {
      ex = DoubleToString(s.worst_exp, 12);
      ob = DoubleToString(s.worst_obs, 12);
     }
   else if(s.worst_row >= 0)
     {
      ex = DoubleToString(s.worst_exp, 0);
      ob = DoubleToString(s.worst_obs, 0);
     }

   string line = name + "|" + kind + "|" + methods + "|" +
                 IntegerToString(rows) + "|" +
                 IntegerToString(s.checks) + "|" +
                 maxtxt + "|" +
                 IntegerToString((int)s.worst_row) + "|" +
                 IntegerToString((int)s.worst_col) + "|" +
                 ex + "|" + ob + "|" +
                 IntegerToString(s.mismatches) + "|" +
                 status + "|" + det + "\r\n";
   FileWriteString(rep, line);
  }

//+------------------------------------------------------------------+
//| Ejecuta un caso. p[] = campos de cases.txt (10 columnas)          |
//| Devuelve true solo si el caso queda PASS / PASS_LABELS / REJECT_OK|
//+------------------------------------------------------------------+
bool RunCase(const string &p[], const int rep)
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
   string methods = MethodsFor(kind);

   AuditSection(name + " [" + kind + "]");

   BridgeStats s;
   StatsInit(s);

   long want = ExpectedChecks(kind, rows_d, K);
   if(want < 0)
     {
      AuditCheck(name + " tipo conocido", false, "tipo desconocido: " + kind);
      WriteRecord(rep, name, kind, methods, rows_d, s, "UNKNOWN_KIND", "tipo desconocido");
      return false;
     }

   //--- 1. carga
   CGBDTModel model;
   bool loaded = model.LoadText(fgb);

   if(kind == "load_reject")
     {
      s.checks = 1;
      if(loaded) s.mismatches = 1;
      bool rejected = !loaded;
      string why = rejected ? model.LastError() : "LoadText acepto un fichero invalido";
      AuditCheck(name + " LoadText rechaza el fichero invalido", rejected, why);
      WriteRecord(rep, name, kind, methods, 0, s, rejected ? "REJECT_OK" : "REJECT_FAIL", why);
      return rejected;
     }

   AuditCheck(name + " carga LoadText", loaded, loaded ? fgb : model.LastError());
   if(!loaded)
     {
      WriteRecord(rep, name, kind, methods, rows_d, s, "LOAD_FAIL", model.LastError());
      return false;
     }

   //--- 2. dimensiones y referencias
   bool dims = (model.NFeatures() == nf) && (model.NClasses() == K);
   AuditCheck(name + " dimensiones NFeatures/NClasses", dims,
              "nf=" + IntegerToString(model.NFeatures()) + " esperado " + IntegerToString(nf) +
              "; K=" + IntegerToString(model.NClasses()) + " esperado " + IntegerToString(K));
   if(!dims)
     {
      WriteRecord(rep, name, kind, methods, rows_d, s, "DIM_FAIL", "nf o K distintos del manifiesto");
      return false;
     }

   if(cols != ExpectedCols(kind, K))
     {
      AuditCheck(name + " columnas de referencia", false, "cols=" + IntegerToString(cols));
      WriteRecord(rep, name, kind, methods, rows_d, s, "REF_FAIL", "columnas de referencia inesperadas");
      return false;
     }

   double X[], E[];
   string err = "";
   int nin = ReadMatrix(inf, nf, X, err, true);
   bool in_ok = (nin == rows_d);
   AuditCheck(name + " entradas leidas, finitas y de longitud exacta", in_ok,
              in_ok ? IntegerToString(nin) + " filas" : "filas=" + IntegerToString(nin) + " " + err);
   if(!in_ok)
     {
      WriteRecord(rep, name, kind, methods, rows_d, s, "INPUT_FAIL", "entradas: " + err);
      return false;
     }

   int nexp = ReadMatrix(expf, cols, E, err, false);
   bool exp_ok = (nexp == rows_d);
   AuditCheck(name + " referencias leidas", exp_ok,
              exp_ok ? IntegerToString(nexp) + " filas" : "filas=" + IntegerToString(nexp) + " " + err);
   if(!exp_ok)
     {
      WriteRecord(rep, name, kind, methods, rows_d, s, "REF_FAIL", "referencias: " + err);
      return false;
     }

   //--- 3. evaluacion fila a fila; x[] tiene exactamente nf elementos
   double x[];
   ArrayResize(x, nf);
   double out[];

   for(int r = 0; r < rows_d; r++)
     {
      for(int j = 0; j < nf; j++) x[j] = X[r * nf + j];

      if(kind == "regression")
        {
         double e = E[r * cols];
         StatsNumeric(s, model.PredictRaw(x),   e, r, 0);
         StatsNumeric(s, model.PredictProba(x), e, r, 0);
        }
      else if(kind == "binary")
        {
         double ep = E[r * cols];
         double em = E[r * cols + 1];
         StatsNumeric(s, model.PredictProba(x), ep, r, 0);
         StatsNumeric(s, model.PredictRaw(x),   em, r, 1);
         StatsClass(s, model.PredictClass(x), (ep >= 0.5) ? 1 : 0, r);
        }
      else if(kind == "multiclass_prob")
        {
         ArrayResize(out, 0);
         if(!model.PredictProba(x, out) || ArraySize(out) != K)
           {
            s.mismatches++;   // sin comparaciones: CHECKS_FAIL lo reflejara
            continue;
           }
         int best = 0;
         for(int k = 0; k < K; k++)
           {
            StatsNumeric(s, out[k], E[r * cols + k], r, k);
            if(E[r * cols + k] > E[r * cols + best]) best = k;   // empate -> menor indice
           }
         // Columna K: margen de clase 0 (suma de todas las rondas, base incluida).
         StatsNumeric(s, model.PredictRaw(x), E[r * cols + K], r, K);
         StatsClass(s, model.PredictClass(x), best, r);
        }
      else // multiclass_label: multi:softmax, solo etiquetas
        {
         StatsClass(s, model.PredictClass(x), (int)MathRound(E[r * cols]), r);
        }
     }

   //--- 4. veredicto
   bool numeric = s.has_numeric;
   string status;
   bool pass;
   if(s.checks != want)
     {
      status = "CHECKS_FAIL";
      pass = false;
     }
   else if(s.mismatches > 0)
     {
      status = (kind == "multiclass_label") ? "FAIL_LABELS" : "FAIL";
      pass = false;
     }
   else if(numeric && s.max_err > InpTolerance)
     {
      status = "FAIL";
      pass = false;
     }
   else
     {
      status = (kind == "multiclass_label") ? "PASS_LABELS" : "PASS";
      pass = true;
     }

   if(numeric)
      AuditNear(name + " error maximo numerico", s.max_err, 0.0, InpTolerance);
   AuditCheck(name + " checks ejecutados", s.checks == want,
              "checks=" + IntegerToString(s.checks) + " esperados=" + IntegerToString(want));
   AuditCheck(name + " clases/etiquetas", s.mismatches == 0,
              "fallos=" + IntegerToString(s.mismatches));

   WriteRecord(rep, name, kind, methods, rows_d, s, status, "");
   return pass;
  }

//+------------------------------------------------------------------+
//| Constantes de C++ del consumidor: prueba del parser numerico      |
//+------------------------------------------------------------------+
void ParserSelfCheck()
  {
   AuditSection("parser StringToDouble (precision de fronteras)");
   double a = StringToDouble("0.10000000149011612");
   AuditCheck("StringToDouble(float32(0.1)) == literal", a == 0.10000000149011612,
              "got=" + DoubleToString(a, 16));
   double b = StringToDouble("1e-05");
   AuditCheck("StringToDouble(1e-05) == literal", b == 1e-05, "got=" + DoubleToString(b, 16));
   double c = StringToDouble("-3.0");
   AuditCheck("StringToDouble(-3.0) == literal", c == -3.0, "got=" + DoubleToString(c, 16));
  }

//+------------------------------------------------------------------+
//| Punto de entrada                                                  |
//+------------------------------------------------------------------+
void OnStart()
  {
   AuditBegin("BRIDGE_EQUIVALENCE");
   ParserSelfCheck();

   int h = FileOpen(InpFixtureDir + "/cases.txt", FILE_READ | FILE_TXT | FILE_ANSI);
   if(h == INVALID_HANDLE)
     {
      AuditCheck("cases.txt legible", false,
                 "copie tools\\bridge\\mt5\\fixtures\\* a MQL5\\Files\\" + InpFixtureDir + "\\");
      AuditEnd();
      return;
     }

   int rep = FileOpen(BRIDGE_REPORT, FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(rep == INVALID_HANDLE)
     {
      FileClose(h);
      AuditCheck("informe abierto para escritura", false, BRIDGE_REPORT);
      AuditEnd();
      return;
     }
   FileWriteString(rep, "# " + REPORT_VERSION + "\r\n");
   FileWriteString(rep, "# tolerance=" + DoubleToString(InpTolerance, 10) + "\r\n");
   FileWriteString(rep, "# terminal_build=" + IntegerToString((int)TerminalInfoInteger(TERMINAL_BUILD)) + "\r\n");
   FileWriteString(rep, REPORT_HEADER + "\r\n");

   long n = 0;
   long npass = 0;
   long nfail = 0;
   long nmalformed = 0;
   string p[];
   while(!FileIsEnding(h))
     {
      string line = CleanLine(FileReadString(h));
      if(StringLen(line) == 0) continue;
      if(StringSplit(line, '|', p) != 10)
        {
         AuditCheck("cases.txt linea valida", false, line);
         nmalformed++;
         continue;
        }
      n++;
      if(RunCase(p, rep)) npass++;
      else                nfail++;
     }
   FileClose(h);

   FileWriteString(rep, "END|cases=" + IntegerToString(n) +
                        "|pass=" + IntegerToString(npass) +
                        "|fail=" + IntegerToString(nfail) +
                        "|malformed=" + IntegerToString(nmalformed) + "\r\n");
   FileClose(rep);

   AuditCheck("casos ejecutados", n > 0, "casos=" + IntegerToString(n));
   AuditEnd();
  }
//+------------------------------------------------------------------+
