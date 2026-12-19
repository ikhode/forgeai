//+------------------------------------------------------------------+
//|                                                    DataUtils.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai       |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_DATAUTILS_MQH
#define FORGEAI_DATAUTILS_MQH

//+------------------------------------------------------------------+
//| Versionado de artefactos persistidos                             |
//| El programa fija aqui su etiqueta (por ejemplo "v2.40_f2") para  |
//| que los archivos de una version no se reutilicen silenciosamente |
//| por otra version incompatible: pesos, replay buffer, estado de   |
//| operaciones abiertas y backups. Vacio por defecto, de modo que   |
//| los programas que no la fijen mantienen el comportamiento previo.|
//+------------------------------------------------------------------+
string g_forgeAIArtifactVersion = "";

//--- Fija la etiqueta de version saneando caracteres no validos en nombres
inline void ForgeAI_SetArtifactVersion(const string version) {
   string v = version;
   StringReplace(v, " ", "_");
   StringReplace(v, "\\", "_");
   StringReplace(v, "/", "_");
   StringReplace(v, ":", "_");
   StringReplace(v, "*", "_");
   StringReplace(v, "?", "_");
   StringReplace(v, "\"", "_");
   StringReplace(v, "<", "_");
   StringReplace(v, ">", "_");
   StringReplace(v, "|", "_");
   g_forgeAIArtifactVersion = v;
}

inline string ForgeAI_GetArtifactVersion() { return g_forgeAIArtifactVersion; }

//+------------------------------------------------------------------+
//| Nombre versionado generico (util para bases de datos u otros)    |
//+------------------------------------------------------------------+
inline string ForgeAI_GetVersionedName(const string base, const string ext = "") {
   string result = (base == "" || base == NULL) ? "ForgeAI_Artifact" : base;
   if(g_forgeAIArtifactVersion != "" && g_forgeAIArtifactVersion != NULL) {
      string tag = "_" + g_forgeAIArtifactVersion;
      if(StringFind(result, tag) < 0) result += tag;
   }
   if(ext != "" && ext != NULL && StringFind(result, ext) < 0) result += ext;
   return result;
}

//+------------------------------------------------------------------+
//| Generador estandarizado y adaptable de nombres de archivo .bin  |
//| Si _Symbol o Period() están disponibles, se incluyen para evitar |
//| corrupción de contexto; si no están disponibles, se excluyen.    |
//| La etiqueta de version se añade antes de la extension.           |
//+------------------------------------------------------------------+
inline string ForgeAI_GetBinaryFilename(const string prefix, const string symbol = "",
                                        ENUM_TIMEFRAMES tf = PERIOD_CURRENT, const ulong magic = 0) {
   // Delegado al kernel: una sola implementacion del esquema de nombres.
   SForgeAIIdentity id;
   id.symbol    = (symbol == "" || symbol == NULL) ? _Symbol : symbol;
   id.timeframe = (tf == PERIOD_CURRENT) ? (ENUM_TIMEFRAMES)Period() : tf;
   id.magic     = magic;
   id.schema    = "";
   id.version   = g_forgeAIArtifactVersion;
   id.tag       = "";
   return ForgeAI_BuildArtifactName(prefix, id, ".bin");
}

void ShuffleIndices(int &idx[], int n) {
   // Un array no dimensionado provocaba "array out of range": se ajusta aqui.
   if(n < 0) n = 0;
   if(ArraySize(idx) < n) ArrayResize(idx, n);
   for(int i = n - 1; i > 0; i--) { int j = MathRand() % (i + 1); int t = idx[i]; idx[i] = idx[j]; idx[j] = t; }
}

void ArangeIndices(int &idx[], int n) {
   ArrayResize(idx, n); for(int i = 0; i < n; i++) idx[i] = i;
}

int TrainValSplit(int totalSamples, double valFraction = 0.2) {
   if(totalSamples <= 0) return 0;
   valFraction = MathMax(0.0, MathMin(0.9, valFraction));
   return (int)MathMax(1.0, MathMin((double)totalSamples, MathRound(totalSamples * (1.0 - valFraction))));
}

void CreateWindows(const double &series[], int windowSize,
                   double &X[], double &y[], int &samples) {
   int n = ArraySize(series);
   if(windowSize < 1 || n <= windowSize) { samples = 0; ArrayResize(X, 0); ArrayResize(y, 0); return; }
   samples = n - windowSize;
   ArrayResize(X, samples * windowSize); ArrayResize(y, samples);
   for(int i = 0; i < samples; i++) {
      for(int j = 0; j < windowSize; j++) X[i * windowSize + j] = series[i + j];
      y[i] = series[i + windowSize];
   }
}

#endif
