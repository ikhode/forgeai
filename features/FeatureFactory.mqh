//+------------------------------------------------------------------+
//|                                               FeatureFactory.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                                          https://github.com/ikhode/forgeai
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_FEATUREFACTORY_MQH
#define FORGEAI_FEATUREFACTORY_MQH

#include "../core/MathOps.mqh"

//+------------------------------------------------------------------+
//| CFeatureFactory: features automaticas a partir de velas          |
//|                                                                  |
//| Objetivo: que un usuario final pueda montar un experimento       |
//| cambiando UNA linea (la receta) en vez de escribir ingenieria    |
//| de features a mano.                                              |
//|                                                                  |
//| Reglas de diseno (no negociables):                               |
//|  1) SOLO velas cerradas. Ninguna feature usa la vela en curso,    |
//|     asi que no hay repintado ni fuga hacia el futuro.            |
//|  2) TODAS las features son adimensionales: distancias divididas   |
//|     por ATR, osciladores en [-1,1] o ratios. Una feature en      |
//|     unidades de precio satura en un simbolo y vale 0 en otro     |
//|     (fue el bug de escala de este framework con BTCUSD).         |
//|  3) Salida acotada a [-6,6] para que el escalador y el gradiente  |
//|     no se vayan de rango.                                        |
//|  4) Deterministas: mismo historico -> misma matriz. Sin aleatorio.|
//|                                                                  |
//| Uso tipico:                                                      |
//|   CFeatureFactory ff;                                            |
//|   ff.Configure("all,-time");        // receta                     |
//|   matrix X; int first = 0;                                       |
//|   ff.BuildMatrix(rates, X, first);  // rates cronologico (false)  |
//|   // X: filas = velas validas, columnas = ff.Count()              |
//+------------------------------------------------------------------+

//--- Numero total de features del catalogo (el maximo disponible) ---
#define FEATF_TOTAL 49

//+------------------------------------------------------------------+
//| Familias de features (tokens usados en la receta)                |
//+------------------------------------------------------------------+
enum ENUM_FEATF_GROUP
{
   FG_RET = 0,   // ret      Retornos normalizados por ATR
   FG_MOM,       // mom      Momentum y direccion
   FG_VOL,       // vol      Volatilidad
   FG_CANDLE,    // candle   Forma de la vela
   FG_POS,       // pos      Posicion dentro del rango
   FG_VOLUME,    // volume   Volumen y spread
   FG_TIME,      // time     Hora y dia (ciclicos)
   FG_STATS,     // stats    Estadistica de retornos
   FG_PATTERN,   // pattern  Patrones de 1-3 velas
   FG_REGIME,    // regime   Regimen de tendencia
   FG_COUNT
};

//+------------------------------------------------------------------+
//| Presets: punto de partida para no escribir una receta            |
//+------------------------------------------------------------------+
enum ENUM_FEATF_PRESET
{
   FEATF_PRESET_MINIMAL = 0,   // ret + vol (7 features)
   FEATF_PRESET_TREND   = 1,   // ret + mom + pos + regime (21)
   FEATF_PRESET_MEANREV = 2,   // stats + candle + pos (14)
   FEATF_PRESET_VOLAT   = 3,   // vol + volume (10)
   FEATF_PRESET_MICRO   = 4,   // candle + pattern + volume (15)
   FEATF_PRESET_FULL    = 5    // catalogo completo (49)
};

//+------------------------------------------------------------------+
//| Catalogo: nombres estables y familia de cada feature             |
//| El nombre es la clave publica (se persiste en artefactos y DB),  |
//| asi que NO debe renombrarse sin subir la version de esquema.     |
//+------------------------------------------------------------------+
string g_ffFeatureNames[FEATF_TOTAL] =
{
   // FG_RET
   "ret1", "ret3", "ret5", "ret10", "ret20", "gap",
   // FG_MOM
   "rsi14", "emaDist", "emaSlope", "macd", "roc10", "dmIdx",
   // FG_VOL
   "atrPct", "atrRatio", "std20", "rangeAtr", "trRatio",
   // FG_CANDLE
   "bodyRatio", "upperWick", "lowerWick", "clv", "upStreak",
   // FG_POS
   "distHigh20", "distLow20", "posRange20", "donchWidth", "distEma50",
   // FG_VOLUME
   "volRatio", "volZ", "realVolRatio", "spreadAtr", "spreadZ",
   // FG_TIME
   "hourSin", "hourCos", "dowSin", "dowCos",
   // FG_STATS
   "zClose20", "autocorr1", "skew20", "kurt20",
   // FG_PATTERN
   "engulfing", "doji", "insideBar", "threeBar", "outsideBar",
   // FG_REGIME
   "efficiency", "adxProxy", "atrSlope", "emaCross"
};

int g_ffFeatureGroup[FEATF_TOTAL] =
{
   FG_RET,   FG_RET,   FG_RET,   FG_RET,   FG_RET,   FG_RET,
   FG_MOM,   FG_MOM,   FG_MOM,   FG_MOM,   FG_MOM,   FG_MOM,
   FG_VOL,   FG_VOL,   FG_VOL,   FG_VOL,   FG_VOL,
   FG_CANDLE, FG_CANDLE, FG_CANDLE, FG_CANDLE, FG_CANDLE,
   FG_POS,   FG_POS,   FG_POS,   FG_POS,   FG_POS,
   FG_VOLUME, FG_VOLUME, FG_VOLUME, FG_VOLUME, FG_VOLUME,
   FG_TIME,  FG_TIME,  FG_TIME,  FG_TIME,
   FG_STATS, FG_STATS, FG_STATS, FG_STATS,
   FG_PATTERN, FG_PATTERN, FG_PATTERN, FG_PATTERN, FG_PATTERN,
   FG_REGIME, FG_REGIME, FG_REGIME, FG_REGIME
};

string g_ffGroupNames[FG_COUNT] =
{
   "ret", "mom", "vol", "candle", "pos",
   "volume", "time", "stats", "pattern", "regime"
};

//+------------------------------------------------------------------+
//| Velas minimas que necesita cada feature para ser valida.          |
//| Se usa para arrancar la matriz lo antes posible: con la receta    |
//| "ret1" no tiene sentido descartar 200 velas de warmup.            |
//+------------------------------------------------------------------+
int g_ffLookback[FEATF_TOTAL] =
{
   2, 4, 6, 11, 21, 2,                      // ret
   15, 80, 83, 104, 11, 15,                // mom (EMA sembrada con 4*periodo)
   15, 25, 22, 2, 15,                      // vol
   2, 2, 2, 2, 6,                          // candle
   21, 21, 21, 21, 200,                    // pos (EMA50)
   21, 22, 21, 15, 22,                     // volume
   1, 1, 1, 1,                             // time
   21, 22, 22, 22,                         // stats
   2, 2, 2, 3, 2,                          // pattern
   21, 15, 25, 200                         // regime (EMA50)
};

//+------------------------------------------------------------------+
//| CFeatureFactory                                                  |
//+------------------------------------------------------------------+
class CFeatureFactory
{
private:
   bool           m_enabled[FEATF_TOTAL];
   int            m_index[];      // indices habilitados, en orden de catalogo
   int            m_count;
   int            m_warmup;
   string         m_recipe;
   double         m_point;        // tamano de punto para spread; 0 = autodetectar

   //--- Accesos con indice acotado: nunca fuera de rango aunque la
   //--- receta pida menos warmup que el lookback de una feature apagada.
   double CAt(const MqlRates &r[], const int i, const int k) const
   { return r[MathMax(0, i - k)].close; }
   double OAt(const MqlRates &r[], const int i, const int k) const
   { return r[MathMax(0, i - k)].open; }
   double HAt(const MqlRates &r[], const int i, const int k) const
   { return r[MathMax(0, i - k)].high; }
   double LAt(const MqlRates &r[], const int i, const int k) const
   { return r[MathMax(0, i - k)].low; }
   double TvAt(const MqlRates &r[], const int i, const int k) const
   { return (double)r[MathMax(0, i - k)].tick_volume; }
   double RvAt(const MqlRates &r[], const int i, const int k) const
   { return (double)r[MathMax(0, i - k)].real_volume; }
   double SpAt(const MqlRates &r[], const int i, const int k) const
   { return (double)r[MathMax(0, i - k)].spread; }

   double TrAt(const MqlRates &r[], const int i) const
   {
      double hi = r[i].high, lo = r[i].low;
      double tr = hi - lo;
      if(i > 0)
      {
         double pc = r[i - 1].close;
         double dh = MathAbs(hi - pc);
         double dl = MathAbs(lo - pc);
         if(dh > tr) tr = dh;
         if(dl > tr) tr = dl;
      }
      return tr;
   }

   double AtrAt(const MqlRates &r[], const int i, const int p) const
   {
      int from = MathMax(1, i - p + 1);
      if(i < 1) return 0.0;
      double s = 0.0;
      int    cnt = 0;
      for(int k = from; k <= i; k++) { s += TrAt(r, k); cnt++; }
      return (cnt > 0) ? (s / (double)cnt) : 0.0;
   }

   // EMA aproximada: se siembra con el cierre 4*periodo atras para que el
   // valor no dependa de todo el historico (coste O(periodo) por vela).
   double EmaAt(const MqlRates &r[], const int i, const int p) const
   {
      if(i < 1) return r[i].close;
      int start = MathMax(1, i - 4 * p);
      double a   = 2.0 / (p + 1.0);
      double ema = r[start - 1].close;
      for(int k = start; k <= i; k++)
         ema = a * r[k].close + (1.0 - a) * ema;
      return ema;
   }

   double RsiAt(const MqlRates &r[], const int i, const int p) const
   {
      if(i < p) return 50.0;
      double g = 0.0, l = 0.0;
      for(int k = i - p + 1; k <= i; k++)
      {
         double d = r[k].close - r[k - 1].close;
         if(d > 0.0) g += d; else l -= d;
      }
      if(g + l <= 0.0) return 50.0;
      return 100.0 * g / (g + l);
   }

   double AvgTv(const MqlRates &r[], const int i, const int p) const
   {
      double s = 0.0;
      for(int k = 0; k < p; k++) s += TvAt(r, i, k);
      return s / (double)p;
   }
   double AvgRv(const MqlRates &r[], const int i, const int p) const
   {
      double s = 0.0;
      for(int k = 0; k < p; k++) s += RvAt(r, i, k);
      return s / (double)p;
   }
   double AvgSp(const MqlRates &r[], const int i, const int p) const
   {
      double s = 0.0;
      for(int k = 0; k < p; k++) s += SpAt(r, i, k);
      return s / (double)p;
   }
   double StdSp(const MqlRates &r[], const int i, const int p) const
   {
      double m = AvgSp(r, i, p);
      double v = 0.0;
      for(int k = 0; k < p; k++) { double d = SpAt(r, i, k) - m; v += d * d; }
      return MathSqrt(v / (double)p);
   }
   double StdTv(const MqlRates &r[], const int i, const int p) const
   {
      double m = AvgTv(r, i, p);
      double v = 0.0;
      for(int k = 0; k < p; k++) { double d = TvAt(r, i, k) - m; v += d * d; }
      return MathSqrt(v / (double)p);
   }
   double StdClose(const MqlRates &r[], const int i, const int p) const
   {
      double m = 0.0;
      for(int k = 0; k < p; k++) m += CAt(r, i, k);
      m /= (double)p;
      double v = 0.0;
      for(int k = 0; k < p; k++) { double d = CAt(r, i, k) - m; v += d * d; }
      return MathSqrt(v / (double)p);
   }

   void Reset()
   {
      for(int i = 0; i < FEATF_TOTAL; i++) m_enabled[i] = false;
      ArrayResize(m_index, 0);
      m_count  = 0;
      m_warmup = 1;
      m_recipe = "none";
   }

   void Rebuild()
   {
      ArrayResize(m_index, FEATF_TOTAL);
      m_count  = 0;
      m_warmup = 1;
      for(int i = 0; i < FEATF_TOTAL; i++)
      {
         if(!m_enabled[i]) continue;
         m_index[m_count++] = i;
         if(g_ffLookback[i] > m_warmup) m_warmup = g_ffLookback[i];
      }
      ArrayResize(m_index, m_count);
   }

   bool EnableGroup(const int g, const bool on)
   {
      if(g < 0 || g >= FG_COUNT) return false;
      for(int i = 0; i < FEATF_TOTAL; i++)
         if(g_ffFeatureGroup[i] == g) m_enabled[i] = on;
      return true;
   }

   int FindGroup(const string token) const
   {
      for(int g = 0; g < FG_COUNT; g++)
         if(g_ffGroupNames[g] == token) return g;
      return -1;
   }

   int FindFeature(const string token) const
   {
      for(int i = 0; i < FEATF_TOTAL; i++)
         { string nm = g_ffFeatureNames[i]; StringToLower(nm); if(nm == token) return i; }
      return -1;
   }

   //--- Todas las features, en orden de catalogo.
   void ComputeFull(const MqlRates &r[], const int i, double &f[]) const
   {
      double point = (m_point > 0.0) ? m_point : SymbolInfoDouble(_Symbol, SYMBOL_POINT);
      if(point <= 0.0) point = 1.0;

      double c  = CAt(r, i, 0);
      double o  = OAt(r, i, 0);
      double h  = HAt(r, i, 0);
      double l  = LAt(r, i, 0);
      double atr = AtrAt(r, i, 14);
      if(atr <= 0.0 || !MathIsValidNumber(atr)) atr = MathMax(c * 1e-5, FORGEAI_EPSILON);

      double rng = h - l;

      //--- FG_RET: retornos en unidades de ATR (comparables entre simbolos).
      f[0]  = (c - CAt(r, i, 1))  / atr;
      f[1]  = (c - CAt(r, i, 3))  / atr;
      f[2]  = (c - CAt(r, i, 5))  / atr;
      f[3]  = (c - CAt(r, i, 10)) / atr;
      f[4]  = (c - CAt(r, i, 20)) / atr;
      f[5]  = (o - CAt(r, i, 1))  / atr;

      //--- FG_MOM
      f[6]  = (RsiAt(r, i, 14) - 50.0) / 50.0;
      f[7]  = (c - EmaAt(r, i, 20)) / atr;
      f[8]  = (EmaAt(r, i, 20) - EmaAt(r, MathMax(0, i - 3), 20)) / atr;
      f[9]  = (EmaAt(r, i, 12) - EmaAt(r, i, 26)) / atr;
      f[10] = (c - CAt(r, i, 10)) / atr;
      double sumTr = 0.0, sumPos = 0.0, sumNeg = 0.0, sumAbs = 0.0;
      for(int k = ((i - 13 > 1) ? (i - 13) : 1); k <= i; k++)
      {
         double up = r[k].high - r[k - 1].high;
         double dn = r[k - 1].low - r[k].low;
         double pdm = (up > dn && up > 0.0) ? up : 0.0;
         double ndm = (dn > up && dn > 0.0) ? dn : 0.0;
         sumPos += pdm;
         sumNeg += ndm;
         sumAbs += MathAbs(pdm - ndm);
         sumTr  += TrAt(r, k);
      }
      f[11] = SafeDiv(sumPos - sumNeg, sumPos + sumNeg);

      //--- FG_VOL
      f[12] = SafeDiv(atr, c) * 100.0;
      double atrPast = AtrAt(r, MathMax(1, i - 10), 14);
      f[13] = SafeDiv(atr, atrPast) - 1.0;
      f[14] = SafeDiv(StdClose(r, i, 20), atr);
      f[15] = SafeDiv(rng, atr);
      f[16] = SafeDiv(TrAt(r, i), atr);

      //--- FG_CANDLE: forma de la vela, invariante a la escala del precio.
      f[17] = SafeDiv(c - o, rng);
      f[18] = SafeDiv(h - MathMax(o, c), rng);
      f[19] = SafeDiv(MathMin(o, c) - l, rng);
      f[20] = SafeDiv(2.0 * (c - l), rng) - 1.0;
      int streak = 0;
      for(int k = 0; k < 5; k++)
      {
         double d = CAt(r, i, k) - CAt(r, i, k + 1);
         if(d > 0.0 && streak >= 0) streak++;
         else if(d < 0.0 && streak <= 0) streak--;
         else break;
      }
      f[21] = (double)streak / 5.0;

      //--- FG_POS: donde esta el precio dentro de su rango reciente.
      double hh = h, ll = l;
      for(int k = 0; k < 20; k++)
      {
         if(HAt(r, i, k) > hh) hh = HAt(r, i, k);
         if(LAt(r, i, k) < ll) ll = LAt(r, i, k);
      }
      f[22] = SafeDiv(hh - c, atr);
      f[23] = SafeDiv(c - ll, atr);
      f[24] = SafeDiv(c - ll, hh - ll) - 0.5;
      // Ancho Donchian escalado por el recorrido esperado de 20 velas
      // (ATR*sqrt(20)): sin esto el ratio bruto vale 3-6 y satura el clamp.
      f[25] = SafeDiv(hh - ll, atr * MathSqrt(20.0));
      f[26] = (c - EmaAt(r, i, 50)) / atr;

      //--- FG_VOLUME: volumen relativo y coste relativo.
      double atv = AvgTv(r, i, 20);
      double stv = StdTv(r, i, 20);
      f[27] = SafeDiv(TvAt(r, i, 0), atv);
      f[28] = SafeDiv(TvAt(r, i, 0) - atv, stv);
      double arv = AvgRv(r, i, 20);
      f[29] = (arv > 0.0) ? SafeDiv(RvAt(r, i, 0), arv) : 0.0;
      f[30] = SafeDiv(SpAt(r, i, 0) * point, atr);
      f[31] = SafeDiv(SpAt(r, i, 0) - AvgSp(r, i, 20), StdSp(r, i, 20));

      //--- FG_TIME: ciclicos (hour=23 y hour=0 son vecinos, no extremos).
      double hh24 = (double)(r[i].time / 3600 % 24);
      double dow  = (double)((r[i].time / 86400 + 4) % 7);   // epoch: 1970-01-01 = jueves
      f[32] = MathSin(2.0 * M_PI * hh24 / 24.0);
      f[33] = MathCos(2.0 * M_PI * hh24 / 24.0);
      f[34] = MathSin(2.0 * M_PI * dow / 7.0);
      f[35] = MathCos(2.0 * M_PI * dow / 7.0);

      //--- FG_STATS: forma de la distribucion de retornos recientes.
      double rets[20];
      double rmean = 0.0;
      for(int k = 0; k < 20; k++)
      {
         rets[k] = CAt(r, i, k) - CAt(r, i, k + 1);
         rmean += rets[k];
      }
      rmean /= 20.0;
      double m2 = 0.0, m3 = 0.0, m4 = 0.0;
      for(int k = 0; k < 20; k++)
      {
         double d = rets[k] - rmean;
         m2 += d * d;
         m3 += d * d * d;
         m4 += d * d * d * d;
      }
      m2 /= 20.0; m3 /= 20.0; m4 /= 20.0;
      f[36] = SafeDiv(c - (EmaAt(r, i, 20)), StdClose(r, i, 20));
      double sxy = 0.0, sxx = 0.0, syy = 0.0;
      for(int k = 0; k < 19; k++)
      {
         double a = rets[k], b = rets[k + 1];
         sxy += a * b;
         sxx += a * a;
         syy += b * b;
      }
      f[37] = SafeDiv(sxy, MathSqrt(sxx * syy));
      double sd = MathSqrt(m2);
      f[38] = (sd > 0.0) ? SafeDiv(m3, sd * sd * sd) : 0.0;
      f[39] = (sd > 0.0) ? (SafeDiv(m4, sd * sd * sd * sd) - 3.0) : 0.0;

      //--- FG_PATTERN: patrones discretos, ya acotados por construccion.
      double po = OAt(r, i, 1), pc = CAt(r, i, 1);
      double ph = HAt(r, i, 1), pl = LAt(r, i, 1);
      f[40] = 0.0;
      if(c > o && pc < po && c >= po && o <= pc) f[40] =  1.0;
      if(c < o && pc > po && c <= po && o >= pc) f[40] = -1.0;
      f[41] = (rng > 0.0 && MathAbs(c - o) <= 0.10 * rng) ? 1.0 : 0.0;
      f[42] = (h < ph && l > pl) ? 1.0 : 0.0;
      f[43] = 0.0;
      double d0 = c - CAt(r, i, 1), d1 = CAt(r, i, 1) - CAt(r, i, 2), d2 = CAt(r, i, 2) - CAt(r, i, 3);
      if(d0 > 0.0 && d1 > 0.0 && d2 > 0.0) f[43] =  1.0;
      if(d0 < 0.0 && d1 < 0.0 && d2 < 0.0) f[43] = -1.0;
      f[44] = (h > ph && l < pl) ? 1.0 : 0.0;

      //--- FG_REGIME: cuanto del movimiento es tendencia y no ruido.
      double net = MathAbs(c - CAt(r, i, 20));
      double path = 0.0;
      for(int k = 0; k < 20; k++)
         path += MathAbs(CAt(r, i, k) - CAt(r, i, k + 1));
      f[45] = SafeDiv(net, path);
      f[46] = SafeDiv(sumAbs, sumTr);
      f[47] = SafeDiv(atr, atrPast) - 1.0;
      double e20 = EmaAt(r, i, 20), e50 = EmaAt(r, i, 50);
      f[48] = (e20 > e50) ? 1.0 : ((e20 < e50) ? -1.0 : 0.0);

      //--- Acotado final: ninguna feature puede dominar por escala.
      for(int k = 0; k < FEATF_TOTAL; k++)
         f[k] = SafeClamp(f[k], -6.0, 6.0);
   }

public:
                     CFeatureFactory() { m_point = 0.0; Reset(); Configure(FEATF_PRESET_FULL); }
                    ~CFeatureFactory() {}

   //--- Punto del simbolo para la feature de spread. 0 = autodetectar.
   void              SetPointSize(const double point) { m_point = (point > 0.0) ? point : 0.0; }

   bool              Configure(const ENUM_FEATF_PRESET preset)
   {
      Reset();
      switch(preset)
      {
         case FEATF_PRESET_MINIMAL:
            EnableGroup(FG_RET, true); EnableGroup(FG_VOL, true);
            m_recipe = "ret,vol";
            break;
         case FEATF_PRESET_TREND:
            EnableGroup(FG_RET, true); EnableGroup(FG_MOM, true);
            EnableGroup(FG_POS, true); EnableGroup(FG_REGIME, true);
            m_recipe = "ret,mom,pos,regime";
            break;
         case FEATF_PRESET_MEANREV:
            EnableGroup(FG_STATS, true); EnableGroup(FG_CANDLE, true);
            EnableGroup(FG_POS, true);
            m_recipe = "stats,candle,pos";
            break;
         case FEATF_PRESET_VOLAT:
            EnableGroup(FG_VOL, true); EnableGroup(FG_VOLUME, true);
            m_recipe = "vol,volume";
            break;
         case FEATF_PRESET_MICRO:
            EnableGroup(FG_CANDLE, true); EnableGroup(FG_PATTERN, true);
            EnableGroup(FG_VOLUME, true);
            m_recipe = "candle,pattern,volume";
            break;
         default:
            for(int i = 0; i < FEATF_TOTAL; i++) m_enabled[i] = true;
            m_recipe = "all";
            break;
      }
      Rebuild();
      return (m_count > 0);
   }

   //--- Receta de texto. Tokens separados por coma:
   //    "all" / "none" / grupo ("ret","mom",...) / feature ("rsi14",...)
   //    Prefijo '-' desactiva. Ej: "all,-time,-pattern" o "ret1,rsi14,atrPct".
   bool              Configure(const string recipe)
   {
      Reset();

      string work = recipe;
      // Acepta coma, punto y coma, barra vertical o espacios como separador:
      // las recetas se copian a mano y de ficheros .set, donde la coma tiene
      // otro significado. Todo se normaliza a coma antes de trocear.
      StringReplace(work, ";", ",");
      StringReplace(work, "|", ",");
      StringReplace(work, " ", ",");
      StringToLower(work);
      // Un '-' inicial implica "todo menos ...": se antepone la base 'all'
      // para que "-time" sea equivalente a "all,-time".
      StringTrimLeft(work);
      if(StringLen(work) > 0 && StringGetCharacter(work, 0) == '-') work = "all," + work;
      string parts[];
      int np = StringSplit(work, ',', parts);
      if(np <= 0) return false;

      int applied = 0;
      for(int p = 0; p < np; p++)
      {
         string tok = parts[p];
         StringTrimLeft(tok);
         StringTrimRight(tok);
         if(StringLen(tok) == 0) continue;

         bool on = true;
         if(StringGetCharacter(tok, 0) == '-') { on = false; tok = StringSubstr(tok, 1); }
         else if(StringGetCharacter(tok, 0) == '+') { tok = StringSubstr(tok, 1); }
         StringTrimLeft(tok);
         StringTrimRight(tok);
         if(StringLen(tok) == 0) continue;

         if(tok == "all")
         {
            for(int i = 0; i < FEATF_TOTAL; i++) m_enabled[i] = on;
            applied++;
            continue;
         }
         if(tok == "none")
         {
            for(int i = 0; i < FEATF_TOTAL; i++) m_enabled[i] = false;
            applied++;
            continue;
         }

         int g = FindGroup(tok);
         if(g >= 0) { EnableGroup(g, on); applied++; continue; }

         int f = FindFeature(tok);
         if(f >= 0) { m_enabled[f] = on; applied++; continue; }

         // Token desconocido: se informa y se sigue, para que un typo en una
         // receta larga no invalide el experimento entero.
         PrintFormat("[ForgeAI FeatureFactory] Token desconocido en la receta: '%s' (ignorado)", tok);
      }

      Rebuild();
      m_recipe = recipe;
      return (applied > 0 && m_count > 0);
   }

   int               Count()      const { return m_count; }
   int               Warmup()     const { return m_warmup; }
   string            Recipe()     const { return m_recipe; }
   static int        TotalAvailable() { return FEATF_TOTAL; }

   string            Name(const int i) const
   {
      if(i < 0 || i >= m_count) return "";
      return g_ffFeatureNames[m_index[i]];
   }

   string            GroupOf(const int i) const
   {
      if(i < 0 || i >= m_count) return "";
      return g_ffGroupNames[g_ffFeatureGroup[m_index[i]]];
   }

   string            NamesJoined(const string sep = ",") const
   {
      string out = "";
      for(int i = 0; i < m_count; i++)
      {
         if(i > 0) out += sep;
         out += g_ffFeatureNames[m_index[i]];
      }
      return out;
   }

   //--- Huella del esquema de features (FNV-1a). Debe entrar en la version
   //--- del artefacto: cambiar la receta invalida los pesos persistidos.
   string            SchemaHash() const
   {
      uint h = 2166136261;
      for(int i = 0; i < m_count; i++)
      {
         string s = g_ffFeatureNames[m_index[i]];
         int len = StringLen(s);
         for(int k = 0; k < len; k++)
         {
            h ^= (uint)StringGetCharacter(s, k);
            h *= 16777619;
         }
         h ^= (uint)',';
         h *= 16777619;
      }
      return StringFormat("%08X", h);
   }

   //--- Fila de features para una vela. 'bar' es indice cronologico.
   bool              BuildRow(const MqlRates &rates[], const int total, const int bar, vector &out) const
   {
      out.Init((ulong)MathMax(1, m_count));
      out.Fill(0.0);
      if(m_count <= 0) return false;
      if(bar < m_warmup || bar >= total) return false;

      double full[];
      ArrayResize(full, FEATF_TOTAL);
      ComputeFull(rates, bar, full);
      for(int k = 0; k < m_count; k++) out[k] = full[m_index[k]];
      return true;
   }

   //--- Matriz completa. 'rates' debe venir en orden cronologico
   //--- (ArraySetAsSeries(rates,false)); se descartan las 'Warmup()'
   //--- primeras velas, que es lo minimo para que las features sean validas.
   bool              BuildMatrix(const MqlRates &rates[], matrix &X, int &firstBar) const
   {
      firstBar = 0;
      int total = ArraySize(rates);
      if(m_count <= 0 || total <= m_warmup + 1) return false;

      int rows = total - m_warmup;
      X.Init((ulong)rows, (ulong)m_count);

      double full[];
      ArrayResize(full, FEATF_TOTAL);
      for(int i = m_warmup; i < total; i++)
      {
         ComputeFull(rates, i, full);
         ulong row = (ulong)(i - m_warmup);
         for(int k = 0; k < m_count; k++) X[row][k] = full[m_index[k]];
      }
      firstBar = m_warmup;
      return true;
   }

   //--- Catalogo legible: para HUD, ayuda en el journal o documentacion.
   static string     Catalog()
   {
      string out = "";
      for(int g = 0; g < FG_COUNT; g++)
      {
         out += "[" + g_ffGroupNames[g] + "] ";
         bool first = true;
         for(int i = 0; i < FEATF_TOTAL; i++)
         {
            if(g_ffFeatureGroup[i] != g) continue;
            if(!first) out += ", ";
            out += g_ffFeatureNames[i];
            first = false;
         }
         out += "\n";
      }
      return out;
   }
};

#endif // FORGEAI_FEATUREFACTORY_MQH
