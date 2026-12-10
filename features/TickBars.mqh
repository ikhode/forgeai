//+------------------------------------------------------------------+
//|                                                     TickBars.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5  |
//+------------------------------------------------------------------+
//  Velas por TICKS: barras de N ticks (100, 300, 1000 ...) en lugar de
//  barras por tiempo. La idea viene de la literatura de "bars": las barras
//  por tiempo son heterocedasticas (una vela de 5 min en Asia y en NFP no
//  son comparables); las barras por actividad (tick, volumen, dolares) se
//  acercan mas a un muestreo regular del PROCESO, y suelen dar features mas
//  estables. A cambio, el eje temporal deja de ser uniforme.
//
//  Este modulo SOLO construye las barras y mide su calidad:
//    - duracion mediana y media en segundos (escala real de la barra)
//    - spread medio en puntos y True Range medio en puntos
//      -> ratio spread/TR es el test de viabilidad: si el coste se come una
//         parte grande del rango de la barra, ninguna feature sobrevive.
//
//  No opera, no decide, no toca el EA. Es materia prima para el laboratorio.
//+------------------------------------------------------------------+
#ifndef FORGEAI_TICKBARS_MQH
#define FORGEAI_TICKBARS_MQH

//+------------------------------------------------------------------+
//| Constructor de velas de N ticks.                                  |
//+------------------------------------------------------------------+
class CTickBarsBuilder
{
private:
   MqlRates          m_bars[];        // 0 = barra mas antigua
   double            m_secs[];        // duracion de cada barra (s)
   double            m_spreadPts[];   // spread de cada barra (puntos)
   int               m_count;
   int               m_ticks;
   int               m_ticksPerBar;
   double            m_point;
   double            m_meanSec;
   double            m_medSec;
   double            m_meanSpreadPts;
   double            m_meanTrPts;
   string            m_sym;

   //+---------------------------------------------------------------+
   //| Descarga los ultimos wantTicks ticks del simbolo.             |
   //| Estima la ventana con la densidad de los ultimos 10 minutos   |
   //| para no pedir rangos absurdos ni quedarse corto.              |
   //+---------------------------------------------------------------+
   bool FetchTicks(const int wantTicks, MqlTick &ticks[])
   {
      if(StringLen(m_sym) == 0) return false;
      long nowMs = (long)TimeCurrent() * 1000;
      if(nowMs <= 0) return false;

      MqlTick probe[];
      int probeN = CopyTicksRange(m_sym, probe, COPY_TICKS_ALL, nowMs - 600000, nowMs);
      double rate = (probeN > 0) ? ((double)probeN / 600.0) : 0.0;
      if(rate < 0.02) rate = 0.02;              // simbolo iliquido: ventana amplia

      long windowSec = (long)MathCeil(((double)wantTicks / rate) * 1.4) + 600;
      long capSec    = 90 * 86400;

      for(int attempt = 0; attempt < 3; attempt++)
      {
         if(windowSec > capSec) windowSec = capSec;
         ArrayFree(ticks);
         int n = CopyTicksRange(m_sym, ticks, COPY_TICKS_ALL, nowMs - windowSec * 1000, nowMs);
         if(n <= 0) break;
         if(n >= wantTicks) return true;
         windowSec = (long)((double)windowSec * 2.5);
      }
      return (ArraySize(ticks) > 0);
   }

   //+---------------------------------------------------------------+
   //| Precio de un tick: bid es el mas estable para construir OHLC. |
   //| Si el broker no da bid se cae a last y luego a ask.           |
   //+---------------------------------------------------------------+
   double TickPrice(const MqlTick &tk) const
   {
      if(tk.bid > 0.0)  return tk.bid;
      if(tk.last > 0.0) return tk.last;
      return tk.ask;
   }

public:
   CTickBarsBuilder()
   {
      m_count = 0; m_ticks = 0; m_ticksPerBar = 0;
      m_point = 0.0; m_meanSec = 0.0; m_medSec = 0.0;
      m_meanSpreadPts = 0.0; m_meanTrPts = 0.0; m_sym = "";
   }

   //+---------------------------------------------------------------+
   //| Construye velas de ticksPerBar ticks.                          |
   //| maxTicks acota la memoria: ticks viejos se descartan por el    |
   //| principio, asi que siempre se conservan las barras recientes.  |
   //| Devuelve false si no hay datos suficientes.                    |
   //+---------------------------------------------------------------+
   bool Build(const string sym, const int ticksPerBar,
              const int maxBars, const int maxTicks)
   {
      m_sym         = sym;
      m_count       = 0;
      m_ticks       = 0;
      m_ticksPerBar = ticksPerBar;
      m_meanSec     = 0.0;
      m_medSec      = 0.0;
      m_meanSpreadPts = 0.0;
      m_meanTrPts     = 0.0;

      if(ticksPerBar < 10)
      {
         PrintFormat("[TickBars] ticksPerBar=%d demasiado pequeno (minimo 10).", ticksPerBar);
         return false;
      }
      if(maxBars < 100) return false;
      if(!SymbolSelect(sym, true))
      {
         PrintFormat("[TickBars] No se pudo seleccionar '%s'.", sym);
         return false;
      }
      m_point = SymbolInfoDouble(sym, SYMBOL_POINT);
      if(m_point <= 0.0)
      {
         PrintFormat("[TickBars] SYMBOL_POINT invalido para '%s'.", sym);
         return false;
      }

      long want = (long)ticksPerBar * (long)maxBars;
      if(want > (long)maxTicks) want = (long)maxTicks;
      if(want < 1000) return false;

      MqlTick ticks[];
      if(!FetchTicks((int)want, ticks))
      {
         PrintFormat("[TickBars] Sin historico de ticks para '%s' (CopyTicksRange vacio).", sym);
         return false;
      }

      int n      = ArraySize(ticks);
      int blocks = n / ticksPerBar;
      int keep   = MathMin(blocks, maxBars);
      if(keep < 10)
      {
         PrintFormat("[TickBars] Solo %d bloques completos de %d ticks (ticks=%d).", blocks, ticksPerBar, n);
         return false;
      }

      ArrayResize(m_bars, keep);
      ArrayResize(m_secs, keep);
      ArrayResize(m_spreadPts, keep);

      int    first     = n - keep * ticksPerBar;
      double lastPrice = 0.0;
      int    out       = 0;
      int    i         = first;

      while(i + ticksPerBar <= n && out < keep)
      {
         double   o = 0.0, h = -DBL_MAX, l = DBL_MAX, c = 0.0;
         long     tv = 0;
         double   rv = 0.0;
         int      sp = 0;
         datetime tOpen = 0, tClose = 0;
         int      got = 0;

         for(int k = 0; k < ticksPerBar; k++, i++)
         {
            MqlTick tk = ticks[i];
            double px = TickPrice(tk);
            if(px <= 0.0) px = lastPrice;      // tick sin precio util: se ignora el valor
            if(px <= 0.0) continue;

            if(got == 0) { o = px; h = px; l = px; tOpen = tk.time; }
            if(px > h) h = px;
            if(px < l) l = px;
            c = px;
            lastPrice = px;
            if(tk.volume > 0) tv += (long)tk.volume;
            if(tk.volume_real > 0.0) rv += tk.volume_real;
            if(tk.ask > 0.0 && tk.bid > 0.0)
               sp = (int)MathRound((tk.ask - tk.bid) / m_point);
            tClose = tk.time;
            got++;
         }

         if(got < ticksPerBar / 2) continue;    // bloque casi vacio: no representa una barra

         m_bars[out].time        = tOpen;
         m_bars[out].open        = o;
         m_bars[out].high        = h;
         m_bars[out].low         = l;
         m_bars[out].close       = c;
         m_bars[out].tick_volume = (long)got;
         m_bars[out].real_volume = (long)MathRound(rv);
         m_bars[out].spread      = sp;
         m_secs[out]             = (double)(tClose - tOpen);
         m_spreadPts[out]        = (double)sp;
         m_ticks                += got;
         out++;
      }

      m_count = out;
      if(m_count <= 1) return false;

      //--- Metricas de viabilidad
      double sumSec = 0.0, sumSp = 0.0, sumTr = 0.0;
      for(int b = 0; b < m_count; b++)
      {
         sumSec += m_secs[b];
         sumSp  += m_spreadPts[b];

         double tr = m_bars[b].high - m_bars[b].low;
         if(b > 0)
         {
            double hc = MathAbs(m_bars[b].high - m_bars[b - 1].close);
            double lc = MathAbs(m_bars[b].low  - m_bars[b - 1].close);
            tr = MathMax(tr, MathMax(hc, lc));
         }
         sumTr += tr / m_point;               // True Range en puntos
      }
      m_meanSec       = sumSec / (double)m_count;
      m_meanSpreadPts = sumSp  / (double)m_count;
      m_meanTrPts     = sumTr  / (double)m_count;

      double tmp[];
      ArrayResize(tmp, m_count);
      for(int b = 0; b < m_count; b++) tmp[b] = m_secs[b];
      ArraySort(tmp);
      m_medSec = tmp[m_count / 2];
      return true;
   }

   //--- Acceso
   int      Count()            const { return m_count; }
   int      TicksUsed()        const { return m_ticks; }
   int      TicksPerBar()      const { return m_ticksPerBar; }
   double   MeanSeconds()      const { return m_meanSec; }
   double   MedianSeconds()    const { return m_medSec; }
   double   MeanSpreadPoints() const { return m_meanSpreadPts; }
   double   MeanTrPoints()     const { return m_meanTrPts; }
   double   CostRatio()        const { return (m_meanTrPts > 0.0) ? m_meanSpreadPts / m_meanTrPts : 0.0; }
   datetime FirstTime()        const { return (m_count > 0) ? m_bars[0].time : 0; }
   datetime LastTime()         const { return (m_count > 0) ? m_bars[m_count - 1].time : 0; }

   //--- Copia de las barras para el motor (0 = mas antigua).
   bool Rates(MqlRates &out[]) const
   {
      if(m_count <= 0) return false;
      if(ArrayResize(out, m_count) != m_count) return false;
      for(int i = 0; i < m_count; i++) out[i] = m_bars[i];
      return true;
   }
};

#endif // FORGEAI_TICKBARS_MQH
//+------------------------------------------------------------------+
