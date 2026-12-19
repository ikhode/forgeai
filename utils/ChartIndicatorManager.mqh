//+------------------------------------------------------------------+
//|  ChartIndicatorManager.mqh — gestion idempotente de indicadores  |
//|  ForgeAI Framework                                               |
//+------------------------------------------------------------------+
//  Objetivo: que varios EAs (o el mismo EA tras recargarse) no
//  dupliquen indicadores en el grafico.
//
//  Claves:
//   * El terminal identifica/borra un indicador de grafico por su
//     SHORT NAME (IndicatorSetString(INDICATOR_SHORTNAME,...)), no por
//     la ruta del programa.
//   * ChartIndicatorDelete(chart, window, short_name) elimina UNA
//     instancia por llamada; repetirlo deja una sola.
//   * ChartIndicatorAdd(chart, window, handle) SIEMPRE crea una nueva
//     instancia, por eso hay que comprobar presencia antes de llamarlo.
//
//  Uso tipico en OnInit():
//     CChartIndicatorManager::DedupeAll(ChartID());          // limpia repetidos
//     if(!CChartIndicatorManager::Present(ChartID(), 0, sn))
//        CChartIndicatorManager::Attach(ChartID(), 0, handle, sn);
//+------------------------------------------------------------------+
#ifndef FORGEAI_CHARTINDICATORMANAGER_MQH
#define FORGEAI_CHARTINDICATORMANAGER_MQH

class CChartIndicatorManager
{
public:
   //--- Nombre corto real (el que muestra el terminal) de un indicador ForgeAI.
   static string ShortNameOf(const string program)
   {
      if(StringFind(program, "HeadShoulders_Clean") >= 0)            return "HCH Limpio";
      if(StringFind(program, "Cypher_Harmonic_Indicator") >= 0)      return "Cypher Armonico";
      if(StringFind(program, "SupplyDemand_Retest_Indicator") >= 0)  return "Oferta/Demanda Retest";
      if(StringFind(program, "BreakerBlocks_Indicator") >= 0)        return "Breaker Blocks";
      if(StringFind(program, "TrendlineBreakout_R2_LSQ") >= 0)       return "Tendencia R2 + LSQ";
      if(StringFind(program, "Harmonic_ABCD") >= 0)                  return "Armonico ABCD";
      if(StringFind(program, "Harmonic_Bat") >= 0)                   return "Armonico Bat";
      if(StringFind(program, "Harmonic_5Drives") >= 0)               return "Armonico 5 Drives";
      if(StringFind(program, "Harmonic_Shark") >= 0)                 return "Armonico Shark";
      // Si no se conoce, se asume que el short name coincide con el programa
      return program;
   }

   //--- Instancias de un nombre corto en una subventana
   static int Count(const long chart_id, const int window, const string short_name)
   {
      int total = (int)ChartIndicatorsTotal(chart_id, window);
      int count = 0;
      for(int i = 0; i < total; i++)
      {
         if(ChartIndicatorName(chart_id, window, i) == short_name) count++;
      }
      return count;
   }

   static bool Present(const long chart_id, const int window, const string short_name)
   {
      return (Count(chart_id, window, short_name) > 0);
   }

   //--- Adjunta el handle solo si no existe ya ese indicador
   //    Devuelve: 1 = adjuntado, 0 = ya existia (reutilizado), -1 = error
   static int Attach(const long chart_id, const int window, const int handle,
                     const string short_name, const bool verbose = true)
   {
      if(handle == INVALID_HANDLE) return -1;
      if(Present(chart_id, window, short_name))
      {
         if(verbose) PrintFormat("[ChartIndicators] '%s' ya esta en el grafico: se reutiliza.", short_name);
         return 0;
      }
      if(!ChartIndicatorAdd(chart_id, window, handle))
      {
         PrintFormat("[ChartIndicators] no se pudo adjuntar '%s' err=%d", short_name, GetLastError());
         return -1;
      }
      if(verbose) PrintFormat("[ChartIndicators] '%s' adjuntado.", short_name);
      return 1;
   }

   //--- Deja una sola instancia del nombre indicado; devuelve cuantas borro
   static int DedupeName(const long chart_id, const int window, const string short_name)
   {
      int removed = 0;
      for(int guard = 0; guard < 100; guard++)
      {
         if(Count(chart_id, window, short_name) <= 1) break;
         if(!ChartIndicatorDelete(chart_id, window, short_name)) break;
         removed++;
      }
      return removed;
   }

   //--- Dedupe para un conjunto de nombres (no toca indicadores ajenos)
   static int DedupeNames(const long chart_id, const int window,
                          const string &names[], const bool verbose = true)
   {
      int removed = 0;
      for(int k = 0; k < ArraySize(names); k++)
      {
         int r = DedupeName(chart_id, window, names[k]);
         if(r > 0)
         {
            removed += r;
            if(verbose) PrintFormat("[ChartIndicators] '%s': %d duplicado(s) eliminado(s).", names[k], r);
         }
      }
      return removed;
   }

   //--- Dedupe en todas las subventanas y para todos los nombres presentes.
   //    Conserva la primera instancia de cada nombre. Util como script/limpieza.
   static int DedupeAll(const long chart_id, const bool verbose = true)
   {
      int removed = 0;
      int windows = (int)ChartGetInteger(chart_id, CHART_WINDOWS_TOTAL);
      for(int w = 0; w < windows; w++)
      {
         string seen[];
         int total = (int)ChartIndicatorsTotal(chart_id, w);
         for(int i = 0; i < total; i++)
         {
            string name = ChartIndicatorName(chart_id, w, i);
            bool already = false;
            for(int k = 0; k < ArraySize(seen); k++)
               if(seen[k] == name) { already = true; break; }
            if(already) continue;

            int n = ArraySize(seen);
            ArrayResize(seen, n + 1);
            seen[n] = name;

            int r = DedupeName(chart_id, w, name);
            if(r > 0)
            {
               removed += r;
               if(verbose) PrintFormat("[ChartIndicators] ventana %d, '%s': %d duplicado(s) eliminado(s).", w, name, r);
            }
         }
      }
      return removed;
   }

   //--- Informe rapido para logs/HUD
   static string Report(const long chart_id)
   {
      string out = "";
      int windows = (int)ChartGetInteger(chart_id, CHART_WINDOWS_TOTAL);
      for(int w = 0; w < windows; w++)
      {
         int total = (int)ChartIndicatorsTotal(chart_id, w);
         for(int i = 0; i < total; i++)
         {
            string name = ChartIndicatorName(chart_id, w, i);
            if(StringLen(out) > 0) out += ", ";
            out += name;
         }
      }
      return out;
   }
};

#endif // FORGEAI_CHARTINDICATORMANAGER_MQH
