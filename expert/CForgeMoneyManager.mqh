//+------------------------------------------------------------------+
//|                                         CForgeMoneyManager.mqh  |
//|                     ForgeAI Framework - Money Manager Module    |
//+------------------------------------------------------------------+
#property copyright "ForgeAI Framework"
#property link      "https://github.com/forgeai"
#property version   "1.01"

#ifndef FORGEAI_MONEY_MANAGER_MQH
#define FORGEAI_MONEY_MANAGER_MQH

//+------------------------------------------------------------------+
//| Decimales necesarios para representar el paso de volumen del     |
//| broker. SYMBOL_VOLUME_STEP no siempre es una potencia de 10      |
//| (p. ej. 0.25 o 0.5); derivar los decimales por umbrales o por    |
//| -log10(step) produce volumenes fuera de paso (0.25 -> 0.3) y el  |
//| servidor rechaza la orden. Este helper es el unico lugar donde   |
//| se calcula esa precision.                                        |
//+------------------------------------------------------------------+
inline int ForgeAIVolumeDigits(const double step)
  {
   if(step <= 0.0) return(2);
   int    d = 0;
   double s = step;
   while(d < 8 && MathAbs(s - MathRound(s)) > 1e-9) { s *= 10.0; d++; }
   return(d);
  }

class CForgeMoneyManager
  {
private:
   string m_symbol;
   double m_minMarginLevel;
   bool   m_verbose;

public:
   CForgeMoneyManager()
     {
      m_symbol         = _Symbol;
      m_minMarginLevel = 350.0;
      m_verbose        = true;
     }

   void Init(const string symbol, const double minMarginLvl = 350.0, const bool verbose = true)
     {
      m_symbol         = symbol;
      m_minMarginLevel = minMarginLvl;
      m_verbose        = verbose;
     }

   bool MarginLevelOk()
     {
      if(m_minMarginLevel <= 0.0) return(true);
      const double ml = AccountInfoDouble(ACCOUNT_MARGIN_LEVEL);
      if(ml <= 0.0) return(true); // No hay posiciones abiertas o el nivel de margen no esta definido
      if(ml >= m_minMarginLevel) return(true);

      if(m_verbose)
         PrintFormat("ForgeAI (CForgeMoneyManager): Entrada bloqueada por Nivel de Margen bajo (%.1f%% < %.1f%%)", ml, m_minMarginLevel);
      return(false);
     }

   double NormalizeLots(const double lots)
     {
      double minL = SymbolInfoDouble(m_symbol, SYMBOL_VOLUME_MIN);
      double maxL = SymbolInfoDouble(m_symbol, SYMBOL_VOLUME_MAX);
      double step = SymbolInfoDouble(m_symbol, SYMBOL_VOLUME_STEP);
      if(minL <= 0.0) minL = 0.01;
      if(maxL <= 0.0) maxL = 100.0;
      if(step <= 0.0) step = 0.01;

      const int vd = ForgeAIVolumeDigits(step);
      double l = NormalizeDouble(MathFloor(lots / step + 1e-9) * step, vd);
      return(MathMin(maxL, MathMax(minL, l)));
     }

   double MinLots() { return(NormalizeLots(0.0)); }

   double FitLotsToMargin(const ENUM_ORDER_TYPE otype, const double price, const double lots)
     {
      double margin = 0.0;
      if(!OrderCalcMargin(otype, m_symbol, lots, price, margin) || margin <= 0.0) return(lots);

      const double freeM = AccountInfoDouble(ACCOUNT_MARGIN_FREE) * 0.90;
      if(margin <= freeM) return(lots);
      return(NormalizeLots(lots * freeM / margin));
     }
  };

#endif // FORGEAI_MONEY_MANAGER_MQH
