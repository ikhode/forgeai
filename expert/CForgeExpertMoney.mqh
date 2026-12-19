//+------------------------------------------------------------------+
//|                                          CForgeExpertMoney.mqh  |
//|                     ForgeAI Framework - Native MT5 ExpertMoney  |
//+------------------------------------------------------------------+
#property copyright "ForgeAI Framework"
#property link      "https://github.com/forgeai"
#property version   "1.01"

#ifndef FORGEAI_EXPERT_MONEY_MQH
#define FORGEAI_EXPERT_MONEY_MQH

#include <Expert/ExpertMoney.mqh>
//  ForgeAIVolumeDigits(): precision de volumen derivada del step real.
#include <ForgeAI/expert/CForgeMoneyManager.mqh>

class CForgeExpertMoney : public CExpertMoney
  {
protected:
   double m_minMarginLevel;

public:
   CForgeExpertMoney(void) : m_minMarginLevel(350.0)
     {
     }

   ~CForgeExpertMoney(void)
     {
     }

   void InitMoneyManager(const double marginLvl = 350.0)
     {
      m_minMarginLevel = marginLvl;
     }

   void MinMarginLevel(const double marginLvl) { m_minMarginLevel = marginLvl; }

   bool MarginLevelOk(void)
     {
      if(m_minMarginLevel <= 0.0) return(true);
      const double ml = AccountInfoDouble(ACCOUNT_MARGIN_LEVEL);
      if(ml <= 0.0) return(true); // No hay posiciones abiertas o el nivel de margen no esta definido
      return(ml >= m_minMarginLevel);
     }

   double NormalizeLots(const double lots)
     {
      double minL = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
      double maxL = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
      double step = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);
      if(minL <= 0.0) minL = 0.01;
      if(maxL <= 0.0) maxL = 100.0;
      if(step <= 0.0) step = 0.01;

      // Redondear al paso de volumen exacto del broker
      const int vd = ForgeAIVolumeDigits(step);
      double l = NormalizeDouble(MathFloor(lots / step + 1e-8) * step, vd);

      // Ajustar a limites minimo y maximo del broker
      if(l < minL) l = minL;
      if(l > maxL) l = maxL;

      return(NormalizeDouble(l, vd));
     }

   double MinLots(void) { return(NormalizeLots(0.0)); }

   double FitLotsToMargin(const ENUM_ORDER_TYPE otype, const double price, const double lots)
     {
      double normL = NormalizeLots(lots);
      double margin = 0.0;
      if(!OrderCalcMargin(otype, _Symbol, normL, price, margin) || margin <= 0.0) return(normL);

      const double freeM = AccountInfoDouble(ACCOUNT_MARGIN_FREE) * 0.90;
      if(margin <= freeM) return(normL);
      return(NormalizeLots(normL * freeM / margin));
     }

   virtual double CheckOpenLong(double price, double sl)
     {
      if(!MarginLevelOk()) return(0.0);
      return(MinLots());
     }

   virtual double CheckOpenShort(double price, double sl)
     {
      if(!MarginLevelOk()) return(0.0);
      return(MinLots());
     }
  };

#endif // FORGEAI_EXPERT_MONEY_MQH
