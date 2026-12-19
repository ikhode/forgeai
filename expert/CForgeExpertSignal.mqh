//+------------------------------------------------------------------+
//|                                         CForgeExpertSignal.mqh  |
//|                     ForgeAI Framework - Native MT5 ExpertSignal |
//+------------------------------------------------------------------+
#property copyright "ForgeAI Framework"
#property link      "https://github.com/forgeai"
#property version   "1.01"

#ifndef FORGEAI_EXPERT_SIGNAL_MQH
#define FORGEAI_EXPERT_SIGNAL_MQH

#include <Expert/ExpertSignal.mqh>
#include <ForgeAI/expert/CForgeVetoManager.mqh>

//  NOTE: this class is a base/stub. Direction() returns 0 (neutral) on
//  purpose, so a derived signal must override it. CheckOpenLong/Short
//  DO NOT open a position without a stop loss: the previous revision
//  returned true with sl=0 and tp=0, which produced unprotected trades.
class CForgeExpertSignal : public CExpertSignal
  {
protected:
   CForgeVetoManager *m_vetoManager;
   bool               m_useAIPrediction;
   double             m_stopPoints;      // distancia de SL en puntos (>0 obligatorio)
   double             m_takePoints;      // distancia de TP en puntos (0 = sin TP)
   bool               m_warnedNoStops;

   //  Rellena price/sl/tp/expiration respetando el stop level del broker.
   //  Devuelve false si no se puede construir un Stop Loss valido.
   bool  BuildStops(const bool isLong, double &price, double &sl, double &tp, datetime &expiration)
     {
      price      = isLong ? m_symbol.Ask() : m_symbol.Bid();
      expiration = 0;
      sl         = 0.0;
      tp         = 0.0;

      if(m_stopPoints <= 0.0 || price <= 0.0)
        {
         if(!m_warnedNoStops)
           {
            Print("ForgeAI (CForgeExpertSignal): Stop Loss deshabilitado o precio invalido; no se abre la operacion.");
            m_warnedNoStops = true;
           }
         return(false);
        }

      const double point = m_symbol.Point();
      const int    dg    = (int)m_symbol.Digits();
      double dist        = m_stopPoints * point;

      //  Nunca violar el nivel minimo de stops del simbolo.
      const double stopLevel = m_symbol.StopsLevel() * point;
      if(stopLevel > 0.0 && dist < stopLevel) dist = stopLevel;

      sl = NormalizeDouble(isLong ? price - dist : price + dist, dg);
      if(sl <= 0.0) return(false);

      if(m_takePoints > 0.0)
        {
         double tpDist = m_takePoints * point;
         if(stopLevel > 0.0 && tpDist < stopLevel) tpDist = stopLevel;
         tp = NormalizeDouble(isLong ? price + tpDist : price - tpDist, dg);
        }
      return(true);
     }

public:
   CForgeExpertSignal(void) : m_vetoManager(NULL),
                              m_useAIPrediction(false),
                              m_stopPoints(200.0),
                              m_takePoints(400.0),
                              m_warnedNoStops(false)
     {
     }

   ~CForgeExpertSignal(void)
     {
     }

   void SetVetoManager(CForgeVetoManager *veto)  { m_vetoManager = veto; }
   void SetAIPredictionFlag(const bool flag)     { m_useAIPrediction = flag; }

   //  slPoints debe ser > 0. Usar 0 desactiva la operativa en lugar de
   //  abrir sin proteccion (ver BuildStops).
   void SetStops(const double slPoints, const double tpPoints) 
     {
      m_stopPoints = slPoints;
      m_takePoints = tpPoints;
      m_warnedNoStops = false;
     }

   virtual double Direction(void)
     {
      return(0.0);
     }

   virtual bool CheckOpenLong(double &price, double &sl, double &tp, datetime &expiration)
     {
      if(!BuildStops(true, price, sl, tp, expiration)) return(false);

      if(m_vetoManager != NULL)
        {
         ulong matchedHash = 0;
         if(m_vetoManager.Matches300TickVeto(0, matchedHash)) return(false);
        }

      return(true);
     }

   virtual bool CheckOpenShort(double &price, double &sl, double &tp, datetime &expiration)
     {
      if(!BuildStops(false, price, sl, tp, expiration)) return(false);

      if(m_vetoManager != NULL)
        {
         ulong matchedHash = 0;
         if(m_vetoManager.Matches300TickVeto(1, matchedHash)) return(false);
        }

      return(true);
     }
  };

#endif // FORGEAI_EXPERT_SIGNAL_MQH
