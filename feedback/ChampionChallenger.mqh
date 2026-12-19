//+------------------------------------------------------------------+
//|                                         ChampionChallenger.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai       |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
//  CChampionChallenger v2 (ForgeAI 0.8.0)
//
//  Cambios de diseno respecto a v1:
//   * Init() ya NO destruye el Champion persistido: si el archivo
//     existe y es compatible se reanuda desde el (rollback real).
//     InitOverride() conserva el comportamiento antiguo.
//   * Toda operacion de disco se verifica; si falla la carga del
//     Champion no se deja el modelo en un estado intermedio.
//   * El criterio PROMOTE_BY_WINRATE mide exactitud de clasificacion
//     del MODELO sobre el holdout (antes comparaba la tasa de acierto
//     del historial de PnL, que es independiente del modelo: la
//     comparacion no tenia sentido).
//   * Estado de metricas explicito (m_hasChampion..., hasWinRate...)
//     en lugar de usar 0.0 como centinela.
//   * Todas las decisiones quedan en un log de diagnostico opcional.
//   * API compatible: mismas firmas publicas existentes + nuevas.
//+------------------------------------------------------------------+
#ifndef FORGEAI_CHAMPIONCHALLENGER_MQH
#define FORGEAI_CHAMPIONCHALLENGER_MQH

#include "../models/Sequential.mqh"
#include "../core/MathOps.mqh"
#include "../core/Kernel.mqh"
#include "../metrics/FinancialMetrics.mqh"
#include "AutoFeedback.mqh"

enum ENUM_PROMOTION_CRITERIA
{
   PROMOTE_BY_LOSS    = 0,   // Promocionar si la loss del Challenger es menor
   PROMOTE_BY_WINRATE = 1,   // Promocionar si la exactitud del Challenger es mayor
   PROMOTE_BY_SHARPE  = 2    // Promocionar si el Sharpe del historial de trades mejora
};

class CChampionChallenger
{
private:
   CSequential              *m_activeModel;
   string                    m_championPath;
   string                    m_challengerPath;
   ENUM_PROMOTION_CRITERIA   m_criteria;
   double                    m_minImprovementPct;

   // Metricas comparadas
   double                    m_championLoss;
   double                    m_challengerLoss;
   double                    m_championWinRate;
   double                    m_challengerWinRate;
   double                    m_championSharpe;
   double                    m_challengerSharpe;

   // Estado explicito (evita centinelas ambiguos con 0.0)
   bool                      m_hasChampion;
   bool                      m_hasChampionWinRate;
   bool                      m_hasChampionSharpe;

   int                       m_promotionsCount;
   int                       m_rejectionsCount;
   int                       m_evaluationsCount;
   int                       m_lastEvaluatedSize;
   bool                      m_lastPromoted;
   double                    m_lastImprovementPct;

   CForgeAIDiagnostics      *m_diag;      // prestado, puede ser NULL

   //--- Diagnostico interno tolerante a NULL
   void LogWarn(const int code, const string msg)
   { if(m_diag != NULL) m_diag.Warn(code, "ChampionChallenger", msg); }
   void LogInfo(const int code, const string msg)
   { if(m_diag != NULL) m_diag.Info(code, "ChampionChallenger", msg); }
   void LogError(const int code, const string msg)
   { if(m_diag != NULL) m_diag.Error(code, "ChampionChallenger", msg); }

   //--- Fraccion de aciertos del MODELO sobre el holdout (0..1).
   //    Se usa para PROMOTE_BY_WINRATE: mide el clasificador, no el PnL.
   double ModelAccuracy(const matrix &X, const matrix &y)
   {
      if(CheckPointer(m_activeModel) == POINTER_INVALID) return 0.0;
      ulong rows = X.Rows();
      if(rows == 0 || y.Rows() != rows) return 0.0;
      int cols = (int)X.Cols();
      int hits = 0;
      int valid = 0;
      vector x;
      x.Init((ulong)cols);
      for(ulong i = 0; i < rows; i++)
      {
         for(int j = 0; j < cols; j++) x[j] = X[i][j];
         double p = m_activeModel.Predict(x);
         if(!MathIsValidNumber(p)) continue;
         double t = (y[i][0] >= 0.5) ? 1.0 : 0.0;
         double q = (p >= 0.5) ? 1.0 : 0.0;
         if(q == t) hits++;
         valid++;
      }
      return (valid > 0) ? ((double)hits / (double)valid) : 0.0;
   }

   bool ModelReady() const
   {
      if(CheckPointer(m_activeModel) == POINTER_INVALID) return false;
      return m_activeModel.IsBuilt();
   }

   bool ValidateHoldout(const matrix &X, const matrix &y) const
   {
      if(!ModelReady()) return false;
      if(X.Rows() == 0 || y.Rows() != X.Rows()) return false;
      if((int)X.Cols() != m_activeModel.InputSize()) return false;
      if(y.Cols() != 1) return false;
      return true;
   }

   //--- Restaura el Champion desde disco. Devuelve false sin tocar
   //    contadores de rechazo si la carga no es valida.
   bool RestoreChampion()
   {
      if(!ModelReady() || m_championPath == "") return false;
      if(!m_activeModel.LoadWeights(m_championPath)) return false;
      return true;
   }

public:
   CChampionChallenger(string championPath = "ForgeAI_Champion.bin",
                       string challengerPath = "ForgeAI_Challenger.bin")
      : m_activeModel(NULL),
        m_championPath(championPath), m_challengerPath(challengerPath),
        m_criteria(PROMOTE_BY_LOSS), m_minImprovementPct(0.02),
        m_championLoss(DBL_MAX), m_challengerLoss(DBL_MAX),
        m_championWinRate(0.0), m_challengerWinRate(0.0),
        m_championSharpe(0.0), m_challengerSharpe(0.0),
        m_hasChampion(false), m_hasChampionWinRate(false), m_hasChampionSharpe(false),
        m_promotionsCount(0), m_rejectionsCount(0), m_evaluationsCount(0), m_lastEvaluatedSize(-1),
        m_lastPromoted(false), m_lastImprovementPct(0.0), m_diag(NULL) {}

   ~CChampionChallenger() {}

   //--- Diagnostico opcional (propiedad del llamador).
   void BindDiagnostics(CForgeAIDiagnostics *diag) { m_diag = diag; }

   //+---------------------------------------------------------------+
   //| Inicializacion                                                |
   //+---------------------------------------------------------------+
   //  Reanuda desde el Champion persistido cuando existe y es
   //  compatible; si no, guarda el estado actual como Champion.
   bool Init(CSequential *model,
             ENUM_PROMOTION_CRITERIA criteria = PROMOTE_BY_LOSS,
             double minImprovement = 0.02)
   {
      return InitInternal(model, criteria, minImprovement, true);
   }

   //--- Comportamiento v1: sobrescribe el Champion con los pesos vivos.
   bool InitOverride(CSequential *model,
                     ENUM_PROMOTION_CRITERIA criteria = PROMOTE_BY_LOSS,
                     double minImprovement = 0.02)
   {
      return InitInternal(model, criteria, minImprovement, false);
   }

   bool InitInternal(CSequential *model,
                     ENUM_PROMOTION_CRITERIA criteria,
                     double minImprovement,
                     bool resumeChampion)
   {
      if(CheckPointer(model) == POINTER_INVALID)
      {
         LogError(4101, "Init: modelo invalido");
         return false;
      }
      m_activeModel       = model;
      m_criteria          = criteria;
      m_minImprovementPct = MathMax(0.0, minImprovement);

      if(!ModelReady())
      {
         LogError(4102, "Init: el modelo debe estar Build() antes de ChampionChallenger");
         return false;
      }

      m_hasChampion        = false;
      m_hasChampionWinRate = false;
      m_hasChampionSharpe  = false;
      m_lastEvaluatedSize  = -1;
      m_championLoss       = DBL_MAX;
      m_challengerLoss     = DBL_MAX;
      m_championWinRate    = 0.0;
      m_challengerWinRate  = 0.0;
      m_championSharpe     = 0.0;
      m_challengerSharpe   = 0.0;

      if(resumeChampion && FileIsExist(m_championPath))
      {
         if(RestoreChampion())
         {
            m_hasChampion = true;
            LogInfo(4103, "Champion reanudado desde '" + m_championPath + "'");
            return true;
         }
         // Archivo presente pero incompatible: se regenera, no se aborta.
         LogWarn(4104, "Champion incompatible en '" + m_championPath + "'; se regenera");
      }

      if(!SaveChampion())
      {
         LogError(4105, "Init: no se pudo guardar el Champion inicial");
         return false;
      }
      m_hasChampion = true;
      return true;
   }

   //+---------------------------------------------------------------+
   //| Persistencia                                                  |
   //+---------------------------------------------------------------+
   bool SaveChampion() const
   {
      if(CheckPointer(m_activeModel) == POINTER_INVALID) return false;
      if(!m_activeModel.IsBuilt()) return false;
      return m_activeModel.SaveWeights(m_championPath, true);
   }

   bool SaveChallenger() const
   {
      if(CheckPointer(m_activeModel) == POINTER_INVALID) return false;
      if(!m_activeModel.IsBuilt()) return false;
      return m_activeModel.SaveWeights(m_challengerPath, true);
   }

   bool RollbackToChampion()
   {
      if(!RestoreChampion())
      {
         LogError(4106, "Rollback: no se pudo cargar el Champion");
         return false;
      }
      m_rejectionsCount++;
      LogWarn(4107, "Rollback ejecutado: restaurado '" + m_championPath + "'");
      return true;
   }

   //+---------------------------------------------------------------+
   //| Evaluacion                                                    |
   //+---------------------------------------------------------------+
   //+---------------------------------------------------------------+
   //| Evaluacion automatica desde CAutoFeedback utilizando holdout   |
   //| de las muestras mas recientes del Replay Buffer               |
   //+---------------------------------------------------------------+
   bool EvaluateFromAutoFeedback(CAutoFeedback &feedback,
                                 const double holdoutRatio = 0.20,
                                 const int minSamples = 40)
   {
      int currentSize = feedback.GetBufferSize();
      if(currentSize < minSamples) return false;
      if(currentSize == m_lastEvaluatedSize) return false;

      matrix X, y;
      if(!feedback.GetReplayMatrices(X, y)) return false;
      int totalRows = (int)X.Rows();
      if(totalRows < minSamples) return false;

      m_lastEvaluatedSize = currentSize;

      double ratio = MathMax(0.05, MathMin(0.50, holdoutRatio));
      int holdRows = MathMax(minSamples / 2, (int)(totalRows * ratio));
      if(holdRows > totalRows) holdRows = totalRows;
      int firstRow = totalRows - holdRows;

      matrix Xv, yv;
      Xv.Init((ulong)holdRows, X.Cols());
      yv.Init((ulong)holdRows, 1);
      for(int i = 0; i < holdRows; i++)
      {
         for(ulong j = 0; j < X.Cols(); j++) Xv[i][j] = X[firstRow + i][j];
         yv[i][0] = y[firstRow + i][0];
      }

      vector pnlHistory;
      feedback.GetPnLHistory(pnlHistory);

      return EvaluateAndPromote(Xv, yv, pnlHistory);
   }

   bool EvaluateAndPromote(const matrix &X_val, const matrix &y_val)
   {
      vector emptyPnL;
      emptyPnL.Init(0);
      return EvaluateAndPromote(X_val, y_val, emptyPnL);
   }

   bool EvaluateAndPromote(const matrix &X_val, const matrix &y_val, const vector &pnlHistory)
   {
      m_lastPromoted       = false;
      m_lastImprovementPct = 0.0;

      if(!ValidateHoldout(X_val, y_val))
      {
         LogError(4108, StringFormat("Holdout invalido: X[%d x %d], y[%d], input esperado %d",
                                     (int)X_val.Rows(), (int)X_val.Cols(),
                                     (int)y_val.Rows(),
                                     ModelReady() ? m_activeModel.InputSize() : -1));
         return false;
      }

      m_evaluationsCount++;

      // 1) Challenger = pesos vivos. Se respalda antes de medir.
      if(!SaveChallenger())
      {
         LogError(4109, "No se pudo respaldar el Challenger");
         return false;
      }
      m_challengerLoss = m_activeModel.EvaluateLoss(X_val, y_val);
      if(m_criteria == PROMOTE_BY_WINRATE)
         m_challengerWinRate = ModelAccuracy(X_val, y_val);
      if(pnlHistory.Size() > 0)
      {
         CSharpeRatio sharpeCalc;
         m_challengerSharpe = sharpeCalc.ComputeReturns(pnlHistory);
      }

      // 2) Champion: se carga para medirlo en la MISMA muestra.
      if(m_hasChampion)
      {
         if(!RestoreChampion())
         {
            // Sin Champion valido no hay comparacion honesta: se conserva
            // el Challenger y se rechaza la promocion.
            LogError(4110, "No se pudo cargar el Champion para evaluar; promocion cancelada");
            if(!RestoreChallenger()) LogError(4111, "Estado del modelo incierto tras fallo de carga");
            m_rejectionsCount++;
            return false;
         }
         m_championLoss = m_activeModel.EvaluateLoss(X_val, y_val);
         if(m_criteria == PROMOTE_BY_WINRATE)
         {
            m_championWinRate    = ModelAccuracy(X_val, y_val);
            m_hasChampionWinRate = true;
         }
         if(pnlHistory.Size() > 0)
         {
            CSharpeRatio sharpeCalc;
            m_championSharpe    = sharpeCalc.ComputeReturns(pnlHistory);
            m_hasChampionSharpe = true;
         }
      }

      // 3) Volver al Challenger para decidir sobre los pesos vivos.
      if(!RestoreChallenger())
      {
         LogError(4112, "No se pudo restaurar el Challenger; estado del modelo incierto");
         return false;
      }

      // 4) Decision
      bool   promote     = false;
      double improvement = 0.0;

      if(!m_hasChampion)
      {
         promote = true;
      }
      else if(m_criteria == PROMOTE_BY_LOSS)
      {
         if(!MathIsValidNumber(m_challengerLoss) || !MathIsValidNumber(m_championLoss))
            promote = false;
         else if(m_championLoss <= FORGEAI_EPSILON)
            promote = (m_challengerLoss <= FORGEAI_EPSILON);
         else
         {
            improvement = (m_championLoss - m_challengerLoss) / m_championLoss;
            promote = (m_challengerLoss <= m_championLoss * (1.0 - m_minImprovementPct));
         }
      }
      else if(m_criteria == PROMOTE_BY_WINRATE)
      {
         if(!m_hasChampionWinRate)
            promote = true;
         else
         {
            improvement = m_challengerWinRate - m_championWinRate;
            promote = (m_challengerWinRate >= m_championWinRate * (1.0 + m_minImprovementPct));
         }
      }
      else if(m_criteria == PROMOTE_BY_SHARPE)
      {
         if(!m_hasChampionSharpe)
            promote = true;
         else if(m_championSharpe <= 0.0)
            promote = (m_challengerSharpe > 0.0);
         else
         {
            improvement = (m_challengerSharpe - m_championSharpe) / m_championSharpe;
            promote = (m_challengerSharpe >= m_championSharpe * (1.0 + m_minImprovementPct));
         }
      }

      m_lastImprovementPct = improvement;

      // 5) Aplicar
      if(promote)
      {
         m_promotionsCount++;
         m_lastPromoted = true;
         if(!SaveChampion())
         {
            LogError(4113, "Promocion aprobada pero el Champion no pudo persistirse");
            return false;
         }
         m_hasChampion        = true;
         m_championLoss       = m_challengerLoss;
         m_championWinRate    = m_challengerWinRate;
         m_championSharpe     = m_challengerSharpe;
         m_hasChampionWinRate = (m_criteria == PROMOTE_BY_WINRATE);
         m_hasChampionSharpe  = (m_challengerSharpe != 0.0);
         LogInfo(4114, StringFormat("Promocion #%d (%s): chall=%.5f champ=%.5f mejora=%.2f%%",
                                    m_promotionsCount, CriteriaName(),
                                    m_challengerLoss, m_championLoss, improvement * 100.0));
         return true;
      }

      // 6) Rechazo: se descarta el Challenger y se vuelve al Champion.
      m_rejectionsCount++;
      if(!RestoreChampion())
      {
         LogError(4115, "Rechazo: rollback al Champion fallo; estado del modelo incierto");
         return false;
      }
      LogInfo(4116, StringFormat("Rechazo #%d (%s): chall=%.5f champ=%.5f requerido=%.2f%%",
                                 m_rejectionsCount, CriteriaName(),
                                 m_challengerLoss, m_championLoss, m_minImprovementPct * 100.0));
      return false;
   }

   //--- Restaura explicitamente el Challenger respaldado.
   bool RestoreChallenger()
   {
      if(!ModelReady()) return false;
      return m_activeModel.LoadWeights(m_challengerPath);
   }

   //+---------------------------------------------------------------+
   //| Configuracion y telemetria                                    |
   //+---------------------------------------------------------------+
   void   SetMinImprovement(const double pct) { m_minImprovementPct = MathMax(0.0, pct); }
   void   SetCriteria(const ENUM_PROMOTION_CRITERIA c) { m_criteria = c; }
   void   ResetCounters()
   {
      m_promotionsCount = 0;
      m_rejectionsCount = 0;
      m_evaluationsCount = 0;
      m_lastEvaluatedSize = -1;
      m_lastPromoted = false;
      m_lastImprovementPct = 0.0;
   }

   ENUM_PROMOTION_CRITERIA GetCriteria()      const { return m_criteria; }
   double GetMinImprovement()                 const { return m_minImprovementPct; }
   bool   HasChampion()                       const { return m_hasChampion; }
   bool   LastPromoted()                      const { return m_lastPromoted; }
   double LastImprovementPct()                const { return m_lastImprovementPct; }
   int    GetPromotionsCount()                const { return m_promotionsCount; }
   int    GetRejectionsCount()                const { return m_rejectionsCount; }
   int    GetEvaluationsCount()               const { return m_evaluationsCount; }
   double GetChampionLoss()                   const { return m_championLoss; }
   double GetChallengerLoss()                 const { return m_challengerLoss; }
   double GetChampionWinRate()                const { return m_championWinRate; }
   double GetChallengerWinRate()              const { return m_challengerWinRate; }
   double GetChampionSharpe()                 const { return m_championSharpe; }
   double GetChallengerSharpe()               const { return m_challengerSharpe; }
   string ChampionPath()                      const { return m_championPath; }
   string ChallengerPath()                    const { return m_challengerPath; }

   string CriteriaName() const
   {
      switch(m_criteria)
      {
         case PROMOTE_BY_LOSS:    return "loss";
         case PROMOTE_BY_WINRATE: return "accuracy";
         case PROMOTE_BY_SHARPE:  return "sharpe";
      }
      return "?";
   }

   string Summary() const
   {
      // Una metrica no medida no es "infinito": se publica como n/d para no
      // confundir DBL_MAX (championLoss sin evaluar) con una perdida real.
      string lossStr = (m_hasChampion && m_championLoss < 1e300) ? StringFormat("%.5f", m_championLoss) : "n/d";
      string accStr  = (m_hasChampionWinRate) ? StringFormat("%.3f", m_championWinRate) : "n/d";
      return StringFormat("CC[%s] evals=%d prom=%d rej=%d champion=%s loss=%s acc=%s",
                          CriteriaName(), m_evaluationsCount, m_promotionsCount,
                          m_rejectionsCount, (m_hasChampion ? "si" : "no"),
                          lossStr, accStr);
   }
};

#endif // FORGEAI_CHAMPIONCHALLENGER_MQH
