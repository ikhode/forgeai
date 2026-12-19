//+------------------------------------------------------------------+
//|                                                 AutoFeedback.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_AUTOFEEDBACK_MQH
#define FORGEAI_AUTOFEEDBACK_MQH

#include "../models/Sequential.mqh"
#include "../utils/DatabaseManager.mqh"
#include "../utils/DataUtils.mqh"
#include "../core/MathOps.mqh"
#include "ReplayBuffer.mqh"

//+------------------------------------------------------------------+
//| Esquemas de etiquetado de retroalimentacion                      |
//+------------------------------------------------------------------+
enum ENUM_FEEDBACK_LABEL_SCHEME {
   FEEDBACK_LABEL_WINLOSS = 0,         // Binario Win/Loss (1.0 = Precio subio, 0.0 = Precio bajo)
   FEEDBACK_LABEL_SMOOTH  = 1,         // Etiquetas suaves graduadas por el PnL
   FEEDBACK_LABEL_RISK_REWARD_DPO = 2, // Alineacion DPO graduada por Ratio Riesgo/Beneficio y Drawdown
   FEEDBACK_LABEL_FAVOR_DPO = 3        // DPO en contexto de direccion (1.0 = a favor de la operacion)
};

//+------------------------------------------------------------------+
//| Registro interno de una operacion activa para seguimiento         |
//+------------------------------------------------------------------+
struct SRegisteredTrade {
   ulong    ticket;
   int      direction;         // +1 BUY, -1 SELL
   double   entryProb;
   double   entryPrice;
   datetime entryTime;
   vector   features;
   double   accumulatedPnL;
   double   maxDrawdown;
   bool     active;
};

//+------------------------------------------------------------------+
//| CAutoFeedback: Gestor de Alto Nivel para Aprendizaje Continuo    |
//+------------------------------------------------------------------+
class CAutoFeedback {
private:
   CSequential               *m_model;
   string                    m_symbol;
   ENUM_TIMEFRAMES           m_timeframe;
   ulong                     m_magic;
   string                    m_modelSavePath;

   // Configuracion
   bool                      m_enabled;
   double                    m_onlineLR;
   int                       m_onlineEpochs;
   int                       m_batchSize;
   int                       m_minBufferToTrain;
   double                    m_maxAllowedLossDeg;
   int                       m_saveInterval;
   ENUM_FEEDBACK_LABEL_SCHEME m_labelScheme;

   // Filtro de Confianza (FixMatch Style) & Anti-Collapse Anchoring
   double                    m_confThresholdLow;
   double                    m_confThresholdHigh;
   double                    m_anchorRatio;

   // Memoria de operaciones activas & Replay Buffer
   CReplayBuffer             m_replayBuffer;
   SRegisteredTrade          m_openTrades[];
   int                       m_numOpenTrades;

   // Estadisticas & Telemetria
   int                       m_totalProcessed;
   int                       m_totalWins;
   int                       m_rejectedAmbiguous;
   int                       m_acceptedUpdates;
   int                       m_rollbackCount;
   double                    m_totalPnL;
   double                    m_lastBaseLoss;
   double                    m_lastNewLoss;

   // SQLite DB Opcional
   CDatabaseManager          m_db;
   bool                      m_useDB;

   // Metodos auxiliares internos
   int FindTradeIndex(const ulong ticket) const {
      for(int i = 0; i < m_numOpenTrades; i++) {
         if(m_openTrades[i].ticket == ticket && m_openTrades[i].active) return i;
      }
      return -1;
   }

   void RemoveTradeIndex(const int idx) {
      if(idx < 0 || idx >= m_numOpenTrades) return;
      for(int i = idx; i < m_numOpenTrades - 1; i++) {
         m_openTrades[i] = m_openTrades[i + 1];
      }
      m_numOpenTrades--;
      ArrayResize(m_openTrades, m_numOpenTrades);
      SaveOpenTrades();
   }

   void RecalculateStatsFromBuffer() {
      m_totalProcessed = m_replayBuffer.Size();
      m_totalWins = 0;
      m_totalPnL = 0.0;
      for(int i = 0; i < m_totalProcessed; i++) {
         SFeedbackExperience exp;
         if(m_replayBuffer.GetExperience(i, exp)) {
            if(exp.pnl > 0.0) m_totalWins++;
            m_totalPnL += exp.pnl;
         }
      }
   }

   bool SaveOpenTrades() const {
      string filename = ForgeAI_GetBinaryFilename("ForgeAI_OpenTrades", m_symbol, m_timeframe, m_magic);
      int flags = (CheckPointer(m_model) == POINTER_DYNAMIC) ? m_model.Flags() : 0;
      int fh = FileOpen(filename, FILE_WRITE | FILE_BIN | flags);
      if(fh == INVALID_HANDLE) return false;
      bool ok = (FileWriteInteger(fh, 0x46414F54) > 0);
      ok = ok && (FileWriteInteger(fh, m_numOpenTrades) > 0);
      for(int i = 0; i < m_numOpenTrades && ok; i++) {
         ok = ok && (FileWriteLong(fh, (long)m_openTrades[i].ticket) > 0);
         ok = ok && (FileWriteInteger(fh, m_openTrades[i].direction) > 0);
         ok = ok && (FileWriteDouble(fh, m_openTrades[i].entryProb) > 0);
         ok = ok && (FileWriteDouble(fh, m_openTrades[i].entryPrice) > 0);
         ok = ok && (FileWriteLong(fh, (long)m_openTrades[i].entryTime) > 0);
         ok = ok && (FileWriteDouble(fh, m_openTrades[i].accumulatedPnL) > 0);
         ok = ok && (FileWriteDouble(fh, m_openTrades[i].maxDrawdown) > 0);
         ok = ok && (FileWriteInteger(fh, m_openTrades[i].active ? 1 : 0) > 0);
         ulong featSize = m_openTrades[i].features.Size();
         ok = ok && (FileWriteInteger(fh, (int)featSize) > 0);
         for(ulong j = 0; j < featSize && ok; j++) {
            ok = ok && (FileWriteDouble(fh, m_openTrades[i].features[j]) > 0);
         }
      }
      FileClose(fh);
      return ok;
   }

   bool LoadOpenTrades() {
      string filename = ForgeAI_GetBinaryFilename("ForgeAI_OpenTrades", m_symbol, m_timeframe, m_magic);
      int flags = (CheckPointer(m_model) == POINTER_DYNAMIC) ? m_model.Flags() : 0;
      int fh = FileOpen(filename, FILE_READ | FILE_BIN | flags);
      if(fh == INVALID_HANDLE) return false;
      if(FileReadInteger(fh) != 0x46414F54) { FileClose(fh); return false; }
      int count = FileReadInteger(fh);
      if(count < 0 || count > 10000) { FileClose(fh); return false; }
      m_numOpenTrades = count;
      ArrayResize(m_openTrades, m_numOpenTrades);
      for(int i = 0; i < count && !FileIsEnding(fh); i++) {
         m_openTrades[i].ticket = (ulong)FileReadLong(fh);
         m_openTrades[i].direction = FileReadInteger(fh);
         m_openTrades[i].entryProb = FileReadDouble(fh);
         m_openTrades[i].entryPrice = FileReadDouble(fh);
         m_openTrades[i].entryTime = (datetime)FileReadLong(fh);
         m_openTrades[i].accumulatedPnL = FileReadDouble(fh);
         m_openTrades[i].maxDrawdown = FileReadDouble(fh);
         m_openTrades[i].active = (FileReadInteger(fh) != 0);
         int featSize = FileReadInteger(fh);
         if(featSize < 0 || featSize > 65536) { FileClose(fh); return false; }
         m_openTrades[i].features.Init((ulong)featSize);
         for(int j = 0; j < featSize; j++) {
            m_openTrades[i].features[j] = FileReadDouble(fh);
         }
      }
      FileClose(fh);
      return true;
   }

   double CalculateLabel(const int direction, const double pnl, const double entryProb, const double maxDrawdown = 0.0) {
      if(m_labelScheme == FEEDBACK_LABEL_WINLOSS) {
         if(pnl > 0.0) return (direction > 0) ? 1.0 : 0.0;
         if(pnl < 0.0) return (direction > 0) ? 0.0 : 1.0;
         return entryProb; // Breakeven / PnL == 0 -> mantener prediccion
      }
      else if(m_labelScheme == FEEDBACK_LABEL_SMOOTH) {
         double k = 0.01; // Sensibilidad de escalado
         double s = 1.0 / (1.0 + MathExp(-k * pnl));
         return (direction > 0) ? s : (1.0 - s);
      }
      else if(m_labelScheme == FEEDBACK_LABEL_FAVOR_DPO) {
         // Etiqueta "a favor de la operacion": el signo del PnL ya incorpora la direccion,
         // por lo que no se invierte para las ventas (el modelo recibe dirCtx como feature).
         double riskAdjPnL = SafeDiv(pnl, MathMax(0.01, MathAbs(maxDrawdown)));
         double k = 0.5;
         return 1.0 / (1.0 + MathExp(-k * riskAdjPnL));
      }
      else { // FEEDBACK_LABEL_RISK_REWARD_DPO
         // Sharpe trade ratio: PnL / (Drawdown + Epsilon)
         double riskAdjPnL = SafeDiv(pnl, MathMax(0.01, MathAbs(maxDrawdown)));
         double k = 0.5;
         double s = 1.0 / (1.0 + MathExp(-k * riskAdjPnL));
         return (direction > 0) ? s : (1.0 - s);
      }
   }

public:
   CAutoFeedback() : m_model(NULL), m_symbol(_Symbol), m_timeframe((ENUM_TIMEFRAMES)Period()),
                     m_magic(0), m_modelSavePath(""),
                     m_enabled(true), m_onlineLR(0.0005), m_onlineEpochs(3), m_batchSize(8),
                     m_minBufferToTrain(5), m_maxAllowedLossDeg(0.05), m_saveInterval(1),
                     m_labelScheme(FEEDBACK_LABEL_RISK_REWARD_DPO),
                     m_confThresholdLow(0.35), m_confThresholdHigh(0.65), m_anchorRatio(0.30),
                     m_numOpenTrades(0), m_totalProcessed(0), m_totalWins(0),
                     m_rejectedAmbiguous(0), m_acceptedUpdates(0), m_rollbackCount(0),
                     m_totalPnL(0.0), m_lastBaseLoss(0.0), m_lastNewLoss(0.0),
                     m_useDB(false), m_replayBuffer(300) {}

   ~CAutoFeedback() {
      if(m_useDB) m_db.Close();
   }

   //--- Inicializacion y Configuracion
   bool Init(CSequential *model, const string symbol, const ulong magic,
             const string modelSavePath = "", ENUM_TIMEFRAMES tf = PERIOD_CURRENT) {
      m_model = model;
      m_symbol = (symbol == "") ? _Symbol : symbol;
      m_magic = magic;
      m_timeframe = (tf == PERIOD_CURRENT) ? (ENUM_TIMEFRAMES)Period() : tf;
      m_modelSavePath = modelSavePath;
      m_numOpenTrades = 0;
      ArrayResize(m_openTrades, 0);

      // Cargar Replay Buffer persistente si existe en disco (incluye simbolo, timeframe y magic)
      string bufFile = ForgeAI_GetBinaryFilename("ForgeAI_ReplayBuffer", m_symbol, m_timeframe, m_magic);
      m_replayBuffer.LoadFromFile(bufFile, (CheckPointer(m_model) == POINTER_DYNAMIC) ? m_model.Flags() : 0);

      // Recalcular estadisticas de feedback desde las experiencias guardadas
      RecalculateStatsFromBuffer();

      // Cargar operaciones abiertas registradas previamente desde disco
      LoadOpenTrades();

      return true;
   }

   void Enable(const bool enable)                          { m_enabled = enable; }
   void SetOnlineLearningRate(const double lr)             { m_onlineLR = lr; }
   void SetOnlineEpochs(const int epochs)                  { m_onlineEpochs = epochs; }
   void SetBatchSize(const int batchSize)                  { m_batchSize = batchSize; }
   void SetMinBufferToTrain(const int minSize)             { m_minBufferToTrain = minSize; }
   void SetMaxAllowedLossDegradation(const double maxDeg)  { m_maxAllowedLossDeg = maxDeg; }
   void SetSaveInterval(const int interval)                { m_saveInterval = (interval > 0) ? interval : 1; }
   void SetLabelScheme(const ENUM_FEEDBACK_LABEL_SCHEME s) { m_labelScheme = s; }
   void SetReplayCapacity(const int cap)                   { m_replayBuffer.SetCapacity(cap); }

   // Configuracion de Filtro FixMatch y Anchoring Anti-Collapse
   void SetConfidenceThresholds(double low, double high)   { m_confThresholdLow = low; m_confThresholdHigh = high; }
   void SetAnchorRatio(double ratio)                       { m_anchorRatio = MathMax(0.0, MathMin(0.8, ratio)); }
   void AddAnchorExperience(const vector &feat, double label, int direction = 1) { m_replayBuffer.AddAnchorExperience(feat, label, direction); }

   bool EnableDatabaseLogging(const string dbName = "ForgeAI_Feedback.sqlite") {
      m_useDB = m_db.Init(dbName);
      return m_useDB;
   }

   //--- Registro de Operacion (Llamar tras apertura exitosa)
   bool RegisterTrade(const ulong ticket, const vector &features, const int direction, const double entryProb = 0.5) {
      if(!m_enabled || ticket == 0 || features.Size() == 0) return false;
      if(CheckPointer(m_model) == POINTER_INVALID || !m_model.IsBuilt()) return false;
      // El vector debe coincidir con la entrada del modelo: un desajuste
      // silencioso desalineaba todo el aprendizaje posterior.
      if((int)features.Size() != m_model.InputSize())
      {
         PrintFormat("[ForgeAI AutoFeedback] Trade #%I64u rechazado: %d features, el modelo espera %d.",
                     ticket, (int)features.Size(), m_model.InputSize());
         return false;
      }
      if(entryProb < 0.0 || entryProb > 1.0) return false;

      // Filtro FixMatch: Descartar muestras con prediccion ambigua (baja confianza)
      if(entryProb > m_confThresholdLow && entryProb < m_confThresholdHigh) {
         m_rejectedAmbiguous++;
         PrintFormat("[ForgeAI AutoFeedback] Trade #%I64u rechazado por certidumbre ambigua (Prob: %.2f en zona [%.2f, %.2f])",
                     ticket, entryProb, m_confThresholdLow, m_confThresholdHigh);
         return false;
      }

      int existing = FindTradeIndex(ticket);
      if(existing >= 0) {
         m_openTrades[existing].features = features;
         m_openTrades[existing].direction = direction;
         m_openTrades[existing].entryProb = entryProb;
         SaveOpenTrades();
         return true;
      }

      ArrayResize(m_openTrades, m_numOpenTrades + 1);
      m_openTrades[m_numOpenTrades].ticket = ticket;
      m_openTrades[m_numOpenTrades].direction = direction;
      m_openTrades[m_numOpenTrades].entryProb = entryProb;
      m_openTrades[m_numOpenTrades].entryPrice = SymbolInfoDouble(m_symbol, (direction > 0) ? SYMBOL_ASK : SYMBOL_BID);
      m_openTrades[m_numOpenTrades].entryTime = TimeCurrent();
      m_openTrades[m_numOpenTrades].features = features;
      m_openTrades[m_numOpenTrades].accumulatedPnL = 0.0;
      m_openTrades[m_numOpenTrades].maxDrawdown = 0.0;
      m_openTrades[m_numOpenTrades].active = true;
      m_numOpenTrades++;
      SaveOpenTrades();

      if(m_useDB) {
         m_db.LogTrade(ticket, m_symbol, entryProb, m_openTrades[m_numOpenTrades - 1].entryPrice);
      }

      return true;
   }

   //--- Procesamiento de Feedback tras cierre de posicion
   bool ApplyFeedback(const ulong ticket, const double pnl, const double maxDrawdown = 0.0) {
      if(!m_enabled) return false;

      int idx = FindTradeIndex(ticket);
      vector feat;
      int direction = 1;
      double entryProb = 0.5;
      double trackedDrawdown = maxDrawdown;

      if(idx >= 0) {
         feat = m_openTrades[idx].features;
         direction = m_openTrades[idx].direction;
         entryProb = m_openTrades[idx].entryProb;
         if(m_openTrades[idx].maxDrawdown > trackedDrawdown)
            trackedDrawdown = m_openTrades[idx].maxDrawdown;
         RemoveTradeIndex(idx);
      } else {
         return false; // No estaba registrado en memoria local
      }

      return ApplyFeedbackExplicit(ticket, direction, pnl, entryProb, feat, trackedDrawdown);
   }

   bool ApplyFeedbackExplicit(const ulong ticket, const int direction, const double pnl,
                              const double entryProb, const vector &feat, const double maxDrawdown = 0.0) {
      if(!m_enabled || feat.Size() == 0 || CheckPointer(m_model) == POINTER_INVALID) return false;
      // Dimension distinta a la del modelo: ni EvaluateLoss ni Fit tienen sentido
      if((int)feat.Size() != m_model.InputSize()) {
         PrintFormat("[ForgeAI AutoFeedback] Trade #%I64u descartado: %d features, el modelo espera %d.",
                     ticket, (int)feat.Size(), m_model.InputSize());
         return false;
      }

      m_totalProcessed++;
      m_totalPnL += pnl;
      if(pnl > 0.0) m_totalWins++;

      double label = CalculateLabel(direction, pnl, entryProb, maxDrawdown);
      m_replayBuffer.Add(ticket, direction, pnl, label, feat, maxDrawdown);

      if(m_useDB) {
         m_db.UpdateTradeResult(ticket, pnl, label);
      }

      // Guardado persistente del replay buffer (con símbolo y timeframe)
      string bufFile = ForgeAI_GetBinaryFilename("ForgeAI_ReplayBuffer", m_symbol, m_timeframe, m_magic);
      m_replayBuffer.SaveToFile(bufFile, m_model.Flags());

      PrintFormat("[ForgeAI AutoFeedback #%d] Trade #%I64u | Dir: %s | PnL: %.2f USD | Label DPO: %.2f | Buffer: %d",
                  m_totalProcessed, ticket, (direction > 0 ? "BUY" : "SELL"), pnl, label, m_replayBuffer.Size());

      if(m_replayBuffer.Size() < m_minBufferToTrain) return true;

      // Obtener matriz mezclada (online + anclas ground-truth) para prevenir colapso
      matrix X_buf, y_buf;
      if(!m_replayBuffer.GetMixedMatrices(X_buf, y_buf, m_anchorRatio)) return false;

      // 1. Perdida base previa
      m_lastBaseLoss = m_model.EvaluateLoss(X_buf, y_buf);

      // 2. Resguardo de pesos en archivo temporal
      string backupFile = ForgeAI_GetBinaryFilename("__ForgeAI_Backup", m_symbol, m_timeframe, m_magic);
      m_model.SaveWeights(backupFile, true);

      // 3. Entrenamiento online
      double origLR = m_model.LearningRate();
      m_model.SetLearningRate(m_onlineLR);
      m_model.Fit(X_buf, y_buf, m_batchSize, m_onlineEpochs, 0.0);
      m_model.SetLearningRate(origLR);

      // 4. Perdida posterior
      m_lastNewLoss = m_model.EvaluateLoss(X_buf, y_buf);

      // 5. Control Anti-Overfitting y Rollback
      // 5. Control Anti-Overfitting y Rollback
      // Con perdida base ~0 no se puede aplicar el porcentaje: se exige que la nueva tambien sea ~0
      bool lossOk = MathIsValidNumber(m_lastNewLoss) &&
                    ((m_lastBaseLoss <= FORGEAI_EPSILON) ? (m_lastNewLoss <= FORGEAI_EPSILON)
                                                         : (m_lastNewLoss <= m_lastBaseLoss * (1.0 + m_maxAllowedLossDeg)));
      if(lossOk) {
         m_acceptedUpdates++;
         PrintFormat("[ForgeAI AutoFeedback] Update APROBADO #%d: Loss %.5f -> %.5f (Mezcla Ancla: %.0f%%)",
                     m_acceptedUpdates, m_lastBaseLoss, m_lastNewLoss, m_anchorRatio * 100.0);

         if(m_modelSavePath != "" && (m_acceptedUpdates % m_saveInterval == 0)) {
            m_model.SaveWeights(m_modelSavePath, true);
         }
      } else {
         m_rollbackCount++;
         m_model.LoadWeights(backupFile);
         PrintFormat("[ForgeAI AutoFeedback] OVERFIT DETECTADO (Rollback #%d): Loss degenero de %.5f -> %.5f!",
                     m_rollbackCount, m_lastBaseLoss, m_lastNewLoss);
      }

      return true;
   }

   //--- Captura por Evento de Transaccion
   void OnTradeTransaction(const MqlTradeTransaction &trans,
                           const MqlTradeRequest &request,
                           const MqlTradeResult &result) {
      if(!m_enabled) return;
      if(trans.type != TRADE_TRANSACTION_DEAL_ADD || trans.deal == 0) return;
      if(!HistoryDealSelect(trans.deal)) return;

      long magic = HistoryDealGetInteger(trans.deal, DEAL_MAGIC);
      string sym = HistoryDealGetString(trans.deal, DEAL_SYMBOL);
      long entry = HistoryDealGetInteger(trans.deal, DEAL_ENTRY);

      if(magic != (long)m_magic || sym != m_symbol) return;
      if(entry != DEAL_ENTRY_OUT && entry != DEAL_ENTRY_OUT_BY && entry != DEAL_ENTRY_INOUT) return;

      ulong positionId = (ulong)HistoryDealGetInteger(trans.deal, DEAL_POSITION_ID);
      if(positionId == 0) return;

      double pnl = HistoryDealGetDouble(trans.deal, DEAL_PROFIT) +
                   HistoryDealGetDouble(trans.deal, DEAL_SWAP) +
                   HistoryDealGetDouble(trans.deal, DEAL_COMMISSION);

      ApplyFeedback(positionId, pnl);
   }

   //--- Actualiza el Maximo Drawdown (MAE) de cada posicion abierta en tiempo real
   void UpdateOpenTradesDrawdown() {
      if(!m_enabled || m_numOpenTrades == 0) return;

      for(int i = 0; i < m_numOpenTrades; i++) {
         if(!m_openTrades[i].active) continue;
         ulong ticket = m_openTrades[i].ticket;
         if(PositionSelectByTicket(ticket)) {
            double profit = PositionGetDouble(POSITION_PROFIT) +
                            PositionGetDouble(POSITION_SWAP);
            if(profit < 0.0) {
               double dd = MathAbs(profit);
               if(dd > m_openTrades[i].maxDrawdown) {
                  m_openTrades[i].maxDrawdown = dd;
               }
            }
         }
      }
   }

   //--- Escaneo Periodico de Respaldo (para OnTick / OnTimer)
   void CheckClosedTrades() {
      if(!m_enabled || m_numOpenTrades == 0) return;

      // 1. Rastrear y actualizar flotante negativo maximo (MAE) de todas las operaciones abiertas
      UpdateOpenTradesDrawdown();

      for(int i = m_numOpenTrades - 1; i >= 0; i--) {
         ulong ticket = m_openTrades[i].ticket;
         if(!PositionSelectByTicket(ticket)) {
            if(HistorySelectByPosition(ticket)) {
               double totalPnL = 0.0;
               int dealCount = 0;
               int nDeals = HistoryDealsTotal();

               for(int d = 0; d < nDeals; d++) {
                  ulong dealTicket = HistoryDealGetTicket(d);
                  if(dealTicket == 0) continue;
                  long entry = HistoryDealGetInteger(dealTicket, DEAL_ENTRY);
                  if(entry == DEAL_ENTRY_OUT || entry == DEAL_ENTRY_OUT_BY || entry == DEAL_ENTRY_INOUT) {
                     totalPnL += HistoryDealGetDouble(dealTicket, DEAL_PROFIT) +
                                 HistoryDealGetDouble(dealTicket, DEAL_SWAP) +
                                 HistoryDealGetDouble(dealTicket, DEAL_COMMISSION);
                     dealCount++;
                  }
               }

               if(dealCount > 0) {
                  ApplyFeedback(ticket, totalPnL);
               } else {
                  RemoveTradeIndex(i);
               }
            } else {
               RemoveTradeIndex(i);
            }
         }
      }
   }

   //--- Telemetria y Getters
   int      GetTotalProcessed()     const { return m_totalProcessed; }
   int      GetTotalWins()          const { return m_totalWins; }
   int      GetRejectedAmbiguous()  const { return m_rejectedAmbiguous; }
   int      GetAcceptedUpdates()    const { return m_acceptedUpdates; }
   int      GetRollbackCount()      const { return m_rollbackCount; }
   double   GetTotalPnL()           const { return m_totalPnL; }
   double   GetWinRate()            const { return (m_totalProcessed > 0) ? ((double)m_totalWins / m_totalProcessed) * 100.0 : 0.0; }
   int      GetBufferSize()         const { return m_replayBuffer.Size(); }
   bool     GetReplayMatrices(matrix &X, matrix &y) const { return m_replayBuffer.GetMatrices(X, y); }

   //--- Historial de PnL del replay buffer (mas antiguo -> mas reciente).
   //    Lo consume CChampionChallenger para criterios basados en riesgo.
   bool GetPnLHistory(vector &outPnL) const
   {
      int n = m_replayBuffer.Size();
      if(n <= 0)
      {
         outPnL.Init(0);
         return false;
      }
      outPnL.Init((ulong)n);
      for(int i = 0; i < n; i++)
      {
         SFeedbackExperience exp;
         if(!m_replayBuffer.GetExperience(i, exp)) { outPnL[i] = 0.0; continue; }
         outPnL[i] = exp.pnl;
      }
      return true;
   }
   bool     GetMixedReplayMatrices(matrix &X, matrix &y) const { return m_replayBuffer.GetMixedMatrices(X, y, m_anchorRatio); }
   double   GetLastBaseLoss()       const { return m_lastBaseLoss; }
   double   GetLastNewLoss()        const { return m_lastNewLoss; }

   string GetHUD() const {
      string hud = "=== FORGEAI AUTO-FEEDBACK MONITOR ===\n";
      hud += StringFormat("Simbolo: %s | Timeframe: %s | Magic: %I64u\n", m_symbol, EnumToString(m_timeframe), m_magic);
      hud += StringFormat("Operaciones Procesadas: %d (Rechazadas por Ambigüedad: %d)\n", m_totalProcessed, m_rejectedAmbiguous);
      hud += StringFormat("WinRate Feedback: %.1f%% (%d Wins / %d Trades)\n", GetWinRate(), m_totalWins, m_totalProcessed);
      hud += StringFormat("PnL Acumulado: %.2f USD\n", m_totalPnL);
      hud += StringFormat("Replay Buffer: %d online | %d anclas (Ratio: %.0f%%)\n",
                          m_replayBuffer.Size(), m_replayBuffer.AnchorSize(), m_anchorRatio * 100.0);
      hud += StringFormat("Updates Aprobados: %d | Rollbacks: %d\n", m_acceptedUpdates, m_rollbackCount);
      hud += StringFormat("Ultima Perdida: %.5f -> %.5f\n", m_lastBaseLoss, m_lastNewLoss);
      return hud;
   }
};

#endif
