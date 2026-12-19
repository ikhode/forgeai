//+------------------------------------------------------------------+
//|                                              ModelCheckpoint.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_MODELCHECKPOINT_MQH
#define FORGEAI_MODELCHECKPOINT_MQH

#include "BaseCallback.mqh"
#include "../utils/DataUtils.mqh"

class CModelCheckpoint : public CBaseCallback {
private:
   string m_filepath;
   double m_bestLoss;
   bool   m_saveOnlyBest;
   bool   m_save;

public:
   CModelCheckpoint(string filepath = "", bool saveOnlyBest = true, ulong magic = 0)
      : m_bestLoss(DBL_MAX), m_saveOnlyBest(saveOnlyBest), m_save(false) {
      if(filepath == "" || filepath == NULL) {
         m_filepath = ForgeAI_GetBinaryFilename("ForgeAI_Model", _Symbol, (ENUM_TIMEFRAMES)Period(), magic);
      } else {
         m_filepath = filepath;
      }
   }

   virtual void OnTrainBegin() { m_bestLoss = DBL_MAX; m_save = false; }
   virtual void OnEpochEnd(int epoch, double trainLoss, double valLoss) {
      m_save = false;
      if(!m_saveOnlyBest || valLoss < m_bestLoss) {
         if(!MathIsValidNumber(valLoss)) { m_save = false; return; }   // una perdida NaN nunca es "la mejor"
         m_bestLoss = MathMin(m_bestLoss, valLoss);
         m_save = true;
      }
   }

   virtual bool ShouldStop()       const { return false; }
   virtual bool ShouldCheckpoint() const { return m_save; }
   virtual string CheckpointPath() const { return m_filepath; }
   string FilePath()       const { return m_filepath; }
   double BestLoss()       const { return m_bestLoss; }
};

#endif
