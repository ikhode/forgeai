//+------------------------------------------------------------------+
//|                                                ReplayBuffer.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_REPLAYBUFFER_MQH
#define FORGEAI_REPLAYBUFFER_MQH

#include "../core/MathOps.mqh"

//+------------------------------------------------------------------+
//| Estructura para almacenar una experiencia individual             |
//+------------------------------------------------------------------+
struct SFeedbackExperience {
   ulong    ticket;
   datetime timestamp;
   int      direction;   // +1 Buy, -1 Sell
   double   pnl;
   double   label;
   double   maxDrawdown; // MAE (Maximum Adverse Excursion)
   vector   features;
   bool     isAnchor;    // true = Muestra de tierra (Ground-Truth histórico)
};

//+------------------------------------------------------------------+
//| CReplayBuffer: Buffer circular balanceado con Anchoring          |
//| Todas las lecturas validan el tamano del vector de features:     |
//| una experiencia con otra dimension se descarta en vez de         |
//| provocar un "array out of range" en tiempo de ejecucion.         |
//+------------------------------------------------------------------+
class CReplayBuffer {
private:
   SFeedbackExperience m_buffer[];
   SFeedbackExperience m_anchorBuffer[];
   int                 m_capacity;
   int                 m_head;
   int                 m_count;
   int                 m_anchorCount;

   // Indice fisico de la i-esima experiencia (0 = la mas antigua)
   int IndexAt(const int i) const {
      if(m_count <= 0) return -1;
      return (m_head - m_count + i + m_capacity * 2) % m_capacity;
   }

   // Tamano de features de referencia (la experiencia mas antigua valida)
   ulong FeatureSize() const {
      for(int i = 0; i < m_count; i++) {
         int idx = IndexAt(i);
         if(idx >= 0 && m_buffer[idx].features.Size() > 0) return m_buffer[idx].features.Size();
      }
      return 0;
   }

public:
   CReplayBuffer(int capacity = 300) : m_capacity(capacity), m_head(0), m_count(0), m_anchorCount(0) {
      if(m_capacity < 10) m_capacity = 10;
      ArrayResize(m_buffer, m_capacity);
      ArrayResize(m_anchorBuffer, 0);
   }

   ~CReplayBuffer() {}

   // Clear() borra solo las experiencias online. Las anclas son la memoria
   // ground-truth anti-colapso: se limpian aparte con ClearAnchors(), o con
   // Clear(true) cuando se quiere un reset total del buffer.
   void Clear(bool clearAnchors = false)
   {
      m_head = 0; m_count = 0;
      if(clearAnchors) ClearAnchors();
   }

   void ClearOnline() {
      m_head = 0;
      m_count = 0;
   }

   void ClearAnchors() {
      m_anchorCount = 0;
      ArrayResize(m_anchorBuffer, 0);
   }

   void SetCapacity(int capacity) {
      if(capacity < 10) capacity = 10;
      if(capacity == m_capacity) return;
      SFeedbackExperience temp[];
      ArrayResize(temp, m_count);
      for(int i = 0; i < m_count; i++) temp[i] = m_buffer[IndexAt(i)];
      m_capacity = capacity;
      ArrayResize(m_buffer, m_capacity);
      int keep = MathMin(m_count, m_capacity);   // al reducir se conservan las mas recientes
      for(int i = 0; i < keep; i++) m_buffer[i] = temp[m_count - keep + i];
      m_count = keep; m_head = m_count % m_capacity;
   }

   int Size() const { return m_count; }
   int AnchorSize() const { return m_anchorCount; }
   int Capacity() const { return m_capacity; }

   bool GetExperience(const int i, SFeedbackExperience &exp) const {
      if(i < 0 || i >= m_count) return false;
      int idx = IndexAt(i);
      if(idx < 0) return false;
      exp = m_buffer[idx];
      return true;
   }

   void Add(const SFeedbackExperience &exp) {
      if(m_capacity <= 0) return;
      m_buffer[m_head] = exp;
      m_head = (m_head + 1) % m_capacity;
      if(m_count < m_capacity) m_count++;
   }

   void Add(ulong ticket, int direction, double pnl, double label, const vector &feat, double maxDrawdown = 0.0) {
      SFeedbackExperience exp;
      exp.ticket = ticket;
      exp.timestamp = TimeCurrent();
      exp.direction = direction;
      exp.pnl = pnl;
      exp.label = label;
      exp.maxDrawdown = maxDrawdown;
      exp.features = feat;
      exp.isAnchor = false;
      Add(exp);
   }

   // Agrega una experiencia ancla (Ground-Truth de backtest/histórico)
   void AddAnchorExperience(const vector &feat, double label, int direction = 1) {
      SFeedbackExperience exp;
      exp.ticket = 0;
      exp.timestamp = TimeCurrent();
      exp.direction = direction;
      exp.pnl = (label >= 0.5) ? 10.0 : -10.0;
      exp.label = label;
      exp.maxDrawdown = 0.0;
      exp.features = feat;
      exp.isAnchor = true;

      ArrayResize(m_anchorBuffer, m_anchorCount + 1);
      m_anchorBuffer[m_anchorCount++] = exp;
   }

   // Retorna matrices directas del buffer online
   bool GetMatrices(matrix &X, matrix &y) const {
      if(m_count <= 0) return false;
      ulong featSize = FeatureSize();
      if(featSize == 0) return false;

      int rows = 0;
      for(int i = 0; i < m_count; i++) {
         int idx = IndexAt(i);
         if(idx >= 0 && m_buffer[idx].features.Size() == featSize) rows++;
      }
      if(rows == 0) return false;

      X.Init((ulong)rows, featSize);
      y.Init((ulong)rows, 1);

      int r = 0;
      for(int i = 0; i < m_count; i++) {
         int idx = IndexAt(i);
         if(idx < 0 || m_buffer[idx].features.Size() != featSize) continue;
         for(ulong j = 0; j < featSize; j++) X[r][j] = m_buffer[idx].features[j];
         y[r][0] = m_buffer[idx].label;
         r++;
      }
      return true;
   }

   // Retorna matrices balanceadas por estratos (BUY_WIN, BUY_LOSS, SELL_WIN, SELL_LOSS)
   // Si algun estrato queda vacio no hay balance posible: se devuelve el buffer completo.
   bool GetBalancedMatrices(matrix &X, matrix &y) const {
      if(m_count <= 0) return false;
      ulong featSize = FeatureSize();
      if(featSize == 0) return false;

      int buyWin[], buyLoss[], sellWin[], sellLoss[];
      int bw = 0, bl = 0, sw = 0, sl = 0;

      ArrayResize(buyWin, m_count);
      ArrayResize(buyLoss, m_count);
      ArrayResize(sellWin, m_count);
      ArrayResize(sellLoss, m_count);

      for(int i = 0; i < m_count; i++) {
         int idx = IndexAt(i);
         if(idx < 0 || m_buffer[idx].features.Size() != featSize) continue;
         // Estrato por resultado de la operacion. Antes se usaba pnl>0 || label>=0.5,
         // que para un SELL perdedor (label 1.0 = "el precio subio") lo clasificaba
         // como ganador y dejaba el estrato SELL_LOSS vacio.
         bool isWin;
         if(m_buffer[idx].pnl != 0.0) isWin = (m_buffer[idx].pnl > 0.0);
         else isWin = (m_buffer[idx].direction > 0) ? (m_buffer[idx].label >= 0.5)
                                                    : (m_buffer[idx].label < 0.5);
         if(m_buffer[idx].direction > 0) {
            if(isWin) buyWin[bw++] = idx;
            else      buyLoss[bl++] = idx;
         } else {
            if(isWin) sellWin[sw++] = idx;
            else      sellLoss[sl++] = idx;
         }
      }

      if(bw == 0 || bl == 0 || sw == 0 || sl == 0) return GetMatrices(X, y);

      int minCategory = MathMin(MathMin(bw, bl), MathMin(sw, sl));
      if(minCategory < 1) return GetMatrices(X, y);

      int selectedIdx[];
      int totalSel = 0;
      ArrayResize(selectedIdx, minCategory * 4);

      for(int i = bw - minCategory; i < bw; i++) selectedIdx[totalSel++] = buyWin[i];   // las mas recientes
      for(int i = bl - minCategory; i < bl; i++) selectedIdx[totalSel++] = buyLoss[i]; // las mas recientes
      for(int i = sw - minCategory; i < sw; i++) selectedIdx[totalSel++] = sellWin[i];  // las mas recientes
      for(int i = sl - minCategory; i < sl; i++) selectedIdx[totalSel++] = sellLoss[i]; // las mas recientes

      X.Init((ulong)totalSel, featSize);
      y.Init((ulong)totalSel, 1);

      for(int i = 0; i < totalSel; i++) {
         int idx = selectedIdx[i];
         for(ulong j = 0; j < featSize; j++) X[i][j] = m_buffer[idx].features[j];
         y[i][0] = m_buffer[idx].label;
      }

      return true;
   }

   // Retorna matrices mezcladas (online + anclas de tierra) para evitar colapso del modelo
   bool GetMixedMatrices(matrix &X, matrix &y, double anchorRatio = 0.30) const {
      if(m_count <= 0 && m_anchorCount == 0) return false;
      if(m_anchorCount == 0 || anchorRatio <= 0.0) return GetBalancedMatrices(X, y);

      // ratio -> proporcion de anclas; se acota para evitar la division por cero
      anchorRatio = MathMax(0.01, MathMin(0.90, anchorRatio));

      matrix X_on, y_on;
      if(!GetBalancedMatrices(X_on, y_on)) return false;

      int nOnline = (int)X_on.Rows();
      if(nOnline <= 0) return false;
      ulong featSize = X_on.Cols();

      // Solo las anclas con la misma dimension de features son utilizables
      int usableAnchors = 0;
      for(int a = 0; a < m_anchorCount; a++)
         if(m_anchorBuffer[a].features.Size() == featSize) usableAnchors++;

      int nAnchorsNeeded = (int)MathRound((double)nOnline * (anchorRatio / (1.0 - anchorRatio)));
      nAnchorsNeeded = MathMax(1, MathMin(usableAnchors, nAnchorsNeeded));
      if(usableAnchors == 0) nAnchorsNeeded = 0;

      int totalRows = nOnline + nAnchorsNeeded;
      X.Init((ulong)totalRows, featSize);
      y.Init((ulong)totalRows, 1);

      // Copiar muestras online
      for(int i = 0; i < nOnline; i++) {
         for(ulong j = 0; j < featSize; j++) X[i][j] = X_on[i][j];
         y[i][0] = y_on[i][0];
      }

      // Copiar muestras ancla
      int written = 0, cursor = m_anchorCount - 1;   // anclas mas recientes primero
      while(written < nAnchorsNeeded && cursor >= 0) {
         if(m_anchorBuffer[cursor].features.Size() != featSize) { cursor--; continue; }
         int targetRow = nOnline + written;
         for(ulong j = 0; j < featSize; j++) X[targetRow][j] = m_anchorBuffer[cursor].features[j];
         y[targetRow][0] = m_anchorBuffer[cursor].label;
         written++;
         cursor--;
      }

      // Si no se pudo escribir ninguna ancla, devolver solo el bloque online
      if(written == 0) {
         X.Init((ulong)nOnline, featSize);
         y.Init((ulong)nOnline, 1);
         for(int i = 0; i < nOnline; i++) {
            for(ulong j = 0; j < featSize; j++) X[i][j] = X_on[i][j];
            y[i][0] = y_on[i][0];
         }
      }
      else if(written < nAnchorsNeeded) {
         X.Resize((ulong)(nOnline + written), featSize);
         y.Resize((ulong)(nOnline + written), 1);
      }

      return true;
   }

   bool SaveToFile(string filename, int flags = 0) const {
      int fh = FileOpen(filename, FILE_WRITE | FILE_BIN | flags);
      if(fh == INVALID_HANDLE) return false;
      bool ok = (FileWriteInteger(fh, 0x46414952) > 0);   // "FAIR" magic header
      ok = ok && (FileWriteInteger(fh, m_count) > 0);
      ok = ok && (FileWriteInteger(fh, m_capacity) > 0);
      for(int i = 0; i < m_count && ok; i++) {
         int idx = IndexAt(i);
         if(idx < 0) continue;
         ok = ok && (FileWriteLong(fh, (long)m_buffer[idx].ticket) > 0);
         ok = ok && (FileWriteLong(fh, (long)m_buffer[idx].timestamp) > 0);
         ok = ok && (FileWriteInteger(fh, m_buffer[idx].direction) > 0);
         ok = ok && (FileWriteDouble(fh, m_buffer[idx].pnl) > 0);
         ok = ok && (FileWriteDouble(fh, m_buffer[idx].label) > 0);
         ok = ok && (FileWriteDouble(fh, m_buffer[idx].maxDrawdown) > 0);
         ulong featSize = m_buffer[idx].features.Size();
         ok = ok && (FileWriteInteger(fh, (int)featSize) > 0);
         for(ulong j = 0; j < featSize && ok; j++) ok = ok && (FileWriteDouble(fh, m_buffer[idx].features[j]) > 0);
      }

      // Bloque de anclas (v0.7). Es un apendice opcional: un lector anterior
      // solo consume las m_count experiencias online y cierra, asi que los
      // archivos siguen siendo legibles en ambos sentidos.
      ok = ok && (FileWriteInteger(fh, m_anchorCount) > 0);
      for(int i = 0; i < m_anchorCount && ok; i++) {
         ok = ok && (FileWriteLong(fh, (long)m_anchorBuffer[i].timestamp) > 0);
         ok = ok && (FileWriteInteger(fh, m_anchorBuffer[i].direction) > 0);
         ok = ok && (FileWriteDouble(fh, m_anchorBuffer[i].pnl) > 0);
         ok = ok && (FileWriteDouble(fh, m_anchorBuffer[i].label) > 0);
         ok = ok && (FileWriteDouble(fh, m_anchorBuffer[i].maxDrawdown) > 0);
         ulong featSize = m_anchorBuffer[i].features.Size();
         ok = ok && (FileWriteInteger(fh, (int)featSize) > 0);
         for(ulong j = 0; j < featSize && ok; j++)
            ok = ok && (FileWriteDouble(fh, m_anchorBuffer[i].features[j]) > 0);
      }

      FileClose(fh);
      return ok;
   }

   bool LoadFromFile(string filename, int flags = 0) {
      int fh = FileOpen(filename, FILE_READ | FILE_BIN | flags);
      if(fh == INVALID_HANDLE) return false;
      if(FileReadInteger(fh) != 0x46414952) { FileClose(fh); return false; }
      int count = FileReadInteger(fh);
      int cap   = FileReadInteger(fh);
      if(cap < 10) cap = 10;
      if(cap > 100000) cap = 100000;
      SetCapacity(cap);
      Clear();
      if(count < 0) { FileClose(fh); return false; }
      count = MathMin(count, m_capacity);
      for(int i = 0; i < count && !FileIsEnding(fh); i++) {
         SFeedbackExperience exp;
         exp.ticket = (ulong)FileReadLong(fh);
         exp.timestamp = (datetime)FileReadLong(fh);
         exp.direction = FileReadInteger(fh);
         exp.pnl = FileReadDouble(fh);
         exp.label = FileReadDouble(fh);
         exp.maxDrawdown = FileReadDouble(fh);
         int featSize = FileReadInteger(fh);
         if(featSize < 0 || featSize > 65536) { FileClose(fh); return false; }
         exp.features.Init((ulong)featSize);
         for(int j = 0; j < featSize; j++) exp.features[j] = FileReadDouble(fh);
         exp.isAnchor = false;
         Add(exp);
      }

      // Bloque de anclas opcional. Un archivo escrito antes de v0.7 termina
      // aqui: FileIsEnding devuelve true y el buffer queda sin anclas.
      ClearAnchors();
      if(!FileIsEnding(fh)) {
         int anchorCount = FileReadInteger(fh);
         if(anchorCount < 0) anchorCount = 0;
         if(anchorCount > 100000) anchorCount = 100000;
         for(int i = 0; i < anchorCount && !FileIsEnding(fh); i++) {
            SFeedbackExperience exp;
            exp.ticket = 0;
            exp.timestamp = (datetime)FileReadLong(fh);
            exp.direction = FileReadInteger(fh);
            exp.pnl = FileReadDouble(fh);
            exp.label = FileReadDouble(fh);
            exp.maxDrawdown = FileReadDouble(fh);
            int featSize = FileReadInteger(fh);
            if(featSize < 0 || featSize > 65536) { FileClose(fh); return false; }
            exp.features.Init((ulong)featSize);
            for(int j = 0; j < featSize; j++) exp.features[j] = FileReadDouble(fh);
            exp.isAnchor = true;
            ArrayResize(m_anchorBuffer, m_anchorCount + 1);
            m_anchorBuffer[m_anchorCount++] = exp;
         }
      }

      FileClose(fh);
      return true;
   }
};

#endif
