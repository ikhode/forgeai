//+------------------------------------------------------------------+
//|                                                 HUDDashboard.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai       |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_HUDDASHBOARD_MQH
#define FORGEAI_HUDDASHBOARD_MQH

//+------------------------------------------------------------------+
//| CForgeHUDDashboard — Componente visual reutilizable para HUDs    |
//| informativos en gráficos MT5 con soporte de throttling.         |
//+------------------------------------------------------------------+
class CForgeHUDDashboard
{
private:
   string             m_prefix;
   bool               m_visible;
   ENUM_BASE_CORNER   m_corner;
   int                m_x;
   int                m_y;
   int                m_width;
   int                m_height;
   uint               m_minMs;
   uint               m_lastUpdate;

   string             m_statusMsg;
   color              m_statusColor;

   void CreateLabel(const string name, const string text, const int x, const int y, const color clr, const int fontSize, const bool bold)
   {
      string objName = m_prefix + name;
      ObjectCreate(0, objName, OBJ_LABEL, 0, 0, 0);
      ObjectSetInteger(0, objName, OBJPROP_XDISTANCE, x);
      ObjectSetInteger(0, objName, OBJPROP_YDISTANCE, y);
      ObjectSetString(0, objName, OBJPROP_TEXT, text);
      ObjectSetInteger(0, objName, OBJPROP_COLOR, clr);
      ObjectSetInteger(0, objName, OBJPROP_FONTSIZE, fontSize);
      ObjectSetString(0, objName, OBJPROP_FONT, bold ? "Consolas Bold" : "Consolas");
      ObjectSetInteger(0, objName, OBJPROP_CORNER, m_corner);
      ObjectSetInteger(0, objName, OBJPROP_BACK, false);
   }

   void CreateSeparator(const string name, const int x, const int y, const int w)
   {
      string objName = m_prefix + name;
      ObjectCreate(0, objName, OBJ_RECTANGLE_LABEL, 0, 0, 0);
      ObjectSetInteger(0, objName, OBJPROP_XDISTANCE, x);
      ObjectSetInteger(0, objName, OBJPROP_YDISTANCE, y);
      ObjectSetInteger(0, objName, OBJPROP_XSIZE, w);
      ObjectSetInteger(0, objName, OBJPROP_YSIZE, 1);
      ObjectSetInteger(0, objName, OBJPROP_BGCOLOR, C'40,50,65');
      ObjectSetInteger(0, objName, OBJPROP_BORDER_COLOR, C'40,50,65');
      ObjectSetInteger(0, objName, OBJPROP_CORNER, m_corner);
      ObjectSetInteger(0, objName, OBJPROP_BACK, false);
   }

public:
   CForgeHUDDashboard(const string prefix = "ForgeHUD_",
                      const bool visible = true,
                      const ENUM_BASE_CORNER corner = CORNER_LEFT_UPPER,
                      const int x = 20,
                      const int y = 5,
                      const uint minMs = 400)
      : m_prefix(prefix), m_visible(visible), m_corner(corner),
        m_x(x), m_y(y), m_width(470), m_height(350),
        m_minMs(minMs), m_lastUpdate(0),
        m_statusMsg("Iniciando..."), m_statusColor(clrLime) {}

   ~CForgeHUDDashboard()
   {
      Destroy();
   }

   void Init(const bool visible, const ENUM_BASE_CORNER corner, const int x, const int y, const uint minMs = 400)
   {
      m_visible = visible;
      m_corner  = corner;
      m_x       = x;
      m_y       = y;
      m_minMs   = minMs;
   }

   void SetStatus(const string msg, const color clr = clrLightGray)
   {
      m_statusMsg   = msg;
      m_statusColor = clr;
   }

   string GetStatusMsg() const { return m_statusMsg; }
   color  GetStatusColor() const { return m_statusColor; }

   void Create(const string title)
   {
      if(!m_visible) return;

      Destroy();

      int x = m_x;
      int y = m_y;
      int width = m_width;
      int height = m_height;

      // Panel Fondo Principal
      string bgName = m_prefix + "BG";
      ObjectCreate(0, bgName, OBJ_RECTANGLE_LABEL, 0, 0, 0);
      ObjectSetInteger(0, bgName, OBJPROP_XDISTANCE, x);
      ObjectSetInteger(0, bgName, OBJPROP_YDISTANCE, y);
      ObjectSetInteger(0, bgName, OBJPROP_XSIZE, width);
      ObjectSetInteger(0, bgName, OBJPROP_YSIZE, height);
      ObjectSetInteger(0, bgName, OBJPROP_BGCOLOR, C'15,18,24');
      ObjectSetInteger(0, bgName, OBJPROP_BORDER_COLOR, C'0,180,255');
      ObjectSetInteger(0, bgName, OBJPROP_CORNER, m_corner);
      ObjectSetInteger(0, bgName, OBJPROP_BACK, false);

      // Header
      CreateLabel("HeaderTitle", title, x + 15, y + 12, clrGold, 10, true);
      CreateLabel("HeaderInfo",  "Magic: --- | Símbolo: ---", x + 15, y + 32, clrLightGray, 8, false);

      CreateSeparator("Sep1", x + 15, y + 52, width - 30);

      // Operativa
      CreateLabel("Sec1Title",   "=== OPERATIVA Y ESCALONAMIENTO IA ===", x + 15, y + 60, C'0,212,255', 8, true);
      CreateLabel("PosSummary",  "Abiertas: --/-- (BUY: -- | SELL: --) | Vol: --", x + 15, y + 78, clrWhite, 8, false);
      CreateLabel("ProfitSumm",  "Flotante: $0.00 | Equidad: $0.00 | M.Libre: $0.00", x + 15, y + 96, clrLime, 8, true);
      CreateLabel("ScaleStatus", "Escalonado: --- | Sep Mín: ---", x + 15, y + 114, clrLightGray, 8, false);

      CreateSeparator("Sep2", x + 15, y + 134, width - 30);

      // ForgeAI ML
      CreateLabel("Sec2Title",   "=== FORGEAI DEEP LEARNING (MLP) ===", x + 15, y + 142, C'0,212,255', 8, true);
      CreateLabel("MLProbs",     "P(BUY): --.-% | P(SELL): --.-% | Ventaja: ---", x + 15, y + 160, clrWhite, 8, false);
      CreateLabel("MLThresh",    "Umbral Ab: --% | Cierre: --% | Escalón: --%", x + 15, y + 178, clrLightGray, 8, false);
      CreateLabel("MLStatus",    "Online Learning: --- | Cierre IA: ---", x + 15, y + 196, clrLightGray, 8, false);

      CreateSeparator("Sep3", x + 15, y + 216, width - 30);

      // Momentum & Telemetría
      CreateLabel("Sec3Title",   "=== MOMENTUM Y TELEMETRÍA ===", x + 15, y + 224, C'0,212,255', 8, true);
      CreateLabel("MomState",    "Dirección: NEUTRAL | Pendiente: ---", x + 15, y + 242, clrWhite, 8, false);
      CreateLabel("Telemetry",   "ATR: --- | RSI: --- | Spread: ---", x + 15, y + 260, clrLightGray, 8, false);

      CreateSeparator("Sep4", x + 15, y + 280, width - 30);

      // Estado / Eventos
      CreateLabel("StatusMsg",   "Evento: " + m_statusMsg, x + 15, y + 290, m_statusColor, 8, true);

      CreateSeparator("Sep5", x + 15, y + 310, width - 30);

      // Footer
      CreateLabel("Footer",      "Estado: --- | ML: ---", x + 15, y + 320, clrLightGray, 8, true);

      ChartRedraw(0);
   }

   bool ShouldUpdate(const bool force = false)
   {
      if(!m_visible) return false;
      uint now = GetTickCount();
      if(!force && m_lastUpdate != 0 && (now - m_lastUpdate) < m_minMs) return false;
      m_lastUpdate = now;
      return true;
   }

   void SetText(const string labelKey, const string text, const color clr = CLR_NONE)
   {
      if(!m_visible) return;
      string objName = m_prefix + labelKey;
      ObjectSetString(0, objName, OBJPROP_TEXT, text);
      if(clr != CLR_NONE)
         ObjectSetInteger(0, objName, OBJPROP_COLOR, clr);
   }

   void Destroy()
   {
      ObjectsDeleteAll(0, m_prefix);
      ChartRedraw(0);
   }
};

#endif // FORGEAI_HUDDASHBOARD_MQH
