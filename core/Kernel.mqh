//+------------------------------------------------------------------+
//|                                                      Kernel.mqh   |
//|               ForgeAI Deep Learning Framework for MQL5            |
//|               https://github.com/ikhode/forgeai                    |
//| AGPL-3.0-only |
//+------------------------------------------------------------------+
//  Capa 0 (KERNEL): contratos transversales sin dependencias de
//  modelos, capas ni feedback. Cualquier modulo del framework puede
//  depender de este archivo; este archivo no depende de ninguno.
//
//  Responsabilidades:
//    1. Diagnostics bus ........ errores/telemetria deduplicada
//    2. Identity ................ identidad de artefactos y semillas
//    3. Validation .............. contratos de parametros con codigo
//    4. Plugin API .............. registro y ciclo de vida desacoplado
//
//  MQL5 no tiene namespaces: el aislamiento se logra con interfaces
//  (IForgeAIPlugin), un registro central y un contexto de servicios
//  por referencia. Ningun plugin puede borrar objetos del host.
//+------------------------------------------------------------------+
#ifndef FORGEAI_KERNEL_MQH
#define FORGEAI_KERNEL_MQH

#include "MathOps.mqh"

//+------------------------------------------------------------------+
//| 1. DIAGNOSTICS                                                   |
//+------------------------------------------------------------------+
enum ENUM_FORGEAI_LOG_LEVEL
{
   FORGEAI_LOG_TRACE = 0,   // Detalle fino (desactivado por defecto)
   FORGEAI_LOG_INFO  = 1,   // Hito normal
   FORGEAI_LOG_WARN  = 2,   // Degradacion recuperable
   FORGEAI_LOG_ERROR = 3,   // Operacion rechazada
   FORGEAI_LOG_FATAL = 4    // Estado no utilizable
};

struct SForgeAIDiagnostic
{
   ENUM_FORGEAI_LOG_LEVEL level;
   int                    code;
   datetime               when;
   string                 source;
   string                 message;
};

#define FORGEAI_KERNEL_LOG_CAPACITY 64

class CForgeAIDiagnostics
{
private:
   ENUM_FORGEAI_LOG_LEVEL m_minLevel;
   bool                   m_echo;
   int                    m_counts[5];
   int                    m_total;
   int                    m_lastCode;
   string                 m_lastMessage;
   SForgeAIDiagnostic     m_history[];
   int                    m_capacity;
   int                    m_head;
   int                    m_count;
   // Deduplicacion por clave (evita inundar el journal en OnTick)
   string                 m_throttleKey[];
   long                   m_throttleUntil[];
   int                    m_throttleCap;

   static string LevelName(const ENUM_FORGEAI_LOG_LEVEL lvl)
   {
      switch(lvl)
      {
         case FORGEAI_LOG_TRACE: return "TRACE";
         case FORGEAI_LOG_INFO:  return "INFO";
         case FORGEAI_LOG_WARN:  return "WARN";
         case FORGEAI_LOG_ERROR: return "ERROR";
         case FORGEAI_LOG_FATAL: return "FATAL";
      }
      return "LOG";
   }

   void Store(const ENUM_FORGEAI_LOG_LEVEL lvl, const int code, const string source, const string message)
   {
      int idx = m_head;
      m_history[idx].level   = lvl;
      m_history[idx].code    = code;
      m_history[idx].when    = TimeCurrent();
      m_history[idx].source  = source;
      m_history[idx].message = message;
      m_head = (m_head + 1) % m_capacity;
      if(m_count < m_capacity) m_count++;
   }

public:
   CForgeAIDiagnostics(const ENUM_FORGEAI_LOG_LEVEL minLevel = FORGEAI_LOG_INFO,
                       const int capacity = FORGEAI_KERNEL_LOG_CAPACITY,
                       const bool echo = true)
      : m_minLevel(minLevel), m_echo(echo), m_total(0), m_lastCode(0), m_lastMessage(""),
        m_capacity(MathMax(4, capacity)), m_head(0), m_count(0), m_throttleCap(32)
   {
      ArrayInitialize(m_counts, 0);
      ArrayResize(m_history, m_capacity);
      ArrayResize(m_throttleKey, 0);
      ArrayResize(m_throttleUntil, 0);
   }

   void SetMinLevel(const ENUM_FORGEAI_LOG_LEVEL lvl) { m_minLevel = lvl; }
   void SetEcho(const bool echo)                     { m_echo = echo; }
   ENUM_FORGEAI_LOG_LEVEL MinLevel() const            { return m_minLevel; }

   //--- Emite un diagnostico. Devuelve true si se registro.
   bool Emit(const ENUM_FORGEAI_LOG_LEVEL lvl, const int code, const string source, const string message)
   {
      int lv = (int)lvl;
      if(lv < 0) lv = 0;
      if(lv > 4) lv = 4;
      m_counts[lv]++;
      m_total++;
      m_lastCode    = code;
      m_lastMessage = message;
      Store((ENUM_FORGEAI_LOG_LEVEL)lv, code, source, message);
      if(!m_echo || lvl < m_minLevel) return true;
      PrintFormat("[ForgeAI %s] %s (%d): %s", LevelName((ENUM_FORGEAI_LOG_LEVEL)lv), source, code, message);
      return true;
   }

   bool Info(const int code, const string source, const string message)
   { return Emit(FORGEAI_LOG_INFO, code, source, message); }
   bool Warn(const int code, const string source, const string message)
   { return Emit(FORGEAI_LOG_WARN, code, source, message); }
   bool Error(const int code, const string source, const string message)
   { return Emit(FORGEAI_LOG_ERROR, code, source, message); }
   bool Fatal(const int code, const string source, const string message)
   { return Emit(FORGEAI_LOG_FATAL, code, source, message); }

   //--- Emite como maximo una vez por ventana temporal y clave.
   //    Pensado para rutas calientes (OnTick) donde repetir el aviso
   //    solo consume journal sin aportar informacion.
   bool Throttled(const string key, const ENUM_FORGEAI_LOG_LEVEL lvl, const int code,
                  const string source, const string message, const int cooldownSeconds = 60)
   {
      long now = (long)TimeCurrent();
      int n = ArraySize(m_throttleKey);
      for(int i = 0; i < n; i++)
      {
         if(m_throttleKey[i] == key)
         {
            if(now < m_throttleUntil[i]) return false;
            m_throttleUntil[i] = now + (long)MathMax(1, cooldownSeconds);
            return Emit(lvl, code, source, message);
         }
      }
      if(n >= m_throttleCap)
      {
         // Politica simple y acotada: reutiliza la ranura mas antigua.
         m_throttleKey[0]   = key;
         m_throttleUntil[0] = now + (long)MathMax(1, cooldownSeconds);
         return Emit(lvl, code, source, message);
      }
      ArrayResize(m_throttleKey, n + 1);
      ArrayResize(m_throttleUntil, n + 1);
      m_throttleKey[n]   = key;
      m_throttleUntil[n] = now + (long)MathMax(1, cooldownSeconds);
      return Emit(lvl, code, source, message);
   }

   int    Count(const ENUM_FORGEAI_LOG_LEVEL lvl) const
   { int i = (int)lvl; return (i >= 0 && i <= 4) ? m_counts[i] : 0; }
   int    Total()      const { return m_total; }
   int    ErrorCount() const { return m_counts[FORGEAI_LOG_ERROR] + m_counts[FORGEAI_LOG_FATAL]; }
   int    LastCode()   const { return m_lastCode; }
   string LastMessage() const { return m_lastMessage; }
   int    HistorySize() const { return m_count; }

   bool   History(const int i, SForgeAIDiagnostic &out) const
   {
      if(i < 0 || i >= m_count) return false;
      int idx = (m_head - m_count + i + m_capacity * 2) % m_capacity;
      out = m_history[idx];
      return true;
   }

   void ResetCounters()
   {
      ArrayInitialize(m_counts, 0);
      m_total = 0;
      m_lastCode = 0;
      m_lastMessage = "";
   }

   string Summary() const
   {
      return StringFormat("diag[total=%d ok=%d warn=%d err=%d]", m_total,
                          m_counts[FORGEAI_LOG_INFO] + m_counts[FORGEAI_LOG_TRACE],
                          m_counts[FORGEAI_LOG_WARN], ErrorCount());
   }
};

//+------------------------------------------------------------------+
//| 2. IDENTITY: una sola fuente de verdad para artefactos y semillas|
//+------------------------------------------------------------------+
//--- Declaracion adelantada: SForgeAIIdentity::Init la utiliza.
string ForgeAI_SanitizeToken(const string s);

struct SForgeAIIdentity
{
   string          symbol;       // Simbolo (_Symbol)
   ENUM_TIMEFRAMES timeframe;    // Timeframe ya resuelto (nunca PERIOD_CURRENT tras Init)
   ulong           magic;        // Magic number (0 = sin magic)
   string          schema;       // Etiqueta del esquema de features
   string          version;      // Version de artefactos
   string          tag;          // Etiqueta libre (A/B, set de parametros)

   void Clear()
   {
      symbol = ""; timeframe = PERIOD_CURRENT; magic = 0;
      schema = ""; version = ""; tag = "";
   }

   // Resuelve PERIOD_CURRENT una sola vez y sanea los tokens.
   void Init(const string sym, ENUM_TIMEFRAMES tf, const ulong mg,
             const string featureSchema = "", const string artifactVersion = "", const string userTag = "")
   {
      symbol    = (sym == "" || sym == NULL) ? _Symbol : sym;
      timeframe = (tf == PERIOD_CURRENT) ? (ENUM_TIMEFRAMES)Period() : tf;
      magic     = mg;
      schema    = ForgeAI_SanitizeToken(featureSchema);
      version   = ForgeAI_SanitizeToken(artifactVersion);
      tag       = ForgeAI_SanitizeToken(userTag);
   }

   string TimeframeName() const
   {
      if(timeframe == PERIOD_CURRENT) return "PERIOD_CURRENT";
      return EnumToString(timeframe);
   }

   // Clave estable y legible: identifica un espacio de artefactos completo.
   string Key() const
   {
      string k = symbol + "|" + TimeframeName() + "|" + IntegerToString((long)magic);
      if(schema  != "") k += "|" + schema;
      if(version != "") k += "|" + version;
      if(tag     != "") k += "|" + tag;
      return k;
   }

   // Hash FNV-1a de 64 bits utilizable como semilla determinista.
   ulong Seed() const
   {
      string key = Key();
      ulong h = 1469598103934665603UL;
      int n = StringLen(key);
      for(int i = 0; i < n; i++)
      {
         h ^= (ulong)StringGetCharacter(key, i);
         h *= 1099511628211UL;
      }
      if(h == 0) h = 88172645463325252UL;
      return h;
   }
};

//--- Sanea un token para que sea seguro en nombres de archivo.
string ForgeAI_SanitizeToken(const string s)
{
   string out = s;
   StringTrimLeft(out);
   StringTrimRight(out);
   StringReplace(out, " ",  "_");
   StringReplace(out, "\\", "_");
   StringReplace(out, "/",  "_");
   StringReplace(out, ":",  "_");
   StringReplace(out, "*",  "_");
   StringReplace(out, "?",  "_");
   StringReplace(out, "\"", "_");
   StringReplace(out, "<",  "_");
   StringReplace(out, ">",  "_");
   StringReplace(out, "|",  "_");
   StringReplace(out, ",",  "_");
   if(StringLen(out) > 48) out = StringSubstr(out, 0, 48);
   return out;
}

//--- Nombre canonico de artefacto: prefix_symbol_TF_magic[_schema][_version][_tag].ext
string ForgeAI_BuildArtifactName(const string prefix, const SForgeAIIdentity &id, const string ext = ".bin")
{
   string name = (prefix == "" || prefix == NULL) ? "ForgeAI_Artifact" : prefix;
   if(id.symbol != "")                        name += "_" + ForgeAI_SanitizeToken(id.symbol);
   if(id.TimeframeName() != "PERIOD_CURRENT")  name += "_" + id.TimeframeName();
   if(id.magic > 0)                            name += "_" + IntegerToString((long)id.magic);
   if(id.schema != "")                         name += "_" + id.schema;
   if(id.version != "")                        name += "_" + id.version;
   if(id.tag != "")                            name += "_" + id.tag;

   string extension = ext;
   if(extension == "" || extension == NULL) extension = ".bin";
   if(StringFind(extension, ".") != 0) extension = "." + extension;
   if(StringFind(name, extension) < 0) name += extension;
   return name;
}

//--- Aplica la semilla derivada de la identidad (reproducibilidad).
void ForgeAI_ApplySeed(const SForgeAIIdentity &id)
{
   ulong s = id.Seed() % 2147483647UL;
   if(s == 0) s = 1;
   MathSrand((int)s);
}

//--- Valida que dos identidades comparten el mismo espacio de artefactos.
bool ForgeAI_SameSpace(const SForgeAIIdentity &a, const SForgeAIIdentity &b)
{
   return (a.symbol == b.symbol && a.timeframe == b.timeframe &&
           a.magic == b.magic && a.schema == b.schema);
}

//+------------------------------------------------------------------+
//| 3. VALIDATION                                                    |
//+------------------------------------------------------------------+
struct SForgeAICheck
{
   bool   ok;
   int    code;
   string message;

   void Reset() { ok = true; code = 0; message = ""; }
};

//--- Acumula el primer fallo sin sobreescribirlo (patron fail-fast legible).
void ForgeAI_Check(SForgeAICheck &c, const bool condition, const int code, const string message)
{
   if(condition) return;
   if(c.ok || c.code == 0)
   {
      c.ok      = false;
      c.code    = code;
      c.message = message;
   }
}

bool ForgeAI_InRange(const double v, const double lo, const double hi)
{
   if(!MathIsValidNumber(v)) return false;
   return (v >= lo && v <= hi);
}

bool ForgeAI_Finite(const double v0, const double v1 = 0.0, const double v2 = 0.0)
{
   return (MathIsValidNumber(v0) && MathIsValidNumber(v1) && MathIsValidNumber(v2));
}

//+------------------------------------------------------------------+
//| 4. PLUGIN API                                                    |
//+------------------------------------------------------------------+
enum ENUM_FORGEAI_PLUGIN_KIND
{
   FORGEAI_PLUGIN_FEATURE   = 0,   // Ingenieria de features
   FORGEAI_PLUGIN_MODEL     = 1,   // Arquitectura / capas
   FORGEAI_PLUGIN_RISK      = 2,   // Filtros de riesgo y ejecucion
   FORGEAI_PLUGIN_TELEMETRY = 3,   // Metricas y HUD
   FORGEAI_PLUGIN_OTHER     = 4
};

// Contexto de servicios compartido. Todo puntero es PRESTADO: el host
// conserva la propiedad y ningun plugin debe liberarlo.
struct SForgeAIPluginContext
{
   SForgeAIIdentity    identity;
   CForgeAIDiagnostics *diagnostics;   // nunca NULL si AttachAll lo creo
   void                *model;         // CSequential* (opcional)
   void                *feedback;      // CAutoFeedback* (opcional)
   void                *host;          // Objeto del programa anfitrion (opcional)
   long                 createdAt;     // TimeCurrent() al crear el contexto
};

// Contrato minimo de plugin. Attach/Detach deben ser idempotentes y
// no asumir orden entre plugins del mismo nivel.
class IForgeAIPlugin
{
public:
   virtual string                  Name()    const { return "plugin"; }
   virtual string                  Version() const { return "1.0"; }
   virtual ENUM_FORGEAI_PLUGIN_KIND Kind()   const { return FORGEAI_PLUGIN_OTHER; }
   virtual int                     Priority() const { return 50; }   // menor = antes
   virtual bool                    Enabled() const { return true; }
   virtual bool                    Attach(const SForgeAIPluginContext &ctx) { return true; }
   virtual void                    Detach() {}
   virtual ~IForgeAIPlugin() {}
};

// Extension point para features: el host decide que proveedores activa
// y DEBE incorporar FeatureSchema() a su etiqueta de esquema.
class IForgeAIFeatureProvider : public IForgeAIPlugin
{
public:
   virtual ENUM_FORGEAI_PLUGIN_KIND Kind() const { return FORGEAI_PLUGIN_FEATURE; }
   virtual string FeatureSchema() const { return ""; }
   virtual int    FeatureCount()  const { return 0; }
   virtual bool   ComputeFeatures(vector &out) { return false; }
};

#define FORGEAI_KERNEL_MAX_PLUGINS 32

class CForgeAIPluginRegistry
{
private:
   IForgeAIPlugin *m_plugins[];
   bool            m_attached[];
   int             m_count;
   int             m_lastError;
   string          m_lastErrorMessage;

public:
   CForgeAIPluginRegistry() : m_count(0), m_lastError(0), m_lastErrorMessage("")
   {
      ArrayResize(m_plugins, 0);
      ArrayResize(m_attached, 0);
   }

   ~CForgeAIPluginRegistry()
   {
      DetachAll();
      // No se eliminan plugins: su propiedad es del llamador.
      ArrayFree(m_plugins);
      ArrayFree(m_attached);
   }

   int  Count()      const { return m_count; }
   int  LastError()  const { return m_lastError; }
   string LastErrorMessage() const { return m_lastErrorMessage; }

   int Find(const string name) const
   {
      for(int i = 0; i < m_count; i++)
         if(m_plugins[i] != NULL && m_plugins[i].Name() == name) return i;
      return -1;
   }

   bool Register(IForgeAIPlugin *plugin)
   {
      m_lastError = 0;
      m_lastErrorMessage = "";
      if(plugin == NULL)
      { m_lastError = 4001; m_lastErrorMessage = "plugin nulo"; return false; }
      if(m_count >= FORGEAI_KERNEL_MAX_PLUGINS)
      { m_lastError = 4002; m_lastErrorMessage = "limite de plugins alcanzado"; return false; }
      string name = plugin.Name();
      if(name == "" || name == NULL)
      { m_lastError = 4003; m_lastErrorMessage = "plugin sin nombre"; return false; }
      if(Find(name) >= 0)
      { m_lastError = 4004; m_lastErrorMessage = "plugin duplicado: " + name; return false; }
      ArrayResize(m_plugins, m_count + 1);
      ArrayResize(m_attached, m_count + 1);
      m_plugins[m_count]  = plugin;
      m_attached[m_count] = false;
      m_count++;
      return true;
   }

   bool Unregister(const string name, const bool detachIfAttached = true)
   {
      int idx = Find(name);
      if(idx < 0) return false;
      if(detachIfAttached && m_attached[idx])
      {
         if(CheckPointer(m_plugins[idx]) != POINTER_INVALID) m_plugins[idx].Detach();
      }
      for(int i = idx; i < m_count - 1; i++)
      {
         m_plugins[i]  = m_plugins[i + 1];
         m_attached[i] = m_attached[i + 1];
      }
      m_count--;
      ArrayResize(m_plugins, m_count);
      ArrayResize(m_attached, m_count);
      return true;
   }

   //--- Attach en orden de prioridad; devuelve cuantos se activaron.
   int AttachAll(const SForgeAIPluginContext &ctx)
   {
      int order[];
      ArrayResize(order, m_count);
      for(int i = 0; i < m_count; i++) order[i] = i;
      // Insercion estable por (Priority, Name)
      for(int i = 1; i < m_count; i++)
      {
         int key = order[i];
         int j = i - 1;
         while(j >= 0)
         {
            IForgeAIPlugin *a = m_plugins[order[j]];
            IForgeAIPlugin *b = m_plugins[key];
            bool greater = false;
            if(a.Priority() > b.Priority()) greater = true;
            else if(a.Priority() == b.Priority() && a.Name() > b.Name()) greater = true;
            if(!greater) break;
            order[j + 1] = order[j];
            j--;
         }
         order[j + 1] = key;
      }

      int attached = 0;
      for(int k = 0; k < m_count; k++)
      {
         int i = order[k];
         if(m_attached[i]) continue;
         if(CheckPointer(m_plugins[i]) == POINTER_INVALID) continue;
         if(!m_plugins[i].Enabled()) continue;
         bool ok = false;
         ok = m_plugins[i].Attach(ctx);
         if(ok)
         {
            m_attached[i] = true;
            attached++;
         }
         else if(ctx.diagnostics != NULL)
         {
            ctx.diagnostics.Warn(4010, "PluginRegistry",
                                 "Attach rechazado: " + m_plugins[i].Name());
         }
      }
      return attached;
   }

   void DetachAll()
   {
      for(int i = m_count - 1; i >= 0; i--)
      {
         if(!m_attached[i]) continue;
         if(CheckPointer(m_plugins[i]) == POINTER_INVALID) { m_attached[i] = false; continue; }
         m_plugins[i].Detach();
         m_attached[i] = false;
      }
   }

   bool   IsAttached(const string name) const
   {
      int idx = Find(name);
      return (idx >= 0 && m_attached[idx]);
   }

   int    AttachedCount() const
   {
      int n = 0;
      for(int i = 0; i < m_count; i++) if(m_attached[i]) n++;
      return n;
   }

   IForgeAIPlugin* At(const int index) const
   {
      if(index < 0 || index >= m_count) return NULL;
      return m_plugins[index];
   }

   IForgeAIPlugin* ByName(const string name) const
   {
      int idx = Find(name);
      return (idx >= 0) ? m_plugins[idx] : NULL;
   }

   int CountByKind(const ENUM_FORGEAI_PLUGIN_KIND kind) const
   {
      int n = 0;
      for(int i = 0; i < m_count; i++)
         if(m_plugins[i] != NULL && m_plugins[i].Kind() == kind) n++;
      return n;
   }

   //--- Perfil de capacidades para telemetria/MCP.
   string Summary() const
   {
      string s = StringFormat("plugins=%d attached=%d", m_count, AttachedCount());
      for(int i = 0; i < m_count; i++)
      {
         if(m_plugins[i] == NULL) continue;
         s += StringFormat(" [%s v%s %s]", m_plugins[i].Name(),
                           m_plugins[i].Version(),
                           FormatKind(m_plugins[i].Kind()));
      }
      return s;
   }

   static string FormatKind(const ENUM_FORGEAI_PLUGIN_KIND kind)
   {
      switch(kind)
      {
         case FORGEAI_PLUGIN_FEATURE:   return "feature";
         case FORGEAI_PLUGIN_MODEL:     return "model";
         case FORGEAI_PLUGIN_RISK:      return "risk";
         case FORGEAI_PLUGIN_TELEMETRY: return "telemetry";
      }
      return "other";
   }
};

#endif // FORGEAI_KERNEL_MQH
