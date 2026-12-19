//+------------------------------------------------------------------+
//|                                          Audit11_Database.mq5    |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai       |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
//  AUDIT-11 is the dedicated suite for CDatabaseManager, the trade
//  memory that feeds per-symbol / per-timeframe statistics.
//
//  What it pins so it cannot silently regress:
//    - Init("") is rejected and Init(file) creates both tables;
//    - a legacy TradeMemory table (without Timeframe / PositionID) is
//      migrated in place by an idempotent ALTER TABLE and its rows
//      survive the migration;
//    - every LogTrade() overload and the UpdateTradeResult()
//      correlation (by ticket, by position id, by both) work;
//    - GetAvgConfidence(symbol, timeframe, winners_only) filters by
//      symbol, by timeframe and by winners, and escapes quotes;
//    - GetSymbolTimeframeStats() counts only closed rows (Status=1),
//      computes win rate / total profit / average confidence and
//      resets its out-parameters on an empty result;
//    - INSERT OR REPLACE keeps one row per ticket;
//    - SaveState / LoadState round-trip, overwrite and miss;
//    - data survives Close()/Init() and the manager refuses to work
//      after Close().
//
//  Deterministic: no MathRand(), fixed tickets and fixed prices.
//+------------------------------------------------------------------+
#include <ForgeAI/ForgeAI.mqh>
#include "AuditHarness.mqh"

#define DB_FILE   "ForgeAI_Audit_DB.sqlite"
#define DB_LEGACY "ForgeAI_Audit_DB_Legacy.sqlite"

//+------------------------------------------------------------------+
//| Raw SQLite helpers (independent connection, never the manager's) |
//+------------------------------------------------------------------+
bool TableExistsInFile(const string filename, const string table)
{
   int h = DatabaseOpen(filename, DATABASE_OPEN_READONLY | DATABASE_OPEN_COMMON);
   if(h == INVALID_HANDLE) return false;

   int req = DatabasePrepare(h, "SELECT name FROM sqlite_master WHERE type='table' AND name='" + table + "';");
   bool found = false;
   if(req != INVALID_HANDLE) {
      found = DatabaseRead(req);
      DatabaseFinalize(req);
   }
   DatabaseClose(h);
   return found;
}

bool ColumnExistsInFile(const string filename, const string table, const string column)
{
   int h = DatabaseOpen(filename, DATABASE_OPEN_READONLY | DATABASE_OPEN_COMMON);
   if(h == INVALID_HANDLE) return false;

   int req = DatabasePrepare(h, "PRAGMA table_info('" + table + "');");
   bool found = false;
   if(req != INVALID_HANDLE) {
      while(DatabaseRead(req)) {
         string col = "";
         if(DatabaseColumnText(req, 1, col) && col == column) { found = true; break; }
      }
      DatabaseFinalize(req);
   }
   DatabaseClose(h);
   return found;
}

long RowCountInFile(const string filename, const string table)
{
   int h = DatabaseOpen(filename, DATABASE_OPEN_READONLY | DATABASE_OPEN_COMMON);
   if(h == INVALID_HANDLE) return -1;

   int req = DatabasePrepare(h, "SELECT COUNT(*) FROM " + table + ";");
   long n = -1;
   if(req != INVALID_HANDLE) {
      if(DatabaseRead(req)) DatabaseColumnLong(req, 0, n);
      DatabaseFinalize(req);
   }
   DatabaseClose(h);
   return n;
}

//--- Tabla con el esquema previo (sin Timeframe ni PositionID).
bool CreateLegacyDatabase(const string filename)
{
   FileDelete(filename, FILE_COMMON);
   int h = DatabaseOpen(filename, DATABASE_OPEN_READWRITE | DATABASE_OPEN_CREATE | DATABASE_OPEN_COMMON);
   if(h == INVALID_HANDLE) return false;

   bool ok = DatabaseExecute(h, "CREATE TABLE TradeMemory ("
                                "Ticket INTEGER PRIMARY KEY, Symbol TEXT,"
                                "EntryTime DATETIME DEFAULT CURRENT_TIMESTAMP,"
                                "EntryConf REAL, EntryPrice REAL, Profit REAL DEFAULT 0,"
                                "ExitConf REAL DEFAULT 0, Status INTEGER DEFAULT 0);");
   ok = ok && DatabaseExecute(h, "INSERT INTO TradeMemory "
                                 "(Ticket, Symbol, EntryConf, EntryPrice, Profit, ExitConf, Status) "
                                 "VALUES (7001, 'GBPUSD', 0.66, 1.25500, 7.0, 0.70, 1);");
   DatabaseClose(h);
   return ok;
}

//+------------------------------------------------------------------+
//| A. Init, schema and key/value state                              |
//+------------------------------------------------------------------+
void Audit_Init()
{
   AuditSection("A Init, schema and key/value state");

   FileDelete(DB_FILE, FILE_COMMON);

   CDatabaseManager db;
   AuditCheck("Init with an empty name is rejected", !db.Init(""));

   AuditCheck("Init creates the database", db.Init(DB_FILE));
   db.Close();

   AuditCheck("database file exists in the common folder", FileIsExist(DB_FILE, FILE_COMMON));
   AuditCheck("TradeMemory table created", TableExistsInFile(DB_FILE, "TradeMemory"));
   AuditCheck("AgentState table created", TableExistsInFile(DB_FILE, "AgentState"));
   AuditCheck("TradeMemory has the Timeframe column", ColumnExistsInFile(DB_FILE, "TradeMemory", "Timeframe"));
   AuditCheck("TradeMemory has the PositionID column", ColumnExistsInFile(DB_FILE, "TradeMemory", "PositionID"));

   AuditCheck("reopening an existing database succeeds", db.Init(DB_FILE));
   AuditCheck("SaveState writes a key", db.SaveState("epoch", 12.0));

   double value = 0.0;
   AuditCheck("LoadState reads it back", db.LoadState("epoch", value));
   AuditNear("LoadState value", value, 12.0, 1e-12);

   AuditCheck("SaveState overwrites an existing key", db.SaveState("epoch", 13.5));
   value = 0.0;
   AuditCheck("LoadState after overwrite", db.LoadState("epoch", value));
   AuditNear("overwritten value", value, 13.5, 1e-12);

   double missing = -1.0;
   AuditCheck("LoadState of a missing key fails", !db.LoadState("no_such_key", missing));
   AuditNear("missing key leaves the output untouched", missing, -1.0, 1e-12);

   db.Close();
}

//+------------------------------------------------------------------+
//| B. Trade lifecycle: LogTrade overloads + UpdateTradeResult       |
//+------------------------------------------------------------------+
void Audit_TradeLifecycle()
{
   AuditSection("B LogTrade / UpdateTradeResult");

   CDatabaseManager db;
   if(!db.Init(DB_FILE)) {
      AuditCheck("Init for the trade lifecycle", false);
      return;
   }

   AuditCheck("LogTrade(ticket, symbol, timeframe, conf, price)",
              db.LogTrade(1001, "GOLD", "M15", 0.80, 3750.25));
   AuditCheck("LogTrade(ticket, positionId, symbol, timeframe, conf, price)",
              db.LogTrade(1003, 9003, "GOLD", "H1", 0.90, 3760.00));
   AuditCheck("LogTrade(ticket, symbol, conf, price) without timeframe",
              db.LogTrade(1004, "EURUSD", 0.50, 1.08100));

   AuditCheck("LogTrade second M15 GOLD row", db.LogTrade(1002, "GOLD", "M15", 0.60, 3755.00));
   AuditCheck("LogTrade leaves 1005 open", db.LogTrade(1005, "GOLD", "M15", 0.70, 3765.00));
   AuditCheck("LogTrade leaves 1006 open", db.LogTrade(1006, "EURUSD", "H1", 0.30, 1.08200));
   AuditCheck("re-logging an open ticket is accepted",
              db.LogTrade(1006, "EURUSD", "H1", 0.30, 1.08200));

   AuditCheck("UpdateTradeResult by ticket closes the row",
              db.UpdateTradeResult(1001, 10.0, 0.90));
   AuditCheck("UpdateTradeResult by position id closes the row",
              db.UpdateTradeResult(0, 9003, 20.0, 0.95));
   AuditCheck("UpdateTradeResult losing trade", db.UpdateTradeResult(1002, -5.0, 0.40));
   AuditCheck("UpdateTradeResult EURUSD winner", db.UpdateTradeResult(1004, 3.0, 0.55));
   AuditCheck("UpdateTradeResult(0, 0) is rejected", !db.UpdateTradeResult(0, 0, 1.0, 0.5));
   AuditCheck("UpdateTradeResult on an unknown ticket is harmless",
              db.UpdateTradeResult(999999, 1.0, 0.5));

   db.Close();
}

//+------------------------------------------------------------------+
//| C. Confidence filters and symbol escaping                        |
//+------------------------------------------------------------------+
void Audit_AvgConfidence()
{
   AuditSection("C GetAvgConfidence");

   CDatabaseManager db;
   if(!db.Init(DB_FILE)) {
      AuditCheck("Init for the confidence filters", false);
      return;
   }

   // GOLD: 0.80 (M15, closed, winner), 0.60 (M15, closed, loser),
   //       0.90 (H1, closed, winner), 0.70 (M15, still open)
   AuditNear("all GOLD rows, including the open one", db.GetAvgConfidence("GOLD"), 0.75, 1e-9);
   AuditNear("GOLD M15 (3 rows)", db.GetAvgConfidence("GOLD", "M15"), 0.70, 1e-9);
   AuditNear("GOLD M15 winners only", db.GetAvgConfidence("GOLD", "M15", true), 0.80, 1e-9);
   AuditNear("GOLD H1", db.GetAvgConfidence("GOLD", "H1"), 0.90, 1e-9);
   AuditNear("GOLD H1 winners only", db.GetAvgConfidence("GOLD", "H1", true), 0.90, 1e-9);
   AuditNear("EURUSD all timeframes", db.GetAvgConfidence("EURUSD"), 0.40, 1e-9);
   AuditNear("EURUSD M15 has no rows", db.GetAvgConfidence("EURUSD", "M15"), 0.0, 1e-12);
   AuditNear("unknown symbol returns 0", db.GetAvgConfidence("UNKNOWN"), 0.0, 1e-12);
   AuditNear("known symbol, unknown timeframe returns 0", db.GetAvgConfidence("GOLD", "H4"), 0.0, 1e-12);

   // Un apóstrofo en el símbolo debe escaparse, no inyectar SQL.
   AuditCheck("LogTrade escapes a quoted symbol",
              db.LogTrade(1008, "GOLD'S", "M15", 0.42, 1.0));
   AuditNear("quoted symbol round-trips", db.GetAvgConfidence("GOLD'S"), 0.42, 1e-9);
   AuditNear("quoted symbol does not contaminate GOLD", db.GetAvgConfidence("GOLD"), 0.75, 1e-9);

   db.Close();
}

//+------------------------------------------------------------------+
//| D. Per-symbol / per-timeframe statistics                         |
//+------------------------------------------------------------------+
void Audit_SymbolTimeframeStats()
{
   AuditSection("D GetSymbolTimeframeStats");

   CDatabaseManager db;
   if(!db.Init(DB_FILE)) {
      AuditCheck("Init for the statistics", false);
      return;
   }

   int    total = -1;
   double winRate = -1.0, profit = -1.0, avgConf = -1.0;

   AuditCheck("GOLD M15 returns closed rows",
              db.GetSymbolTimeframeStats("GOLD", "M15", total, winRate, profit, avgConf));
   AuditCheck("GOLD M15 total = 2 (open row excluded)", total == 2);
   AuditNear("GOLD M15 win rate = 50%", winRate, 50.0, 1e-9);
   AuditNear("GOLD M15 total profit = 5.0", profit, 5.0, 1e-9);
   AuditNear("GOLD M15 average confidence", avgConf, 0.70, 1e-9);

   AuditCheck("GOLD H1 returns the single closed row",
              db.GetSymbolTimeframeStats("GOLD", "H1", total, winRate, profit, avgConf));
   AuditCheck("GOLD H1 total = 1", total == 1);
   AuditNear("GOLD H1 win rate = 100%", winRate, 100.0, 1e-9);
   AuditNear("GOLD H1 total profit = 20.0", profit, 20.0, 1e-9);
   AuditNear("GOLD H1 average confidence", avgConf, 0.90, 1e-9);

   AuditCheck("GOLD across timeframes",
              db.GetSymbolTimeframeStats("GOLD", "", total, winRate, profit, avgConf));
   AuditCheck("GOLD total = 3 closed trades", total == 3);
   AuditNear("GOLD win rate = 66.67%", winRate, 200.0 / 3.0, 1e-9);
   AuditNear("GOLD total profit = 25.0", profit, 25.0, 1e-9);
   AuditNear("GOLD average confidence", avgConf, 2.3 / 3.0, 1e-9);

   AuditCheck("EURUSD across timeframes",
              db.GetSymbolTimeframeStats("EURUSD", "", total, winRate, profit, avgConf));
   AuditCheck("EURUSD total = 1 closed trade", total == 1);
   AuditNear("EURUSD total profit = 3.0", profit, 3.0, 1e-9);

   // Solo posiciones abiertas -> false y salidas reiniciadas.
   total = -1; winRate = -1.0; profit = -1.0; avgConf = -1.0;
   AuditCheck("EURUSD H1 (open only) returns false",
              !db.GetSymbolTimeframeStats("EURUSD", "H1", total, winRate, profit, avgConf));
   AuditCheck("empty result resets total", total == 0);
   AuditNear("empty result resets win rate", winRate, 0.0, 1e-12);
   AuditNear("empty result resets profit", profit, 0.0, 1e-12);
   AuditNear("empty result resets average confidence", avgConf, 0.0, 1e-12);

   total = -1; winRate = -1.0; profit = -1.0; avgConf = -1.0;
   AuditCheck("unknown symbol returns false",
              !db.GetSymbolTimeframeStats("UNKNOWN", "", total, winRate, profit, avgConf));
   AuditCheck("unknown symbol resets total", total == 0);

   db.Close();

   AuditCheck("one row per ticket after re-logging", RowCountInFile(DB_FILE, "TradeMemory") == 7);
}

//+------------------------------------------------------------------+
//| E. Legacy migration                                              |
//+------------------------------------------------------------------+
void Audit_LegacyMigration()
{
   AuditSection("E Legacy schema migration");

   AuditCheck("legacy database created", CreateLegacyDatabase(DB_LEGACY));
   AuditCheck("legacy table has no Timeframe column",
              !ColumnExistsInFile(DB_LEGACY, "TradeMemory", "Timeframe"));
   AuditCheck("legacy table has no PositionID column",
              !ColumnExistsInFile(DB_LEGACY, "TradeMemory", "PositionID"));

   CDatabaseManager db;
   AuditCheck("Init migrates the legacy database", db.Init(DB_LEGACY));
   db.Close();

   AuditCheck("Timeframe column added by migration",
              ColumnExistsInFile(DB_LEGACY, "TradeMemory", "Timeframe"));
   AuditCheck("PositionID column added by migration",
              ColumnExistsInFile(DB_LEGACY, "TradeMemory", "PositionID"));
   AuditCheck("legacy row survived the migration",
              RowCountInFile(DB_LEGACY, "TradeMemory") == 1);

   AuditCheck("reopening a migrated database succeeds", db.Init(DB_LEGACY));
   AuditCheck("migration is idempotent (still one row)",
              RowCountInFile(DB_LEGACY, "TradeMemory") == 1);

   int    total = -1;
   double winRate = -1.0, profit = -1.0, avgConf = -1.0;
   AuditCheck("legacy trade visible in the statistics",
              db.GetSymbolTimeframeStats("GBPUSD", "", total, winRate, profit, avgConf));
   AuditCheck("legacy stats total = 1", total == 1);
   AuditNear("legacy stats profit = 7.0", profit, 7.0, 1e-9);
   AuditNear("legacy confidence", db.GetAvgConfidence("GBPUSD"), 0.66, 1e-9);

   db.Close();
}

//+------------------------------------------------------------------+
//| F. Close semantics and persistence across sessions               |
//+------------------------------------------------------------------+
void Audit_CloseAndPersistence()
{
   AuditSection("F Close semantics and persistence");

   CDatabaseManager db;
   AuditCheck("Init for the persistence check", db.Init(DB_FILE));
   db.Close();

   AuditCheck("LogTrade after Close() fails", !db.LogTrade(2000, "GOLD", "M15", 0.5, 1.0));
   AuditCheck("SaveState after Close() fails", !db.SaveState("epoch", 1.0));
   double value = 0.0;
   AuditCheck("LoadState after Close() fails", !db.LoadState("epoch", value));
   AuditNear("GetAvgConfidence after Close() returns 0", db.GetAvgConfidence("GOLD"), 0.0, 1e-12);

   int    total = -1;
   double winRate = -1.0, profit = -1.0, avgConf = -1.0;
   AuditCheck("GetSymbolTimeframeStats after Close() fails",
              !db.GetSymbolTimeframeStats("GOLD", "", total, winRate, profit, avgConf));

   // Sesión nueva sobre el mismo archivo: los datos siguen ahí.
   AuditCheck("reopen for the persistence read", db.Init(DB_FILE));
   value = 0.0;
   AuditCheck("key/value state persisted across sessions",
              db.LoadState("epoch", value) && MathAbs(value - 13.5) < 1e-12);
   AuditCheck("trade statistics persisted across sessions",
              db.GetSymbolTimeframeStats("GOLD", "M15", total, winRate, profit, avgConf) && total == 2);
   AuditCheck("all trades persisted", RowCountInFile(DB_FILE, "TradeMemory") == 7);
   db.Close();

   FileDelete(DB_FILE, FILE_COMMON);
   FileDelete(DB_LEGACY, FILE_COMMON);
   AuditCheck("audit databases removed", !FileIsExist(DB_FILE, FILE_COMMON) &&
                                         !FileIsExist(DB_LEGACY, FILE_COMMON));
}

//+------------------------------------------------------------------+
//| Entry point                                                      |
//+------------------------------------------------------------------+
void OnStart()
{
   ForgeAI_SetSeed(20261205);
   AuditBegin("AUDIT-11 database: trade memory, per-symbol/timeframe stats, migration");

   Audit_Init();
   Audit_TradeLifecycle();
   Audit_AvgConfidence();
   Audit_SymbolTimeframeStats();
   Audit_LegacyMigration();
   Audit_CloseAndPersistence();

   AuditEnd();
}
//+------------------------------------------------------------------+
