//+------------------------------------------------------------------+
//|                                                  AutoUpdater.mqh |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai           |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
#ifndef FORGEAI_AUTOUPDATER_MQH
#define FORGEAI_AUTOUPDATER_MQH

//+------------------------------------------------------------------+
//| CAutoUpdater: Utilidad de verificacion de actualizaciones        |
//| Revisa si existe una nueva version de ForgeAI en GitHub y        |
//| muestra la instruccion de instalacion rapida de un solo comando. |
//+------------------------------------------------------------------+
class CAutoUpdater {
public:
   static string GetInstallCommand() {
      return "irm https://raw.githubusercontent.com/ikhode/forgeai/main/install.ps1 | iex";
   }

   static void PrintUpdateNotice(string currentVersion, string newVersion) {
      PrintFormat("[ForgeAI] ¡Nueva version disponible! Instalada: v%s | Ultima: v%s", currentVersion, newVersion);
      PrintFormat("[ForgeAI] Para actualizar en 1 segundo, ejecuta en PowerShell / CMD:");
      PrintFormat("[ForgeAI]   %s", GetInstallCommand());
   }
};

#endif
