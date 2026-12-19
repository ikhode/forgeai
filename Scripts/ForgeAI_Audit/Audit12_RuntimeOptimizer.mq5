//+------------------------------------------------------------------+
//|                                Audit12_RuntimeOptimizer.mq5      |
//|                         ForgeAI Deep Learning Framework for MQL5 |
//|                          https://github.com/ikhode/forgeai       |
//|     Dual AGPL-3.0-only / Commercial      |
//+------------------------------------------------------------------+
//  AUDIT-12 is the dedicated suite for CRuntimeOptimizer, the module
//  that decides in RAM whether the live parameters are replaced by a
//  better set. It had no suite of its own: the EA exercised it (5
//  promotions and 18 rollbacks in the 2026-11 GOLD H1 smoke run) but
//  nothing pinned the promotion rule, which is exactly where a silent
//  regression becomes expensive.
//
//  What it pins:
//    - AddParam() rejects empty names, min >= max, step <= 0 and
//      duplicate names, and clamps currentVal into [min, max];
//    - a mixed integer/decimal definition preserves each parameter's exact
//      value (regression: isInt was read by ClampValue before being set);
//    - Init() starts from an EMPTY definition, so a second OnInit (timeframe or
//      symbol change, recompile) can re-register the same names instead of
//      failing with INIT_PARAMETERS_INCORRECT (32767);
//    - ValidateDefinition() is false with no parameters;
//    - Optimize() refuses a null simulator, an empty definition and an
//      insufficient bar window WITHOUT counting an optimization;
//    - a measured challenger replaces an unmeasured champion (first
//      promotion), and bestParamsOut mirrors the accepted champion;
//    - a challenger that does not beat the threshold rolls back and the
//      champion parameters are preserved;
//    - the 0.8.0 absolute-margin rule: with a NEGATIVE champion fitness
//      the bar is champion + |champion| * improvement, not
//      champion * (1 + improvement). A challenger that only looks good
//      under the old (buggy) rule must be rejected;
//    - a negative champion that is genuinely improved IS promoted;
//    - GetChallengerParams() is false before Optimize() and reflects the
//      rejected candidate afterwards;
//    - Reset() restores the configured parameters and clears counters;
//    - two identical runs produce identical results (determinism).
//
//  The simulator is analytic: with METRIC_NET_PROFIT the fitness is the
//  sum of the trade PnLs, so the expected verdict is arithmetic, not a
//  fitted number.
//+------------------------------------------------------------------+
#include <ForgeAI/ForgeAI.mqh>
#include "AuditHarness.mqh"

#define SIM_IS_BARS   100
#define SIM_OOS_BARS  30
#define SIM_TOTAL     (SIM_IS_BARS + SIM_OOS_BARS)

//+------------------------------------------------------------------+
//| Analytic strategy simulator                                      |
//| mode 0: fitness = p            (higher parameter wins, improves) |
//| mode 1: IS = -p, OOS = -2.0    (flat OOS: rollback under any rule) |
//|                                 old negative-multiplier rule)     |
//| mode 2: IS = -p,               champion -0.50, challenger -0.48   |
//|         OOS = -0.48 - 0.04*p   -> must be rejected (margin rule)  |
//| mode 3: IS = -p,               champion -0.40, challenger -0.20   |
//|         OOS = -0.20 - 0.40*p   -> must be promoted                |
//+------------------------------------------------------------------+
class CAnalyticSimulator : public IStrategySimulator
{
public:
   int      m_mode;
   int      m_oosStart;
   int      m_calls;

   CAnalyticSimulator(const int mode = 0)
   {
      m_mode     = mode;
      m_oosStart = SIM_IS_BARS;
      m_calls    = 0;
   }

   virtual bool Simulate(const SParamSet &params, const int startIndex, const int count, double &outputPnLs[])
   {
      m_calls++;
      if(count <= 0 || ArraySize(params.values) < 1) return false;

      double p     = params.values[0];
      bool   isIn  = (startIndex < m_oosStart);

      ArrayResize(outputPnLs, 1);
      switch(m_mode)
      {
         case 0: outputPnLs[0] = p; break;
         case 1: outputPnLs[0] = (isIn ? -p : -2.0); break;
         case 2: outputPnLs[0] = (isIn ? -p : (-0.48 - 0.04 * p)); break;
         case 3: outputPnLs[0] = (isIn ? -p : (-0.20 - 0.40 * p)); break;
         default: return false;
      }
      return true;
   }
};

//+------------------------------------------------------------------+
//| Builds an optimizer with one parameter in [0, 1] step 0.1        |
//+------------------------------------------------------------------+
bool BuildSingleParam(CRuntimeOptimizer &opt, const ENUM_OPTIMIZATION_ALGORITHM algo,
                      const double current, const double minImprovement)
{
   bool ok = opt.Init(algo, METRIC_NET_PROFIT, SIM_IS_BARS, SIM_OOS_BARS, minImprovement);
   ok = ok && opt.AddParam("threshold", 0.0, 1.0, 0.1, current);
   return ok;
}

//+------------------------------------------------------------------+
//| A. Parameter definition                                          |
//+------------------------------------------------------------------+
void Audit_Definition()
{
   AuditSection("A Parameter definition");

   CRuntimeOptimizer opt;
   opt.Init(OPTIM_GRID, METRIC_NET_PROFIT, SIM_IS_BARS, SIM_OOS_BARS, 0.10);

   AuditCheck("ValidateDefinition() is false with no parameters", !opt.ValidateDefinition());
   AuditCheck("AddParam rejects an empty name", !opt.AddParam("", 0.0, 1.0, 0.1, 0.5));
   AuditCheck("AddParam rejects min >= max", !opt.AddParam("a", 1.0, 1.0, 0.1, 0.5));
   AuditCheck("AddParam rejects step <= 0", !opt.AddParam("b", 0.0, 1.0, 0.0, 0.5));
   AuditCheck("AddParam accepts a valid parameter", opt.AddParam("threshold", 0.0, 1.0, 0.1, 0.5));
   AuditCheck("AddParam rejects a duplicate name", !opt.AddParam("threshold", 0.0, 2.0, 0.1, 0.5));
   AuditCheck("GetParamCount() = 1", opt.GetParamCount() == 1);
   AuditCheck("ValidateDefinition() is true", opt.ValidateDefinition());

   AuditCheck("AddParam clamps currentVal above max", opt.AddParam("upper", 0.0, 10.0, 1.0, 99.0));
   SParamSet champion;
   AuditCheck("GetChampionParams() returns the current set", opt.GetChampionParams(champion));
   AuditNear("clamped current value = max", champion.values[1], 10.0, 1e-12);
   AuditNear("first parameter keeps its current value", champion.values[0], 0.5, 1e-12);

   SParamDefinition def;
   opt.GetParamDefinition(1, def);
   AuditCheck("GetParamDefinition() reports the name", def.name == "upper");
   AuditNear("GetParamDefinition() reports the clamped value", def.currentVal, 10.0, 1e-12);

   // Regresion 2026-12-05: AddParam escribia m_paramDefs[idx].isInt DESPUES de
   // ClampValue, y ClampValue lo consulta para decidir si redondea. Los
   // elementos nuevos de un array de structs no llegan inicializados a cero, de
   // modo que el valor aceptado podia redondearse (0.5 -> 1.0) de forma no
   // determinista y dos instancias identicas divergian. Contrato que lo fija:
   // en una definicion mixta cada parametro conserva EXACTAMENTE su valor.
   CRuntimeOptimizer mixed;
   mixed.Init(OPTIM_GRID, METRIC_NET_PROFIT, SIM_IS_BARS, SIM_OOS_BARS, 0.10);
   AuditCheck("mixed definition accepts an integer parameter",
              mixed.AddParam("count", 0.0, 10.0, 1.0, 3.0, true));
   AuditCheck("mixed definition accepts a decimal parameter",
              mixed.AddParam("ratio", 0.0, 1.0, 0.1, 0.5));
   SParamSet mixedSet;
   AuditCheck("mixed definition returns the champion set", mixed.GetChampionParams(mixedSet));
   AuditNear("isInt does not leak into the next parameter", mixedSet.values[1], 0.5, 1e-12);
   AuditNear("the integer parameter keeps its exact value", mixedSet.values[0], 3.0, 1e-12);

   // Regresion 2026-12-05 (segunda del dia): MetaTrader vuelve a llamar a
   // OnInit en el MISMO programa al cambiar de timeframe/simbolo, sin
   // reconstruir los globales. Init() no limpiaba la definicion, asi que el
   // segundo OnInit re-registraba los mismos nombres, AddParam() los veia como
   // duplicados y el EA abortaba con INIT_PARAMETERS_INCORRECT (32767) en cada
   // cambio de periodo. Contrato que lo fija: Init() empieza con la definicion
   // vacia; Reset() sigue conservando los parametros (seccion G).
   CRuntimeOptimizer reinit;
   reinit.Init(OPTIM_GRID, METRIC_NET_PROFIT, SIM_IS_BARS, SIM_OOS_BARS, 0.10);
   bool firstAdd = reinit.AddParam("Periodo", 5.0, 35.0, 1.0, 14.0, true);
   reinit.Init(OPTIM_GRID, METRIC_NET_PROFIT, SIM_IS_BARS, SIM_OOS_BARS, 0.10);
   bool secondAdd = reinit.AddParam("Periodo", 5.0, 35.0, 1.0, 14.0, true);
   AuditCheck("a second Init() accepts the same parameter name again", firstAdd && secondAdd);
   AuditCheck("a second Init() resets the parameter count", reinit.GetParamCount() == 1);
   SParamSet reinitSet;
   AuditCheck("re-init returns the champion set", reinit.GetChampionParams(reinitSet));
   AuditNear("re-init keeps the configured value", reinitSet.values[0], 14.0, 1e-12);
}

//+------------------------------------------------------------------+
//| B. Guards                                                        |
//+------------------------------------------------------------------+
void Audit_Guards()
{
   AuditSection("B Guard clauses");

   SParamSet out;

   CRuntimeOptimizer empty;
   empty.Init(OPTIM_GRID, METRIC_NET_PROFIT, SIM_IS_BARS, SIM_OOS_BARS, 0.10);
   AuditCheck("Optimize() rejects an empty definition", !empty.Optimize(NULL, SIM_TOTAL, out));
   AuditCheck("rejected call does not count as an optimization", empty.GetOptimizationsCount() == 0);

   CRuntimeOptimizer opt;
   AuditCheck("one-parameter optimizer built", BuildSingleParam(opt, OPTIM_GRID, 0.5, 0.10));
   AuditCheck("Optimize() rejects a null simulator", !opt.Optimize(NULL, SIM_TOTAL, out));
   AuditCheck("null simulator does not count", opt.GetOptimizationsCount() == 0);

   CAnalyticSimulator sim(0);
   AuditCheck("Optimize() rejects a short bar window",
              !opt.Optimize(&sim, SIM_TOTAL - 1, out));
   AuditCheck("short window does not count", opt.GetOptimizationsCount() == 0);
   AuditCheck("short window does not touch the simulator", sim.m_calls == 0);

   AuditCheck("Optimize() accepts exactly the required window",
              opt.Optimize(&sim, SIM_TOTAL, out));
   AuditCheck("accepted call counts as an optimization", opt.GetOptimizationsCount() == 1);
}

//+------------------------------------------------------------------+
//| C. Promotion of an unmeasured champion                           |
//+------------------------------------------------------------------+
void Audit_Promotion()
{
   AuditSection("C First promotion");

   CRuntimeOptimizer opt;
   BuildSingleParam(opt, OPTIM_GRID, 0.5, 0.10);
   CAnalyticSimulator sim(0);
   SParamSet out;

   AuditCheck("unmeasured champion is not valid", !opt.IsChampionMeasured());
   SParamSet challengerBefore;
   AuditCheck("no challenger before the first run", !opt.GetChallengerParams(challengerBefore));

   AuditCheck("higher fitness is promoted", opt.Optimize(&sim, SIM_TOTAL, out));
   AuditCheck("upgrade counted", opt.GetUpgradesCount() == 1);
   AuditCheck("champion is now measured", opt.IsChampionMeasured());
   AuditCheck("best parameter reached the grid upper bound",
              ArraySize(out.values) == 1 && MathAbs(out.values[0] - 1.0) < 1e-9);
   AuditNear("promoted fitness = 1.0", out.fitness, 1.0, 1e-9);

   SParamSet champion;
   AuditCheck("GetChampionParams() matches the promoted set", opt.GetChampionParams(champion));
   AuditNear("champion parameter stored", champion.values[0], out.values[0], 1e-12);
   AuditNear("champion fitness stored", champion.fitness, out.fitness, 1e-12);

   SParamSet challenger;
   AuditCheck("GetChallengerParams() is available after a run", opt.GetChallengerParams(challenger));
   AuditNear("challenger fitness recorded", challenger.fitness, 1.0, 1e-9);
}

//+------------------------------------------------------------------+
//| D. Rollback when the challenger does not beat the bar            |
//+------------------------------------------------------------------+
void Audit_Rollback()
{
   AuditSection("D Rollback");

   CRuntimeOptimizer opt;
   BuildSingleParam(opt, OPTIM_GRID, 0.5, 0.10);
   CAnalyticSimulator sim(1);
   SParamSet out;

   AuditCheck("challenger that does not improve is rejected", !opt.Optimize(&sim, SIM_TOTAL, out));
   AuditCheck("no upgrade counted", opt.GetUpgradesCount() == 0);
   AuditCheck("optimization still counted", opt.GetOptimizationsCount() == 1);
   AuditNear("champion keeps the configured parameter",
             ArraySize(out.values) == 1 ? out.values[0] : -1.0, 0.5, 1e-12);
   AuditNear("champion fitness comes from the OOS measurement", out.fitness, -2.0, 1e-9);

   SParamSet champion, challenger;
   AuditCheck("champion readable after the rollback", opt.GetChampionParams(champion));
   AuditCheck("challenger readable after the rollback", opt.GetChallengerParams(challenger));
   AuditNear("challenger OOS fitness recorded as -2.0", challenger.fitness, -2.0, 1e-9);
   AuditNear("champion and challenger differ only in identity",
             MathAbs(champion.fitness - challenger.fitness), 0.0, 1e-12);
}

//+------------------------------------------------------------------+
//| E. Negative champion: the absolute-margin rule                   |
//+------------------------------------------------------------------+
void Audit_NegativeMargin()
{
   AuditSection("E Negative champion margin");

   // Regresion 0.8.0: con un campeon negativo, required = champion*(1+mejora)
   // bajaba el liston (-0.55 en vez de -0.45) y promocionaba un challenger peor.
   CRuntimeOptimizer opt;
   BuildSingleParam(opt, OPTIM_GRID, 0.5, 0.10);
   CAnalyticSimulator sim(2);
   SParamSet out;

   AuditCheck("challenger below the absolute margin is rejected", !opt.Optimize(&sim, SIM_TOTAL, out));
   AuditCheck("no upgrade under the old rule", opt.GetUpgradesCount() == 0);
   AuditNear("champion fitness = -0.50", out.fitness, -0.50, 1e-9);
   AuditNear("champion parameter preserved", ArraySize(out.values) == 1 ? out.values[0] : -1.0, 0.5, 1e-12);

   SParamSet challenger;
   AuditCheck("rejected challenger recorded", opt.GetChallengerParams(challenger));
   AuditNear("challenger fitness = -0.48 (above the old bar, below the real one)",
             challenger.fitness, -0.48, 1e-9);
   AuditCheck("the rejection is not a promotion",
              challenger.fitness > out.fitness && opt.GetUpgradesCount() == 0);
}

//+------------------------------------------------------------------+
//| F. Negative champion that is genuinely improved                  |
//+------------------------------------------------------------------+
void Audit_NegativeImprovement()
{
   AuditSection("F Negative champion improved");

   CRuntimeOptimizer opt;
   BuildSingleParam(opt, OPTIM_GRID, 0.5, 0.10);
   CAnalyticSimulator sim(3);
   SParamSet out;

   AuditCheck("genuine improvement of a negative champion is promoted",
              opt.Optimize(&sim, SIM_TOTAL, out));
   AuditCheck("upgrade counted", opt.GetUpgradesCount() == 1);
   AuditNear("promoted fitness = -0.20", out.fitness, -0.20, 1e-9);
   AuditNear("promoted parameter is the in-sample best",
             ArraySize(out.values) == 1 ? out.values[0] : -1.0, 0.0, 1e-12);
}

//+------------------------------------------------------------------+
//| G. Determinism and Reset                                         |
//+------------------------------------------------------------------+
void Audit_DeterminismAndReset()
{
   AuditSection("G Determinism and Reset");

   CRuntimeOptimizer a, b;
   BuildSingleParam(a, OPTIM_GRID, 0.5, 0.10);
   BuildSingleParam(b, OPTIM_GRID, 0.5, 0.10);
   CAnalyticSimulator sa(0), sb(0);
   SParamSet outA, outB;

   a.Optimize(&sa, SIM_TOTAL, outA);
   b.Optimize(&sb, SIM_TOTAL, outB);

   AuditCheck("same input, same parameter",
              MathAbs(outA.values[0] - outB.values[0]) < 1e-12);
   AuditCheck("same input, same fitness",
              MathAbs(outA.fitness - outB.fitness) < 1e-12);
   AuditCheck("same input, same counters",
              a.GetUpgradesCount() == b.GetUpgradesCount() &&
              a.GetOptimizationsCount() == b.GetOptimizationsCount());

   a.Reset();
   SParamSet afterReset;
   AuditCheck("Reset() clears the counters",
              a.GetUpgradesCount() == 0 && a.GetOptimizationsCount() == 0);
   AuditCheck("Reset() marks the champion as unmeasured", !a.IsChampionMeasured());
   AuditCheck("Reset() returns the champion set", a.GetChampionParams(afterReset));
   // Contrato: Reset() limpia la medicion, NO deshace la promocion. La
   // promocion actualizo los valores aceptados a 1.0, asi que volver a 0.5
   // aqui seria una sorpresa peor que conservar lo aceptado.
   AuditNear("Reset() keeps the last accepted parameter", afterReset.values[0], 1.0, 1e-12);

   // Un optimizador sin promociones vuelve exactamente a lo configurado.
   CRuntimeOptimizer fresh;
   BuildSingleParam(fresh, OPTIM_GRID, 0.5, 0.10);
   fresh.Reset();
   SParamSet freshSet;
   AuditCheck("Reset() on a fresh optimizer is readable", fresh.GetChampionParams(freshSet));
   AuditNear("fresh Reset() = configured value", freshSet.values[0], 0.5, 1e-12);
   AuditNear("restored fitness = 0", afterReset.fitness, 0.0, 1e-12);
   AuditCheck("Reset() leaves the definition intact", a.ValidateDefinition());
}

//+------------------------------------------------------------------+
//| Entry point                                                      |
//+------------------------------------------------------------------+
void OnStart()
{
   ForgeAI_SetSeed(20261205);
   AuditBegin("AUDIT-12 runtime optimizer: definition, guards, promotion, rollback, margin");

   Audit_Definition();
   Audit_Guards();
   Audit_Promotion();
   Audit_Rollback();
   Audit_NegativeMargin();
   Audit_NegativeImprovement();
   Audit_DeterminismAndReset();

   AuditEnd();
}
//+------------------------------------------------------------------+
