# ForgeAI tests

There is **one** canonical place to run a suite: `MQL5/Scripts/ForgeAI_Audit/`.

The **source** of those suites lives in this repository under
`Scripts/ForgeAI_Audit/` (that is `Include/ForgeAI/Scripts/ForgeAI_Audit/` in an
installed terminal). MetaTrader only runs programs from `MQL5/Scripts`, so
`install.ps1` / `install.sh` copy the files there. Edit the repository copy, never
the deployed one, or the next install will overwrite your change.
Everything in this folder is either a reusable body or an isolated unit suite
that is easier to keep next to the library.

## How to run

1. Compile (from `MQL5/`):

   ```
   "C:\Program Files\MetaTrader 5\metaeditor64.exe" /compile:"Scripts\ForgeAI_Audit\Audit10_Coverage.mq5" /log
   ```

2. Drag the resulting script onto any chart. Scripts write their result to
   `MQL5/Files/ForgeAI_Audit_Log.txt` and print the same lines in the
   `Experts` journal.

3. Read the verdict line:

   ```
   AUDIT SUMMARY [<suite>] passed=N failed=M warnings=W => OK|DEFECTS
   ```

`tools/ci/run_audits.ps1` performs the compile gate and the optional execution
stage for every suite.

## Running the `tests/` programs

The `tests/*.mq5` programs are self-contained (`OnStart` + `PASS/FAIL` line) but
they live under `Include/`, where MetaTrader cannot execute scripts. To run one:

1. Compile it (the CI gate already does).
2. Copy the resulting `.ex5` to `MQL5/Scripts/` (or a subfolder such as
   `MQL5/Scripts/ForgeAI_Tests/`).
3. Drag it onto a chart, or drive it with a `[StartUp] Script=...` config as
   described in `docs/ci.md`.

They assert through `Print`, not through `AuditHarness`, so the CI summary grep
(`AUDIT SUMMARY`) does not apply to them: read the `== <name>: PASS|FAIL ==` line
in the `Experts` journal.

> The compile gate covers every program in this folder. Runtime execution of
> `tests/` is still a manual step (copy the `.ex5`, then run it on a chart) —
> see the roadmap item in `PROJECT_BOARD.md`. The last recorded run of
> 2026-12-05 executed every program in this folder against MT5 build 6230 x64:
> `TestKernel`, `TestFeedback`, `TestReplayBuffer` (34 checks), `TestActivations`,
> `TestTensor`, `TestKNNQLearning` (13 checks) and `ArticleSnippetCheck` all passed.

## Inventory

| Program | Location | Covers |
|---|---|---|
| `Audit01_Core` | Scripts/ForgeAI_Audit | stable softmax/logsumexp, activations, numeric guards, RNG, losses + gradients, optimizers, Adam bias correction |
| `Audit02_Models` | Scripts/ForgeAI_Audit | sequential model, fit/evaluate, persistence |
| `Audit03_Prod` | Scripts/ForgeAI_Audit | production end-to-end behaviour |
| `Audit04_External` | Scripts/ForgeAI_Audit | external data paths / pipeline |
| `Audit05_Recurrent` | Scripts/ForgeAI_Audit | LSTM/GRU forward, exact BPTT, persistence |
| `Audit06_ConvAndFunctional` | Scripts/ForgeAI_Audit | Conv1D/MaxPool1D and the functional `CModel` DAG |
| `Audit07_FinancialML` | Scripts/ForgeAI_Audit | purged CV, feature importance, financial metrics |
| `Audit08_v060` | Scripts/ForgeAI_Audit | LayerNorm, attention, schedulers, clipping, class weights |
| `Audit09_Bidirectional` | Scripts/ForgeAI_Audit | BiLSTM/BiGRU shapes, wiring, gradient checks |
| `Audit13_Vision2D` | Scripts/ForgeAI_Audit | native 2D vision: Conv2D/MaxPool2D/Flatten gradients, CNN training, Save/Load, chart framebuffer extractor |
| **`Audit10_Coverage`** | Scripts/ForgeAI_Audit | normalizers, OOS scaler, DataUtils, inference engine, replay buffer, champion/challenger, SQLite, purged CV, walk-forward, schedulers, checkpoint, metrics, plain + encrypted persistence |
| `Audit11_Database` | Scripts/ForgeAI_Audit | `CDatabaseManager`: `Init`/`Close` semantics, table creation, idempotent legacy `ALTER TABLE` migration with row survival, all `LogTrade()` overloads, `UpdateTradeResult()` by ticket/position, `GetAvgConfidence()` filters, `GetSymbolTimeframeStats()` win rate/profit/confidence + out-parameter reset, quote escaping, `SaveState`/`LoadState`, session persistence |
| `Audit12_RuntimeOptimizer` | Scripts/ForgeAI_Audit | `CRuntimeOptimizer`: `AddParam` validation/clamping, guard clauses (null simulator, empty definition, short window) that must not count an optimization, first promotion of an unmeasured champion, rollback when the bar is missed, the absolute-margin rule with a negative champion, negative-but-real improvement, determinism and `Reset()` semantics. Uses an analytic `IStrategySimulator`, so every expected verdict is arithmetic |
| `Bench_Inference` | Scripts/ForgeAI_Audit | latency and training throughput |
| `TestKernel` | Include/ForgeAI/tests | identity/seed/artifact naming, diagnostics throttling, plugin registry lifecycle, champion/challenger v2, hardened optimizer |
| `TestFeedback` | Include/ForgeAI/tests | `RegisterTrade` validation, `GetPnLHistory`, champion persisted → restart → resumed (bit-exact weights), `InitOverride`, invalid holdout, `RollbackToChampion` |
| `TestReplayBuffer` | Include/ForgeAI/tests | orden cronológico de `GetMatrices`, recencia del bloque balanceado, anclas más recientes en la mezcla, `SetCapacity` conservando lo nuevo, round-trip de persistencia, descarte de features de otra dimensión y el contrato de limpieza `Clear()` / `Clear(true)` / `ClearOnline()` / `ClearAnchors()` |
| `PluginFeatureDemo` | Include/ForgeAI/examples | end-to-end plugin consumer: register, attach, schema validation against `InputSize()`, ordered detach. Script: never trades |
| `TestKNNQLearning` | Include/ForgeAI/tests | 13 deterministic checks for the RL module |
| `TestActivations` | Include/ForgeAI/tests | native vector activation mappings |
| `TestTensor` | Include/ForgeAI/tests | legacy `CTensor` behaviour (kept while the class exists) |
| `ArticleSnippetCheck` | Include/ForgeAI/tests | compiles **and runs** every code block published in `docs/mql5_article_draft.md` against the real API. If an article snippet drifts from the library, this stops compiling — which is the point. |

## Evidence artifact

`AuditHarness.mqh::AuditEnd()` appends one line per suite to
`MQL5/Files/ForgeAI_Audit_Matrix.txt` (never truncated):

```
AUDIT SUMMARY [<suite>] passed=N failed=M warnings=W => OK|DEFECTS | build <n> x64 | <timestamp>
```

Run the whole matrix, then hand that one file to a reviewer. A count written
in the docs is a claim; the artifact produced by a re-run is the evidence.

## Rules

- A new module ships with a suite, or it does not ship.
- No assertion may depend on `MathRand()`; seed with `ForgeAI_SetSeed()` when a
  value must be reproducible, and assert invariants (permutation, sum, bound)
  when it need not be.
- Any suite that writes a file deletes it before returning.
- A suite must report failures through the harness, not only through `Print`,
  so the CI grep keeps working.
