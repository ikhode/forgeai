# ForgeAI CI — compile gate, unit test runner and audit runner

ForgeAI ships thirteen numerical suites, unit tests, and no DLLs. This directory contains
the runners that turn compilation, unit test execution, and suite results into a pass/fail gate.

| File | Purpose |
|---|---|
| `run_audits.ps1` | Compiles every ForgeAI program with `metaeditor64.exe` and, optionally, runs each audit suite through a terminal startup config. Writes `artifacts/ci/summary.json`. |
| `run_tests.ps1` | Executes unit tests and examples in MT5 terminal, verifying output incrementally from journal logs to avoid reading historical results from previous runs. |
| `check_version.py` | Compares the version declared in `ForgeAI.mqh` against the README badge, the newest CHANGELOG heading, `SECURITY.md` and the MCP server constant. Exits non-zero on drift. |
| `check_mcp_server.py` | Checks the MCP server against the headers: an installed `ForgeAI.mqh` resolves every `#include`, and a generated EA only uses constructors and methods that exist. Signature check only, not a compile. |
| `../../.github/workflows/forgeai-ci.yml` | GitHub Actions workflow: static checks on Ubuntu, MetaEditor compile gate (`compile-gate`), and execution gate (`test-gate`) when MT5 runtime environment is configured. |

## Stage 0 — version gate

Documentation that lies is a defect, so the runner starts by checking that the
version is declared in exactly one place. `ForgeAI.mqh`
(`FORGEAI_VERSION_MAJOR/MINOR/PATCH` and `FORGEAI_VERSION_STRING`) is the source of
truth; the README badge, the newest `CHANGELOG.md` heading, `SECURITY.md` and
`FORGEAI_FRAMEWORK_VERSION` in the MCP server are copies:

```powershell
python tools\ci\check_version.py            # 0 = coherent, 1 = drift, 2 = bad header
```

The stage is skipped with a warning when no `python` is available, so the compile
gate still works on a machine without Python.

## Stage 1 — compile gate (always available)

`metaeditor64.exe /compile` is a headless compiler. The gate fails unless **every**
program reports `0 errors, 0 warnings`:

```powershell
powershell -ExecutionPolicy Bypass -File tools\ci\run_audits.ps1 -SkipRun
```

Targets discovered automatically:

- `MQL5\Scripts\ForgeAI_Audit\*.mq5` (the thirteen audit suites plus `Bench_Inference`)
- `tests\*.mq5` (`TestTensor`, `TestActivations`, `Bench_Inference`, `TestKernel`, `TestReplayBuffer`, `TestFeedback`, etc.)
- `examples\*.mq5`

Options:

| Option | Default | Meaning |
|---|---|---|
| `-MetaEditor <path>` | auto-detect in `Program Files` | compiler binary |
| `-Mql5Root <path>` | four levels above `tools\ci` | folder that contains `Scripts\` and `Files\` |
| `-ArtifactsDir <path>` | `artifacts\ci` | where compiler logs and `summary.json` go |
| `-SkipCompile` | off | skip stage 1 |
| `-SkipRun` | off | skip stage 2 |

Exit code is `0` only when nothing failed, so the same command works as a CI step or
a pre-release check.

## Stage 2 — unit tests and suite execution

Unit test runner (`run_tests.ps1`) runs each compiled test executable in terminal and parses journal logs **incrementally** starting from the exact line position when the test started. This prevents false positives from stale journal logs created earlier in the day.

```powershell
powershell -ExecutionPolicy Bypass -File tools\ci\run_tests.ps1 `
    -Terminal "C:\MetaTrader 5\terminal64.exe" -Symbol GOLD -Period M5 -TimeoutSec 120
```

To run audit suites:

```powershell
powershell -ExecutionPolicy Bypass -File tools\ci\run_audits.ps1 `
    -Terminal "C:\MetaTrader 5\terminal64.exe" -Symbol GOLD -Period M5 -TimeoutSec 600
```

Requirements and limitations:

- **Close MetaTrader 5 first.** The terminal is a single-instance application; if one is
  already running, `/config:` is delivered to that instance and the process started by the
  runner exits immediately.
- The runner force-stops the process it spawned after the summary appears.
- Stage 2 needs a symbol with history available (`-Symbol`).
- Logs land in `artifacts\ci\logs\<Suite>.txt`.

## Recorded runs

| Date | Command | Result |
|---|---|---|
| 2026-12-05 | `run_audits.ps1 -SkipRun` | Stage 0 version gate OK (0.8.1 coherent in 4 declarations); compile gate **25/25 programs `0 errors, 0 warnings`**; `artifacts/ci/summary.json` written (compile results + last matrix line per suite); exit code 0 |
| 2026-12-05 | Audit suites executed in the terminal (MCP driven) | **617/617 checks at that run, 0 failures** — evidence appended to `MQL5/Files/ForgeAI_Audit_Matrix.txt` |
| 2026-12-05 | `tests/` programs executed in the terminal | `TestKernel`, `TestFeedback`, `TestReplayBuffer` (34), `TestActivations` (3), `TestTensor` (3), `TestKNNQLearning` (13), `PluginFeatureDemo`, `ArticleSnippetCheck` — all PASS |

The compile gate has no MT5 runtime dependency: it only needs `metaeditor64.exe`, so it can
be reproduced on any machine with MetaTrader 5 installed. Stage 2 needs an exclusive
terminal — close MetaTrader 5 first.


## GitHub Actions — the workflow is fine, the account is blocked

> **Status 2026-12-05: every push fails before the first step runs.** GitHub reports:
>
> ```
> The job was not started because your account is locked due to a billing issue.
> ```
>
> Run `47512711228` (commit `cdff62d`) shows `Static checks (Python tools + FSS schema)`
> finishing in `2s` with **no steps executed**, and both `MetaEditor compile gate` and
> `Execution gate` marked `skipped`. Every run since 2026-12-03 fails the same way in
> 3–5 seconds, which is why the badge is red: it is an account-level billing hold, not
> a defect in `forgeai-ci.yml`.
>
> Verify the cause instead of trusting this paragraph:
>
> ```powershell
> gh run view 47512711228 --repo ikhode/forgeai
> gh api repos/ikhode/forgeai/actions/runs/47512711228/jobs --jq ".jobs[] | {name:.name, conclusion:.conclusion}"
> ```
>
> To unblock: resolve the billing hold on the account, or run the same scripts on a
> self-hosted Windows runner with MetaTrader 5 installed. Until then the gate that
> actually runs is the local one recorded above, and `FEATURE_STATUS.md` says so
> instead of claiming green CI.

### The workflow as shipped

```yaml
- name: Compile gate
  shell: powershell
  run: ./tools/ci/run_audits.ps1 -MetaEditor "${{ vars.METAEDITOR_PATH }}" -Mql5Root "${{ github.workspace }}" -SkipRun

- name: Execution gate
  shell: powershell
  run: ./tools/ci/run_tests.ps1 -Terminal "${{ vars.TERMINAL_PATH }}" -Mql5Root "${{ github.workspace }}"
```

Set repository variables `METAEDITOR_PATH` and `TERMINAL_PATH` (Settings → Secrets and variables → Actions → Variables) or use a self-hosted Windows runner with MetaTrader 5 installed.

Status badge:

```
![ForgeAI CI](https://github.com/ikhode/forgeai/actions/workflows/forgeai-ci.yml/badge.svg)
```
