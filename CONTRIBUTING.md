# Contributing to ForgeAI

Thank you for your interest in contributing! ForgeAI grows with its community.

## Ways to Contribute

- 🐛 **Bug reports** — Open a GitHub Issue with reproduction steps
- 💡 **Feature requests** — Describe the use case and expected API
- 🔧 **Code** — See the workflow below
- 📖 **Documentation** — Improvements to README, inline comments, examples
- 💰 **Donations** — Help fund development time (see README)

## Code Contribution Workflow

```bash
1. Fork the repository on GitHub
2. git clone https://github.com/<you>/ForgeAI
3. git checkout -b feat/your-feature
4. Implement + add tests in tests/
5. git commit -m "feat: add MyNewLayer"
6. git push origin feat/your-feature
7. Open a Pull Request against main
```

## Coding Standards

- MQL5 class names: `CMyClass` (C prefix, PascalCase)
- Methods: `camelCase()`
- Constants: `UPPER_SNAKE_CASE`
- All public methods must have a `//--- brief description` comment
- All new layers must implement the `CBaseLayer` interface

## Extending ForgeAI

There are three supported ways to extend the library, in increasing order of
coupling:

1. **A new layer** — subclass `CBaseLayer`, implement `Forward`/`Backward`/`Build`/
   `Save`/`Load`/`OutputSize`/`Signature`, add one `#include` to `ForgeAI.mqh`,
   and add one check to the matching audit suite. `CSequential` must not change.
2. **A plugin** — implement `IForgeAIPlugin` (and `IForgeAIFeatureProvider` if it
   supplies features) from `core/Kernel.mqh`, then register it in a
   `CForgeAIPluginRegistry` and attach it with a `SForgeAIPluginContext`. This is
   the path for things that are useful to several EAs but are not part of the
   numerical core: alternative feature sets, risk gates, telemetry sinks.
3. **A new module** — only when it has no place in the existing tree. It must
   respect the dependency direction in `docs/ARCHITECTURE.md` (a module may
   include only modules below it), carry a unique `FORGEAI_<MODULE>_MQH` guard,
   and use `core/Kernel.mqh` for identity, diagnostics and validation instead of
   re-implementing them.

Rules that apply to all three:

- Report problems through `CForgeAIDiagnostics` (accept a `NULL` pointer and stay
  silent). Never log per tick without `Throttled()`.
- Name artifacts with `ForgeAI_BuildArtifactName()` and seed with
  `ForgeAI_ApplySeed()`, so a plugin's files cannot collide with the model's.
- A plugin library must never place, modify or close trades, and must never take
  ownership of a pointer it did not create.
- New code must compile with **0 errors, 0 warnings** together with the full
  audit tree: `tools/ci/run_audits.ps1 -SkipRun`.

## Commit Message Convention

```
feat: short description        # new feature
fix: short description         # bug fix
docs: short description        # documentation only
refactor: short description    # code refactor
test: short description        # tests
```

---

## Contributor License Agreement (CLA)

By submitting a Pull Request or code contribution to ForgeAI, you agree to the following terms:

1. **Grant of License**: You grant the primary copyright holder (`ikhode`) a perpetual, worldwide, non-exclusive, sublicensable, royalty-free license to use, reproduce, modify, display, perform, sublicense, and distribute your contribution.
2. **Dual Licensing Authority**: You acknowledge and agree that your contribution may be incorporated into ForgeAI and distributed under both open-source licenses ([GNU AGPL-3.0-only](LICENSE)) and proprietary [Commercial Licenses](LICENSE-COMMERCIAL.md) granted by the primary copyright holder.
3. **Original Work**: You represent that your contribution is your original creation and that you have full legal right to grant these permissions.
