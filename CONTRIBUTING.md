# Contributing to ForgeAI

Thank you for your interest in contributing to ForgeAI!

ForgeAI is a native MQL5 machine-learning framework for MetaTrader 5. Contributions from developers, researchers, and the trading technology community are welcome.

## 1. Ways to Contribute

You can contribute through:

- **Bug reports:** Open a GitHub Issue with clear reproduction steps.
- **Feature requests:** Describe the use case, expected behavior, and API impact.
- **Code:** Submit fixes, layers, optimizers, models, validation tools, and other improvements.
- **Documentation:** Improve technical documentation, examples, and tutorials.
- **Testing:** Add audit cases, regression tests, and reproducible benchmarks.
- **Community support:** Help other developers understand and use ForgeAI.

## 2. Contribution Workflow

1. Fork the repository.
2. Clone your fork.
3. Create a feature branch.
4. Implement your changes.
5. Add or update tests and audit cases.
6. Verify compilation and relevant audit suites.
7. Commit and push your changes.
8. Open a Pull Request against `main`.
9. Complete the applicable Contributor License Agreement (CLA) process before your contribution is merged.

Example:

```bash
git clone https://github.com/<your-account>/forgeai.git
cd forgeai
git checkout -b feat/your-feature
```

## 3. Coding Standards

- MQL5 class names: `CMyClass` (C prefix, PascalCase).
- Methods: `camelCase()`.
- Constants: `UPPER_SNAKE_CASE`.
- Public methods should include a brief documentation comment.
- New layers must implement the appropriate `CBaseLayer` interface.
- Follow the dependency direction documented in `docs/ARCHITECTURE.md`.
- Avoid introducing unnecessary external dependencies.
- Preserve backward compatibility unless a breaking change is explicitly approved.

All changes must include appropriate tests or audit coverage.

## 4. Extending ForgeAI

There are three supported extension approaches.

### 4.1 New Layer

A new layer should:

- Extend `CBaseLayer`.
- Implement the required lifecycle and computational methods.
- Follow existing initialization and memory-management conventions.
- Include appropriate forward and backward validation.
- Be registered through the appropriate framework include structure.
- Include regression or numerical audit coverage.

### 4.2 Plugin

A plugin should implement the relevant interfaces defined in `core/Kernel.mqh`, including:

- `IForgeAIPlugin`
- `IForgeAIFeatureProvider`, where applicable.

Plugins must respect the registration lifecycle and ownership rules.

A plugin must not take ownership of pointers it did not create.

Plugins must not place, modify, or close trades unless a separately documented integration explicitly authorizes that behavior. The ForgeAI numerical framework itself must remain independent of trading execution.

### 4.3 New Module

A new module must:

- Respect the dependency direction in `docs/ARCHITECTURE.md`.
- Use a unique include guard.
- Follow existing naming and documentation conventions.
- Reuse shared kernel functionality where appropriate.
- Include tests and audit coverage.

## 5. Diagnostics and Runtime Requirements

- Use `CForgeAIDiagnostics` where appropriate.
- Accept a `NULL` diagnostics pointer when the relevant API permits it.
- Avoid logging on every tick.
- Use throttling for repetitive runtime diagnostics.
- Name artifacts using the established ForgeAI artifact naming utilities.
- Apply deterministic seed handling through the framework's supported mechanisms.

## 6. Testing and Validation

Before submitting a Pull Request:

- Compile affected MQL5 programs.
- Run the relevant audit suites.
- Verify that existing functionality has not regressed.
- Include test evidence for numerical or behavioral changes.
- Document any known limitations.

Where the required MetaTrader 5 environment is unavailable, state that explicitly. Do not claim successful compilation or execution without actually performing it.

The repository's documented audit command is:

```powershell
powershell -ExecutionPolicy Bypass -File tools\ci\run_audits.ps1 -SkipRun
```

The expected compile result is zero errors and zero warnings for the programs covered by that validation process.

## 7. Contributor License Agreement (CLA)

ForgeAI uses a dual-licensing model:

- GNU AGPL-3.0-only.
- Separate proprietary commercial licensing agreements.

To support this model, contributors whose work is intended for inclusion in the dual-licensed project must accept the following Contributor License Agreement before their contribution is merged.

### 7.1 Copyright Ownership

You retain copyright ownership of your contribution.

This agreement does not transfer ownership of your contribution to ikhode or to another project maintainer.

### 7.2 Grant of Rights

You grant ikhode, as the primary maintainer of ForgeAI, a perpetual, worldwide, non-exclusive, royalty-free, irrevocable (subject to applicable law), sublicensable license to:

- Use and reproduce your contribution.
- Modify and prepare derivative works of your contribution.
- Incorporate your contribution into ForgeAI.
- Distribute and make available your contribution as part of ForgeAI.
- Publicly display and perform your contribution where applicable.
- Sublicense your contribution under the licensing models described in this agreement.

This grant is intended to permit distribution of your contribution as part of ForgeAI under AGPL-3.0-only and under separate proprietary commercial licenses.

The grant is limited to rights you own or are legally authorized to grant.

### 7.3 Originality and Authority

You represent that:

- You created the contribution or have sufficient rights to submit it.
- You have authority to grant the permissions described in this agreement.
- Your contribution does not knowingly violate another person's copyright, trade secrets, or other rights.
- Any third-party material included in your contribution has been identified and is compatible with the proposed inclusion and licensing.

If your contribution was created within employment, contractual, or institutional obligations, you must ensure that you have the necessary authorization before submitting it.

### 7.4 No Copyright Assignment

This CLA is a license grant, not a copyright assignment.

You retain ownership of your contribution, subject to the permissions granted above.

### 7.5 No Automatic Acceptance by Submission

Submitting a Pull Request does not, by itself, establish that the CLA has been accepted.

Before merging a contribution subject to this CLA, the project must obtain and retain an affirmative, verifiable acceptance from the contributor through a designated CLA acceptance mechanism or another documented process.

The project must not represent a contribution as commercially authorized if the relevant acceptance has not been recorded.

### 7.6 Existing Contributions

This CLA applies to contributions for which the contributor has validly accepted it.

It does not retroactively modify the rights associated with contributions submitted before acceptance.

The project must review historical contributions separately when determining whether they may be included in proprietary commercial distributions.

### 7.7 Third-Party Components

This agreement does not grant the project rights over third-party material that you do not own or control.

Third-party components must be identified and remain subject to their respective licenses.

## 8. CLA Acceptance and Recordkeeping

The project maintainers are responsible for:

- Providing contributors with access to the complete CLA terms.
- Obtaining explicit acceptance before merging covered contributions.
- Retaining a verifiable record of acceptance.
- Identifying contributions for which the necessary authorization is missing.
- Avoiding commercial relicensing claims where the required permissions have not been obtained.

A CLA acceptance tool or equivalent documented mechanism may be used to automate this process.

Until such a mechanism is configured and operational, maintainers must obtain and record acceptance through an explicit documented process.

## 9. Commit Message Convention

Use clear, descriptive commit messages:

```
feat: add a new layer
fix: correct optimizer behavior
docs: improve API documentation
refactor: simplify model initialization
test: add recurrent gradient checks
```

## 10. Licensing Questions

For questions about the open-source license, commercial licensing, or contributor rights, consult:

- `LICENSE`
- `LICENSE-COMMERCIAL.md`
- `COPYRIGHT`
- `NOTICE`

For legal questions involving your individual contribution or obligations, obtain independent legal advice.

---

Thank you for helping make ForgeAI a stronger MQL5 machine-learning framework.
