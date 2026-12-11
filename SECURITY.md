# ForgeAI Security Policy & Safeguards

**Version:** 0.9.0-rc1
**Framework:** ForgeAI Native Machine Learning Infrastructure for MQL5
**Maintainers:** ForgeAI Open Source Project

---

## Reporting a vulnerability

The ForgeAI project takes model integrity and memory safety seriously. If you find
a security defect, a memory overflow, or a numerical path that can be driven to
undefined behaviour, please follow responsible disclosure:

1. **Do not open a public GitHub issue for an unpatched vulnerability.**
2. Email the maintainers, or open a private advisory on GitHub.
3. Include:
   - affected module or layer (`SecureIO`, `CTensor`, `CInferenceEngine`, ...)
   - MetaTrader 5 terminal build
   - a minimal reproducible MQL5 snippet
   - expected vs observed behaviour

We aim to acknowledge within 48 hours and to publish a patch release within 14
days.

---

## Model persistence (`SecureIO`) — what it does and does not do

ForgeAI writes model files in two formats.

**v2 — plain binary.** No obfuscation at all. Use it for your own machine.

**v3 — authenticated stream.** The file layout is `nonce(16) | ciphertext | tag(32)`
with no headers or recognisable markers. The construction is:

1. **SHA-256 in counter mode** produces the keystream that masks the payload.
   *This is not AES.* Earlier versions of this document said "AES-256"; that was
   wrong, and the code was never AES. If you need AES, use a different tool.
2. **An HMAC-like tag** over the ciphertext, computed with the same SHA-256
   machinery, is verified before any weight is applied. A corrupted or edited
   file is rejected instead of being loaded into memory. It is a tag built from
   SHA-256, not a textbook HMAC construction, and is described as such in
   `core/SecureIO.mqh`.
3. **Architecture match verification** — the serialized shapes must match the
   initialised model before weights are applied.

### The honest threat model

The key is derived from a secret compiled into the `.ex5`. That means:

| Threat | Covered? |
| --- | --- |
| Someone copies `model.bin` off your VPS and loads it into their own EA | **Yes** — they lack the secret and the label. |
| Silent corruption, truncated writes, wrong model loaded by mistake | **Yes** — the tag check fails loudly. |
| Someone edits the weights to sabotage your EA | **Yes** — the tag check fails. |
| Someone decompiles your `.ex5` and extracts the key | **No.** No in-process scheme can prevent this; the EA must be able to decrypt its own model. |
| Reverse-engineering your strategy from the binary | **No.** The obfuscation raises the cost, it does not prevent it. |

If a model is worth real money, keep it on infrastructure you control. Do not
distribute an EA whose edge lives inside a file that EA can decrypt.

---

## Memory safety & runtime guards

- **Defensive index bounds.** `CTensor` sanitises index queries and returns `0.0`
  or a clamped value on out-of-bounds access instead of reading outside the
  buffer.
- **NaN / Inf containment.** Activations and losses clamp extreme inputs to stop
  gradient explosions and `NaN` propagation across layers. `Audit01` exercises
  these paths.
- **Frozen inference path.** `CInferenceEngine::Freeze()` validates input and
  output shapes once and reuses a pre-sized output buffer, so `OnTick()` performs
  no gradient bookkeeping and no dropout. It is **allocation-light, not
  provably allocation-free**: the underlying layer forwards may still resize
  their own scratch vectors. Do not build a latency budget on the assumption of
  zero allocations — measure with `Bench_Inference.mq5`.

---

## Scope

ForgeAI is a numerical library, not a sandbox. It does not protect against:

- a hostile terminal, broker or machine;
- MQL5 code you include alongside it;
- a strategy that loses money. Correctness of the maths is verified by the audit
  matrix (`FEATURE_STATUS.md`); profitability is not a property of a library.
