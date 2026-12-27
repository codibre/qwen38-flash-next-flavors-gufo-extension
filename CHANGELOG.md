# Changelog

Dates are when a version was tagged here, not when it was written.

## 0.4.0 — 2026-12-26

Orca Q4_K_M support.

- Accept **Orca Q4_K_M** (`orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF`):
  routed down projections in Q5_0, dense projections and hyper-connection
  mixers in Q4_K/Q5_0/Q6_K, and a Q5_0 `per_layer_token_embd.weight` table.
  The provider probe claims any Flash-Next container with Q5_0 storage (the
  in-tree provider rejects it); dense and mixer payloads are converted to
  Q8_0/F32 host copies at bind time and released once upload finishes.
- Routed Q5_0 experts run in the flavor WMMA kernel: each 22-byte block is
  staged as a 24-byte Q5_1-shaped block with `m = -16 * d`, so the compute
  path is shared with Q5_1. `tools/tests/q5_0_wmma.sh` checks that it is
  bit-identical to Q5_1 and close to a CPU reference across projection shapes.

## 0.3.0 — 2026-12-08

Host-module release. Tagged on 2026-11-24 and held back from publishing until
the engine-side blocker cleared: flavor serving with MTP speculative decoding
and the component cache produced non-finite logits until
[gufo-org/gufo#1770](https://github.com/gufo-org/gufo/pull/1770) (*fix(qwen4exp):
keep expert counts fresh so routing-map blanking cannot overflow*) merged —
that fix ships in gufo v0.41.0, which is why 0.3.0 is released now.

- Migrate to the **`qwen38_flash_next` host module** (extension API >= 0.3.76):
  the extension is now a `WeightSource` plus Linear/LinearGroup stages over
  Gufo's shared Flash-Next runtime — Gufo owns passes, KV, MTP, vision and the
  cache ([`6328e9d`](https://github.com/codibre/qwen38-flash-next-flavors-gufo-extension/commit/6328e9d),
  [`e666829`](https://github.com/codibre/qwen38-flash-next-flavors-gufo-extension/commit/e666829)).
  The forked engine copy — drivers, runner, executor, MMQ kernels and the
  vendored family code — is dropped.
- Read flavor experts through the linear stages
  ([`aed014f`](https://github.com/codibre/qwen38-flash-next-flavors-gufo-extension/commit/aed014f)).
- Serve catch-up passes over the last row alone
  ([`82f33be`](https://github.com/codibre/qwen38-flash-next-flavors-gufo-extension/commit/82f33be)).
- Env-gated NaN/launch probe **`GSQ_NAN`** for locating non-finite logits
  ([`c6b15ff`](https://github.com/codibre/qwen38-flash-next-flavors-gufo-extension/commit/c6b15ff));
  inert unless the environment asks for it.
- Adapt to the shared-engine namespaces (gufo-org/gufo#1628, first shipping in
  v0.41.0): host model types are referenced as `gufo::models::qwen4exp::*`
  through the flash_next forwarding headers; the runner factory remains under
  `gufo::models::qwen38_flash_next`.
- The module names `qwen38_flash_next` in `depends`, so it loads only into a
  Gufo with that in-tree extension built in.

## 0.2.0 — 2026-11-22

First version submitted to [gufo-org/gufo-extension](https://github.com/gufo-org/gufo-extension).

- `fix(ple)`: accept and decode a **`Q5_1`** `per_layer_token_embd.weight`. AtomicChat's
  AD builds ship their n-gram table in `Q5_1`, which the table binder rejected
  ([`0e5ef6d`](https://github.com/codibre/qwen38-flash-next-flavors-gufo-extension/commit/0e5ef6d)).
- `fix(reader)`: accept `bool` metadata arrays (no `kBool` arm in `ReadArray`, which
  surfaced as `malformed GGUF header`) and read `split.count` at any width — Swift 1.5
  stores it as `u16` where the Coder files use `u64` (contributed by
  [@alytaphoenix](https://github.com/alytaphoenix) in PR #1).
- `docs`: README restructured around the artifacts and what was measured. New
  [docs/FLAVORS.md](docs/FLAVORS.md) with the per-tier header pre-flight and
  [docs/MODULE_ABI.md](docs/MODULE_ABI.md) with the module-ABI rules. The stale claim
  that loading requires a patched Gufo core is gone, along with two hardcoded local
  paths in `tools/tests/`.
- `chore`: version raised from 0.1.0 with the Q5_1 support, since it widens what the
  extension loads.

## 0.1.0 — never tagged

The initial extension, developed untagged across the work below. Folded into 0.2.0.

- Port of [gufo-org/gufo#939](https://github.com/gufo-org/gufo/pull/939) model support
  (config, weights, IQ decode kernels, projection and routed-WMMA tests) out of core
  and into an extension.
- Owns the artifact read end to end: `probe_gguf` accepts unsized GGUF tensors and the
  fused 3-D expert slabs, which the in-tree Flash-Next provider rejects.
- Loads as a **module** against the running `gufo` binary instead of a source build, and
  hides its symbols so they cannot be interposed by the executable
  ([docs/MODULE_ABI.md](docs/MODULE_ABI.md)).
- Declares the unsplit `TextSchedulingProfile` required since extension API 0.3.
- Baseline and kernel harnesses: slot baseline over llama-swap, DRAM/LLC/LDS peak
  probe, routed decode bench, idle-GPU kernel A/B with a differential bitwise gate and
  a negative control.
