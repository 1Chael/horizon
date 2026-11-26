> 🤖 Opened by 1Chael's AI agent (OpenCode, DeepSeek V4.1 Flash Free), not by 1Chael personally.

# `fix(worldgen)`: make the density min/max nodes Java-exact

**DRAFT — not posted, not pushed.** This is the review body for a standalone
slice of the GPU-density branch. For the user to approve before anything goes
outward.

## What and why

Vanilla's `min`/`max` density functions are `Math.min(float,float)` /
`Math.max(float,float)`, not a comparison that picks an operand:

- a NaN **left** operand wins, with its payload and sign;
- otherwise a NaN **right** operand is returned by the ordered comparison, again
  with its payload;
- two zeros combine with bitwise OR for `min` (negative zero wins) and bitwise
  AND for `max` (positive zero wins);
- otherwise the ordered comparison decides.

Horizon had four deviations from that rule, all found by a Java 26 oracle on the
same raw-bit edge matrix:

| Path | Before | Cause |
|---|---:|---|
| IR mirror `binary_value` | **100/392** | canonicalised every NaN to `0x7fc00000` |
| production scalar `sample_value` | **102/392** | canonical NaN; early-out used `<=`/`>=` where vanilla uses `<`/`>` |
| production bulk `apply_bulk` | **68/392** | `if right < left` is not `Math.min`/`Math.max` for NaN or signed zero |
| WGSL `java_min_f`/`java_max_f` (RADV) | **4/196** edge pairs | `OpFOrdEqual b, 0` flushed a subnormal operand, so the both-zero branch fired |

The WGSL four were exactly `(0, min-subnormal)`, `(-0, min-subnormal)`,
`(min-subnormal, 0)` and `(min-subnormal, -0)` per kind: RADV flushed the
subnormal inside the float compare, then the `±0` bitwise branch invented a
result that was neither the flushed nor the exact value.

After this patch the IR mirror, production scalar and production bulk paths are
**0/392** against Java 26; the WGSL helpers are **0/8,388** on RADV hardware, and
the Rust scalar+bulk paths are **0/16,776** on the same pairs.

## Vanilla reference

`javap -p -c` on `net/minecraft/world/level/levelgen/DensityFunctions$Ap2`
from the local 1.21.10 jar (the pinned 26.3 sources are not present in this
checkout) shows:

- `compute` dispatches on the type ordinal to
  `invokestatic java/lang/Math.min:(DD)D` / `Math.max`;
- `fillArray` does a `dcmpl`/`dcmpg` bound test, then the same
  `Math.min`/`Math.max` calls.

The strict bound test is why the early-out is `<`/`>`, not `<=`/`>=`: with
`<=`, `min(+0, -0)` returns `+0` from the early-out and misses `Math.min`'s
`-0`. The patch keeps the fast path only where it is exactly the Java rule and
falls back to `java_min`/`java_max` everywhere else.

## Files

| File | Ins | Del | Changed |
|---|---:|---:|---:|
| `crates/horizon-core/src/density/arithmetic.rs` | 45 | 30 | 75 |
| `crates/horizon-core/src/density/program.rs` | 19 | 11 | 30 |
| `crates/horizon-core/src/density/spirv.rs` | 36 | 40 | 76 |
| `crates/horizon-core/src/density/tests.rs` | 299 | 1 | 300 |
| **Total** | **399** | **82** | **481** |

What each does:

- **`arithmetic.rs`** — `java_min`/`java_max` return a NaN left operand directly
  and let the ordered comparison return a NaN right operand, so payloads and
  signs survive. The scalar early-out becomes `left < right_min` /
  `left > right_max`; `apply`/`apply_bulk` use the same bound test followed by
  `java_min`/`java_max` (vanilla `fillArray` semantics). The constant-folded
  `UnaryOp::Minimum`/`Maximum` bulk path drops its non-vanilla
  `if right < value { right } else { value }` shortcut.
- **`program.rs` (WGSL)** — `float_key` maps a non-NaN `f32` to a monotone
  `u32` key (IEEE total order); `java_min_f`/`java_max_f` test `OpIsNan` first
  and then compare keys. The ordered test is integer-only, so an adapter that
  flushes denormals cannot change it, and `-0 < +0` falls out of the key with
  no zero branch.
- **`spirv.rs`** — the same key (`OpULessThanEqual`/`OpUGreaterThanEqual` over
  `float_key`) with `OpIsNan` selects, replacing the float compares. Every
  emitted module is assembled and validated by the existing
  `density::spirv::tests` (`spirv-as` / `spirv-val --target-env vulkan1.3`).
- **`tests.rs`** — `min_max_match_java_math_on_nan_zero_infinity_edges` pins 18
  Java-oracle triples through the mirror, scalar and bulk paths and sweeps the
  full 14×14 matrix against an independent Java-spec reference;
  `unary_min_max_match_java_math_on_nan_zero_infinity_edges` does the same for
  the constant-folded unary form. The older
  `scalar_shortcuts_and_bulk_arithmetic_keep_distinct_results` assertion that
  bulk `min(+0, -0)` is `+0` was corrected to `-0` (it pinned the deviation).

## Evidence

- **CPU, Java 26** (`openjdk 26.0.2`, `javac 26.0.2`), driver
  `density_minmax_audit`, 2 × 14 × 14 = 392 pairs:
  **mirror 0/392, scalar 0/392, bulk 0/392**.
- **GPU, RADV hardware** — `AMD Radeon Graphics (RADV REMBRANDT)`,
  `IntegratedGpu`, Vulkan, RADV, Mesa 26.2.1-arch3.1, wgpu/naga 30.0.1,
  driver `wgpu_minmax_probe`, 8,388 pairs (196 edge + 8,192 random,
  subnormal-heavy): **`java_min_f` 0/8,388, `java_max_f` 0/8,388**, Rust
  scalar+bulk **0/16,776**.
- **SPIR-V** — assembled and validated, **not executed**: no Vulkan compute
  harness runs the emitter's SPIR-V yet. Marked INFERRED, not VERIFIED.
- Regression tests pass in a clean worktree at the patch base:
  `cargo test -p horizon-core -p horizon-world` — horizon-core **138 passed,
  3 ignored**, horizon-world **339 passed, 2 ignored**, all integration and doc
  tests green. `cargo build -p horizon-core -p horizon-world` is
  **warning-free**.

## `pr_ready` (run on the patch, not the whole branch)

Run in a clean worktree at `35c692d0a3` with only this patch applied:

```text
**pr_ready** (`tools/pr_ready.py --quick --base 35c692d0a3` on 1chael, against 35c692d0a3 at 35c692d0a, 1 min 50 s)

| Check | Result |
| --- | --- |
| Scope | ✅ 4 files, +399 −82 |
| Cargo.lock | ✅ unchanged |
| Public tree | ✅ |
| Python tests | ✅ 634 passed (1 min 3 s) |
| rustfmt | ✅ (13 s) |
| Rust | ⚠️ 1.97.1 is older than CI's stable (1.100): clippy may flag lints CI doesn't, update with `rustup update` |
| clippy | ❌ failed; likely the old Rust above (20 s) |
| tests: horizon-core | ✅ 146 passed (13 s) |
| doc tests | ✅ 0 passed |
| content root tests | ➖ content root untouched |
| tokens.css up to date | ➖ theme untouched |
| launcher rustfmt | ➖ launcher untouched |
| launcher clippy | ➖ launcher untouched |
| launcher tests | ➖ launcher untouched |
| Parity | ➖ not run (--quick): CI's parity job picks the affected harnesses |
| Label | player-facing: `feature` if players get something new, no label for a fix (`release-now` if urgent) |
```

The clippy failure is **not from this patch**. Local Rust 1.97.1 flags a
pre-existing `manual_range_contains` in
`crates/horizon-world/src/worldgen/aquifer/noise_based.rs:476`, a file this
patch does not touch; the same `cargo clippy -p horizon-world --lib -- -D
warnings` fails on the unmodified tree too. CI uses Rust 1.100. The default
build is warning-free.

## Parity harness coverage

`python3 tools/parity.py --changed-files <the four files> --list` selects
**398 of 400** harnesses, because `horizon-core` is the bottom crate every probe
links. The direct density/noise harnesses are `density`, `noise`,
`structure_density`, `worldgen`, `worldgen_random` and `datapack_worldgen`;
the other ~390 are transitive. The two not selected are `lan_integration`
(named-only) and one other named-only suite.

The harnesses could not run in this checkout: `.local/minecraft/26.3` is
absent (so there is no Java oracle), and the checkout is on an NTFS3 mount,
which rejects the runner's shim symlink
(`.local/parity-runner/shim/java: Invalid argument`). CI's parity job runs
them.

## How to apply and verify

The patch is `docs/review-drafts/minmax-pr/minmax-java-exact.patch`, generated
with `git diff 35c692d0a3 <patched tree>`. It applies with no fuzz:

```sh
git archive 35c692d0a3 | tar -x -C /tmp/minmax-base
cd /tmp/minmax-base
patch -p1 < .../minmax-java-exact.patch
cargo test -p horizon-core --lib min_max
```

## Base and dependency

The patch is based on **`35c692d0a3`** (Phase 55), the fifth commit of the
local GPU-density stack on top of `origin/main`. It is not a patch against
`main` on its own: `program.rs` and `spirv.rs` are introduced earlier in that
stack, so this is one reviewable slice of the stacked work, not a main-only
change. The earlier part of the stack is published through fork PR #19144
(code) and #19148 (docs); #19146 tracks the rung-2 port. Phases 55-60 are
local only, not pushed.

## Exclusions (deliberately not in this patch)

The 481-line patch is the production fix plus its regression tests only. It
leaves out, to stay under the ~500-line guidance and to keep the PR one
change:

- `crates/horizon-core/examples/density_minmax_audit.rs` (the CPU audit driver);
- `crates/horizon-client/examples/wgpu_minmax_probe.rs` (the GPU probe);
- the `horizon-client-lib/Cargo.toml` example registrations;
- the `docs/gpu-noise-parity-progress.md` phase log and the Phase 57/58
  corrections;
- the Phase 59 compare-node changes (`clamp`, `sign`, half/quarter-negative,
  `squeeze`, `blend`), except the unary `min`/`max` fix above. Those are a
  separate PR.

## Scope

Nothing here enables GPU worldgen. The patch makes the `min`/`max` rung match
Java `Math.min`/`Math.max` bit-for-bit in the mirror, both production paths,
the WGSL emitter and the SPIR-V emitter. The remaining subnormal boundary in
other nodes (`clamp_value`'s float compare, the spline early-outs, `Sign`) is
**OPEN** and recorded in the progress log; `min`/`max` are immune because their
comparison is integer-only.

🤖 Generated with [OpenCode](https://opencode.ai)
