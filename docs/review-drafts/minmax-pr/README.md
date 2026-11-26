> 🤖 Drafted by 1Chael's AI agent (OpenCode, DeepSeek V4.1 Flash Free), not by 1Chael personally.
> DRAFT — not applied, not pushed. For the user to approve.

# `minmax-pr/`

One reviewable slice of the GPU-density stack: the density `min`/`max` nodes
become bit-exact with Java `Math.min`/`Math.max`.

- `PR.md` — the pull-request body to post after approval.
- `minmax-java-exact.patch` — the change itself, **481 changed lines**
  (399 insertions, 82 deletions) across four files.

## Base

The patch is generated against **`35c692d0a3`** (Phase 55 of
`docs/gpu-noise-parity-progress.md`), the fifth commit of the local
`wip/gpu-density-exact-tier` stack on top of `origin/main`. It is **not** a
main-only patch: `program.rs` and `spirv.rs` are introduced earlier in the
stack. The earlier part of the stack is published through fork PR #19144
(code) and #19148 (docs); Phases 55-60 are local only, not pushed. Apply the
patch to a tree that already contains that stack:

```sh
git archive 35c692d0a3 | tar -x -C /tmp/minmax-base
cd /tmp/minmax-base
patch -p1 < .../minmax-pr/minmax-java-exact.patch
cargo test -p horizon-core --lib min_max
```

The patch was dry-run against a fresh `git archive` of `35c692d0a3` and
applies with no fuzz, then `cargo test -p horizon-core --lib min_max` passes
2/2 in the patched copy.

## What it contains

| File | Ins | Del | Changed |
|---|---:|---:|---:|
| `crates/horizon-core/src/density/arithmetic.rs` | 45 | 30 | 75 |
| `crates/horizon-core/src/density/program.rs` | 19 | 11 | 30 |
| `crates/horizon-core/src/density/spirv.rs` | 36 | 40 | 76 |
| `crates/horizon-core/src/density/tests.rs` | 299 | 1 | 300 |
| **Total** | **399** | **82** | **481** |

It is the production fix plus its regression tests. Deliberately excluded, to
keep the PR under ~500 lines and to one change:

- `crates/horizon-core/examples/density_minmax_audit.rs` (CPU audit driver);
- `crates/horizon-client/examples/wgpu_minmax_probe.rs` (GPU probe);
- the `horizon-client-lib/Cargo.toml` example registrations;
- the `docs/gpu-noise-parity-progress.md` phase log and the Phase 57/58
  corrections;
- the Phase 59 compare-node changes (`clamp`, `sign`, half/quarter-negative,
  `squeeze`, `blend`), except the unary `min`/`max` fix.

## Evidence summary

- Java 26 oracle, `density_minmax_audit`, 392 pairs: mirror **0/392**, scalar
  **0/392**, bulk **0/392**.
- RADV hardware, `wgpu_minmax_probe`, 8,388 pairs: `java_min_f` **0/8,388**,
  `java_max_f` **0/8,388**, Rust scalar+bulk **0/16,776**.
- SPIR-V assembled and validated with `spirv-as`/`spirv-val`, **not executed**
  (INFERRED, not VERIFIED).
- `cargo test -p horizon-core -p horizon-world` passes in the patched copy;
  the default build is warning-free.

See `PR.md` for the full vanilla reference, the `pr_ready` block, the local
clippy limitation and the harness-coverage note.
