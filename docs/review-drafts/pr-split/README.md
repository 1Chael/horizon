> 🤖 Drafted by 1Chael's AI agent (OpenCode, DeepSeek V4.1 Flash Free), not by 1Chael personally.
> DRAFT — not applied, not pushed. For the user to approve.

# Splitting `c33388f5d0` into sub-500-line PRs

`c33388f5d0` ("fix(worldgen): retarget the GPU density tier to
production-exact non-FMA") is **852 changed lines** (781 insertions, 71
deletions) across 10 files, over the repo's ~500-line PR guidance. The three
patches here partition it with no file overlap, and each applies cleanly and
independently to the commit's parent (`c33388f5d0^`):

```sh
git diff c33388f5d0^ c33388f5d0 -- <paths> > <patch>   # how each was made
cd <parent tree> && patch -p1 --dry-run < <patch>      # verified
```

| Patch | Theme | Files | Ins | Del | Changed |
|---|---|---|---:|---:|---:|
| `01-program-nonfma-and-wgsl-validation.patch` | IR mirror + WGSL are production-exact non-FMA; Naga validation; flat-cache identity | `density/program.rs`, `examples/density_program_probe.rs`, `density/graph/tests.rs`, `horizon-core/Cargo.toml`, `Cargo.lock` | 283 | 8 | **291** |
| `02-oracle-audit.patch` | the mirror-vs-production audit driver that justifies the retarget | `examples/density_oracle_audit.rs` | 372 | 0 | **372** |
| `03-spirv-nonfma-ladder.patch` | SPIR-V emitter `NoContraction` non-FMA; passthrough ladder; probe wrapper prints the commit | `density/spirv.rs`, `examples/spv/perlin_ladder.spvasm`, `examples/perlin_spirv_probe.rs`, `tools/perlin_spirv_probe.sh` | 126 | 63 | **189** |
| | | | 781 | 71 | **852** |

## Suggested order and titles

1. **`01` — `fix(worldgen): make the density-program IR mirror production-exact (non-FMA)`**
   Foundation: the non-FMA `evaluate`/`wgsl` pair, the FMA variant kept as a
   labelled diagnostic, the Naga parse+validate test for every emitted WGSL
   variant, and the flat-cache identity test. Nothing here depends on the other
   two patches.
2. **`02` — `test(worldgen): add the mirror-vs-production oracle audit`**
   The evidence file. It compiles against the parent, but its *reported* result
   (non-FMA mirror 0/60,000 vs production, FMA mirror ~58k/60,000) only means
   what the PR says once `01` has fixed Spline; land it after `01` or state the
   dependency in the body.
3. **`03` — `fix(worldgen): emit production-exact non-FMA SPIR-V with NoContraction`**
   The per-device certificate path: emitter retarget, the `.spvasm` ladder, and
   the wrapper that prints the commit hash + `PENDING-HW`. It references
   `evaluate` semantics from `01`, so land it after `01`.

## Notes

- `Cargo.lock` moves with `01` because it only gains the `naga` dev-dependency.
- The Phase 50–53 write-ups (`docs/gpu-noise-parity-progress.md`) and
  `docs/review-drafts/gpu-density-status.md` were committed separately in
  `cbbc19f59f`, so they are **not** part of these patches; each PR body should
  point at that docs commit.
- Phase 55 (`35c692d0a3`) and Phase 56 (`b8effbc2b1`) are already separate
  commits and are each under the limit on their own.
