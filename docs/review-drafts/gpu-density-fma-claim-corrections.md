> 🤖 Drafted by 1Chael's AI agent (OpenCode, DeepSeek V4.1 Flash Free), not by 1Chael personally.
> DRAFT — not posted. For the user to approve before it goes anywhere.

# Retracting the explicit-FMA bit-exactness claims (for #19144 / #19146)

Phase 57 of the GPU density hardening pass. This is documentation-only: no code,
no test, no probe changed. It corrects an older contract that the current docs
still imply, and it is the text I would put in the PR body (or a comment on
#19144) once you approve it.

## The problem

Phase 8 locked this contract for the R1–R6 `DensityProgram` ladder:

> use explicit FMA: the CPU reference uses `f32::mul_add` and WGSL uses `fma()`
> … the ladder was bit-exact for 60,000 samples [llvmpipe] … maximum absolute
> error `2.3841858e-7` [RADV] … bit-exact [radeonsi]

Every later summary repeated "bit-exact on llvmpipe/radeonsi GL, `<= 2.4e-7` on
RADV" as if it described parity with the game.

Phase 50 measured what production actually does: `add_to_volume` /
`sample_volume` are **strict non-FMA**. So the Phase 8 oracle (a `f32::mul_add`
CPU reference) is not the production oracle. Against production, the non-FMA
mirror is 0/60,000 on the audited arithmetic nodes; the explicit-FMA mirror is
not. The `2.4e-7` figure therefore belongs to a diagnostic pairing and must not
be quoted as a production bound.

The production oracle used from Phase 50 on is:

- CPU: `DensityProgram::evaluate` (non-FMA, vanilla operation order).
- GPU: the `NoContraction` SPIR-V emitter, or the non-FMA WGSL ladder.
- Reference: the production `DensitySampler` (`add_to_volume`,
  `sample_volume`).

## What changed in the docs

`docs/gpu-noise-parity.md`:

1. New "Contract status (Phase 57)" section before the old FMA section, stating
   the explicit-FMA contract is superseded and every "bit-exact" / `2.4e-7`
   figure below is oracle-scoped.
2. The "Locked density-program arithmetic contract" paragraph gains a
   correction note: figures are relative to `f32::mul_add`/`fma()`, not
   production.
3. The "Density-program IR ladder" section gains the same note, and its table
   column is renamed "Mismatches vs explicit-FMA CPU reference".
4. The coverage table rows for R1–R6 are labelled "(oracle: `f32::mul_add`)"
   and "not production parity".
5. The summary paragraph now says "against the explicit-FMA oracle … do not
   certify production parity and the `2.4e-7` bound must not be quoted for
   production".

`docs/gpu-noise-parity-progress.md`: Phase 57 appends a correction register
(eight entries, quoted statement + location + corrected wording). Two older
entries already carried the caveat (Phase 24 and Phase 20.4) and are left as
written.

## What is unchanged

- The measured numbers themselves are real for the FMA oracle: llvmpipe and
  radeonsi GL 0/60,000, RADV `2.3841858e-7`. They are not retracted as
  observations, only re-scoped.
- The production-exact tier's own results (Phase 50–56) stand: non-FMA mirror
  == production on the audited nodes, and the Phase 56 `min`/`max` rung is
  0/392 vs Java 26 and 0/8,388 on RADV hardware.
- Nothing enables GPU worldgen; there is still no `gpu-worldgen` feature and no
  activation command.

## Suggested PR-body paragraph

> The docs previously described the R1–R6 ladder as "bit-exact" with a
> `<= 2.4e-7` hardware bound. That was measured against an explicit-FMA CPU
> reference (`f32::mul_add` ↔ WGSL `fma()`). Production world generation is
> strict non-FMA (Phase 50), so those figures are oracle-scoped and are now
> labelled as such; the production oracle is the non-FMA `DensityProgram`
> evaluator against `add_to_volume`/`sample_volume`. No measured value was
> retracted, only its scope corrected.
