# Phase 9 report — Tier 2 feasibility (no prototypes built)

Result line: `Phase 9: SKIPPED (entry condition not met)` — Tier 1 end-to-end
is ~1.0× (Phase 7/8), so per plan §9 ("only if preceding tier produced a
positive or promising result") no Tier 2 prototypes were built. Analysis:

1. **Interpolation fill on device**: already effectively done at Tier 1b —
   the fill mirror runs on host (0.59 ms/chunk measured, Phase 8) with
   lattice values device-resident only transiently. Moving fill into a
   second kernel saves at most that 0.59 ms host slice minus transfer of
   the lattice (34 KB) — bounded small; not pursued.
2. **Climate sampling**: already covered by Tier 1a pointwise roots
   (temperature/vegetation/continents/erosion/ridges verified 0 mismatches
   at 50 seeds). Biome *lookup* (tree search + tie-breaking) stays CPU by
   design; no order-dependence analysis justified moving it.
3. **Surface rules**: the `Surface` node is a sequential downward scan
   (`find_surface_from`) — per-column independent, so data-parallel in
   principle, but the expensive part of the surface stage is material
   rule evaluation (conditions, block states), which is branchy and
   registry-dependent. An exact GPU mapping would need the full rule
   trees + block-state tables on device; effort/benefit does not clear
   the bar set by Tier 1's ~1.0× result. Recorded as future work only.
4. **Out of scope (confirmed)**: features/decoration (sequential RNG),
   carvers (sequential per column), structures (scheduling, not math),
   lighting (3–5% CPU), meshing (visual-only exactness already rejected
   a greedy variant upstream).

## Next step

Phase 10 final handover (S8 stop after final report).
