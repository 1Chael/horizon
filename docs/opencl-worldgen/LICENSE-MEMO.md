# Licence memo (not legal advice) — worldgen-ocl crate licence

Status: **for the user/maintainers to decide** (plan Phase 10: flag, do not decide silently).

## Facts (MEASURED from `cargo metadata`, 2026-12-15)

| Component | Licence |
|---|---|
| worldgen-ocl + ocl-cert (current setting) | LGPL-3.0-or-later |
| libloading 0.8.9 | ISC |
| serde 1.0.230 / serde_json 1.0.157 | MIT OR Apache-2.0 |
| dhat 0.3.3 (dev-only, leak probe) | MIT OR Apache-2.0 |

Host projects: Horizon is LGPL-3.0-or-later (pre-move code MIT);
Sunrise is PolyForm Shield + Additional Terms, and its contribution
rules accept only permissive licences (MIT/BSD/ISC/zlib/Apache-2.0/
Unlicense/CC0) — LGPL code is off-limits there even to read
(CONTRIBUTING, verified Phase 1 of the landscape report).

## Options

- **LGPL-3.0-or-later (current)**: matches Horizon today; would bar
  Sunrise-side adoption under its permissive-only rule without a
  relicensing decision by the crate authors (us).
- **MIT OR Apache-2.0 (recommended)**: compatible with both hosts'
  inbound rules as far as dependencies are concerned (all deps are
  permissive); lets either project vendor/link the crate. Kernels
  reimplement node semantics from the host's Rust code — the *formulas*
  are the host's, the OpenCL C text is ours; a permissive crate licence
  does not grant rights in host code, which remains under host terms
  when the adapter patches are applied in-tree.

Recommendation: **MIT OR Apache-2.0** for `worldgen-ocl`/`ocl-cert`,
decision recorded by the user before any upstreaming. No change made
yet (crate manifests still say LGPL-3.0-or-later).

## Decision (2026-12-15, user via chat assistant): MIT

Applied: `license = "MIT"` in both crate manifests + top-level `LICENSE`.
Dependencies remain permissive (ISC/MIT/Apache-2.0, dev-only dhat MIT|Apache).

### Per-file provenance vs Horizon's licence change (MIT -> LGPL-3.0-or-later, 2026-11-15, commit fb1135c6020)

Mirrored production logic in worldgen-ocl (semantics reimplemented from
reading the host code; no code copied verbatim):

| worldgen-ocl file | Mirrors | Host file oldest commit | Predates change? |
|---|---|---|---|
| `src/leaves.rs` (Perlin sample, reduction) | `noise/perlin.rs`, `noise/mod.rs` | 2026-10-06 (cb19660fbe5) | yes (MIT era) |
| `src/graph.rs` fill mirror | `density/interpolation.rs` | 2026-10-18 (fde95ff20e3) | yes (MIT era) |
| `src/graph.rs` spline/Java-semantics | `density/spline.rs`, `density/arithmetic.rs`, `rounding.rs` | 2026-10-06 / 2026-10-13 | yes (MIT era) |
| `kernels/leaves.cl`, `kernels/jsem.cl` | same as above (OpenCL C renderings) | as above | yes (MIT era) |

Ambiguity recorded (per instructions, continue): host files also received
post-change edits before 2026-12-15 (e.g. bulk `add_volume` lane code,
2026-10-22 — still pre-change; fill comments may be later). The mirrored
*logic* (formulas/operation order) predates the change in all cases above;
individual lines written after 2026-11-15 in host files were not separately
audited line-by-line. This memo is not legal advice; Horizon's own licence
terms govern the host patches, which stay under Horizon's licence.
