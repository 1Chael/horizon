> **Title:** `fix(worldgen): make density min/max Java-exact (Math.min/Math.max, Ap2.fillArray)`

**Production-only patch, `crates/horizon-core/src/density/arithmetic.rs` + one
corrected test; <200 lines; no new GPU file; no new IR node; no WGSL.** merge
base `eaa7da4fb1e1c580ed618bc7cfd1758858c0b878`. Apply `patch -p1 <
docs/review-drafts/phase66/minmax-java-exact-resliced.patch` (`git apply`).
`patch --dry-run` + `git apply --check` verified on a clean worktree at merge
base; `tools/pr_ready.py --quick`. **Not posted.**

`java_min`/`java_max` previously canonicalized any NaN to `f32::NAN`. They now
match **Java 26 / JLS 15.20.1**: **a-NaN wins; otherwise ordered compare
returns b (b-NaN propagated with original payload); `Math.min(+0,-0)=-0`,
`Math.max(+0,-0)=+0`.** `UnaryOp::Minimum/Maximum`, `BinaryOp::Minimum{
right_min}/Maximum{right_max}`, **scalar AND `apply_bulk`**, use vanilla
`fillArray` semantics; `BinarySampler::sample_value` scalar early-out `<`/`>`.
This matches **`java.lang.Math#min`, `java.lang.Math#max`, `Math.min(float,
float)` / `Math.max(float,float)`, and `DensityFunctions$Ap2.fillArray`.**
`density_minmax_audit` + `density_compare_audit` vs **Java 26.0.2** → **0/...**;
`density::arithmetic::bulk_tests::java_min_max_match_java_26_triples`
(hard-coded Java-26 triples). `scalar_shortcuts_and_bulk_arithmetic_keep_
distinct_results` corrected (bulk `min(+0,-0)` `+0`→`-0`).

`cargo test -p horizon-core -p horizon-world` passes; `pr_ready --quick`
(clippy blocked only by pre-existing `manual_range_contains` + old Rust 1.97.1).
**Covered harnesses:** `tools/parity.py --changed-files … --list` **398/400**;
CI parity job. **Nothing enables GPU worldgen.** NaN payload not JLS-specified;
counted separately. Supersedes Phase-61 481-line draft.

🤖 Drafted by 1Chael's AI agent (OpenCode), not by 1Chael personally.
🤖 Generated with [OpenCode](https://opencode.ai)
