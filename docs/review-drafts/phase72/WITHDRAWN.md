# Phase-72 patch WITHDRAWN (Phase 74)

`scalar-muldiv-zero-shortcircuit.patch` is **withdrawn**. Vanilla 26.3
`net.minecraft.world.level.levelgen.densityfunction.op.BinaryFunction$MulSampler
.sampleValue` and `DivSampler.sampleValue` **themselves** short-circuit
`left == 0.0f -> +0.0f` and skip `right`; bulk `sampleVolume` does not. 
production scalar `BinaryOp::Multiply | BinaryOp::Divide if left == 0.0 -> +0`
== vanilla scalar; production bulk `apply_bulk` == vanilla bulk; scalar !=
bulk. Removing the scalar short-circuit would deviate from vanilla, not match
Java arithmetic. (My Phase-72 `0*x` comparison used plain Java, not the actual
vanilla class.) Not applied. `Math.min`/`Math.max` exact both. 26.3 has no
`DensityFunctions$Ap2`; see `BinaryFunction$*`. 
