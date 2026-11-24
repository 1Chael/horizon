//! Phase 56: min/max NaN, +0/-0 and infinity edges.
//!
//! Vanilla's `TwoArgumentSimpleFunction` (the `min`/`max` density functions)
//! uses `Math.min`/`Math.max` in both `compute` and `fillArray`, after a
//! `left < right_min` / `left > right_max` early-out that only fires when
//! `left` is strictly beyond the right operand's bound. For every input that
//! early-out is equivalent to `Math.min`/`Math.max`, so vanilla == Java
//! semantics.
//!
//! This prints, for an edge matrix, the IR mirror (`binary_value`) and the two
//! Rust production paths (`BinarySampler::sample_value` and `sample_volume`).
//! A separate Java oracle (`Math.min`/`Math.max`) is the reference; the driver
//! script compares them.
//!
//! Run: `cargo run -q -p horizon-core --example density_minmax_audit`

use horizon_core::density::program::{BinaryKind, DensityProgram, PerlinSample};
use horizon_core::density::{
    BinaryOp, BinarySampler, ConstantSampler, DensitySampler, SamplerContext,
};
use horizon_core::noise::DensityVolume;
use std::sync::Arc;

/// Edge values as raw bits, so NaN payloads and signed zeros are exact.
const EDGES: [u32; 14] = [
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x3f80_0000, // 1
    0xbf80_0000, // -1
    0x0000_0001, // smallest subnormal
    0x8000_0001, // -smallest subnormal
    0x7f7f_ffff, // f32::MAX
    0xff7f_ffff, // -f32::MAX
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // canonical quiet NaN
    0x7fa0_0001, // signaling NaN with a payload
    0xffc0_1234, // negative quiet NaN with a payload
    0x3f00_0000, // 0.5
];

fn main() {
    let volume = DensityVolume::new([1, 1, 1], [0, 0, 0], [1, 1, 1]).unwrap();
    println!("kind,left_bits,right_bits,mirror_bits,scalar_bits,bulk_bits");
    for (kind_name, kind) in [("min", BinaryKind::Minimum), ("max", BinaryKind::Maximum)] {
        for &left_bits in &EDGES {
            for &right_bits in &EDGES {
                let left = f32::from_bits(left_bits);
                let right = f32::from_bits(right_bits);

                // IR mirror: no bound early-out, Java min/max.
                let mirror = DensityProgram::Binary {
                    kind,
                    left: Box::new(DensityProgram::Constant(left)),
                    right: Box::new(DensityProgram::Constant(right)),
                }
                .evaluate(PerlinSample::default());

                // Production scalar and bulk: the bound early-out plus
                // java_min/java_max. A constant right operand makes the baked
                // `right_min`/`right_max` equal to `right`, so the early-out is
                // live and must still equal Java `Math.min`/`Math.max`.
                let operation = match kind {
                    BinaryKind::Minimum => BinaryOp::Minimum { right_min: right },
                    BinaryKind::Maximum => BinaryOp::Maximum { right_max: right },
                    _ => unreachable!("only min/max are audited"),
                };
                let scalar_sampler = BinarySampler {
                    left: Arc::new(ConstantSampler(left)),
                    right: Arc::new(ConstantSampler(right)),
                    operation,
                };
                let scalar = scalar_sampler
                    .sample_value(&mut SamplerContext::default(), [0, 0, 0])
                    .unwrap();

                let mut buffer = [0f32; 1];
                scalar_sampler
                    .sample_volume(&mut SamplerContext::default(), &mut buffer, volume)
                    .unwrap();
                let bulk = buffer[0];

                println!(
                    "{kind_name},{left_bits:08x},{right_bits:08x},{:08x},{:08x},{:08x}",
                    mirror.to_bits(),
                    scalar.to_bits(),
                    bulk.to_bits()
                );
            }
        }
    }
}
