//! Phase 59: comparison-node audit on a subnormal-heavy edge matrix.
//!
//! The GPU emitters replaced every floating-point comparison in the compare
//! nodes with the monotone integer key (`float_key` / `zero_key`). Those nodes
//! are `clamp` (its `value < min` branch), `sign`, `half_negative`,
//! `quarter_negative`, `squeeze` and the lerp/blend endpoint branches
//! (`alpha == 0`, `alpha == 1`).
//!
//! This prints, for each case, the IR mirror (`DensityProgram::evaluate`, the
//! Rust definition the WGSL is generated from), the production scalar sampler
//! and the production bulk sampler (`sample_volume`). A separate Java 26 oracle
//! (`CompareOracle.java`, kept outside the tree) is the reference; the driver
//! script checks all four agree bit-for-bit.
//!
//! Run: `cargo run -q -p horizon-core --example density_compare_audit`

use horizon_core::density::program::{DensityProgram, PerlinSample, UnaryKind};
use horizon_core::density::{
    ConstantSampler, DensitySampler, DensityValue, LerpSampler, SamplerContext, UnaryOp,
    UnarySampler,
};
use horizon_core::noise::DensityVolume;
use std::sync::Arc;

/// Edge values as raw bits, so NaN payloads, signed zeros and subnormals are
/// exact. Deliberately subnormal-heavy: `+0`/`-0`, the smallest and largest
/// subnormals, the smallest normal, and values straddling `1.0`.
const EDGES: [u32; 24] = [
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x0000_0001, // smallest positive subnormal
    0x8000_0001, // smallest negative subnormal
    0x0000_0002, // second positive subnormal
    0x007f_ffff, // largest positive subnormal
    0x807f_ffff, // largest negative subnormal
    0x0080_0000, // smallest positive normal
    0x8080_0000, // smallest negative normal
    0x3f80_0000, // 1
    0xbf80_0000, // -1
    0x3f7f_ffff, // 1 - eps
    0x3f80_0001, // 1 + eps
    0x3f00_0000, // 0.5
    0xbf00_0000, // -0.5
    0x3f00_0001, // 0.5 + eps
    0x7f7f_ffff, // f32::MAX
    0xff7f_ffff, // -f32::MAX
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // canonical quiet NaN
    0x7fa0_0001, // signaling NaN with a payload
    0xffc0_1234, // negative quiet NaN with a payload
    0x484f_5249, // arbitrary finite value
];

const LERP_PAIRS: [(u32, u32); 13] = [
    (0x3f80_0000, 0x4000_0000), // 1, 2
    (0xbf80_0000, 0x3f80_0000), // -1, 1
    (0x0000_0000, 0x8000_0000), // +0, -0
    (0x7f7f_ffff, 0xff7f_ffff), // max, -max
    (0x0000_0001, 0x7f7f_ffff), // smallest subnormal, max
    (0x0000_0001, 0x3f80_0000), // smallest subnormal, 1
    (0x8000_0000, 0x0000_0001), // -0, smallest subnormal
    (0x3f80_0000, 0x0000_0001), // 1, smallest subnormal
    (0x7fc0_0000, 0x3f80_0000), // quiet NaN, 1
    (0x3f80_0000, 0x7fa0_0001), // 1, signaling NaN
    (0x0000_0000, 0x4000_0000), // +0, 2: a subnormal alpha leaves a subnormal product
    (0x0000_0001, 0x8000_0001), // min-subnormal, -min-subnormal
    (0x007f_ffff, 0x807f_ffff), // max-subnormal, -max-subnormal
];

fn main() {
    let volume = DensityVolume::new([1, 1, 1], [0, 0, 0], [1, 1, 1]).unwrap();
    println!("# unary,kind,input_bits,mirror_bits,scalar_bits,bulk_bits");
    for (name, operation, mirror) in [
        (
            "clamp_m1_1",
            UnaryOp::Clamp {
                min: -1.0,
                max: 1.0,
            },
            DensityProgram::Clamp {
                input: Box::new(DensityProgram::Constant(0.0)),
                min: -1.0,
                max: 1.0,
            },
        ),
        (
            "clamp_0_1",
            UnaryOp::Clamp { min: 0.0, max: 1.0 },
            DensityProgram::Clamp {
                input: Box::new(DensityProgram::Constant(0.0)),
                min: 0.0,
                max: 1.0,
            },
        ),
        (
            "sign",
            UnaryOp::Sign,
            DensityProgram::Unary {
                kind: UnaryKind::Sign,
                input: Box::new(DensityProgram::Constant(0.0)),
            },
        ),
        (
            "half_negative",
            UnaryOp::LeakyRelu(0.5),
            DensityProgram::Unary {
                kind: UnaryKind::HalfNegative,
                input: Box::new(DensityProgram::Constant(0.0)),
            },
        ),
        (
            "quarter_negative",
            UnaryOp::LeakyRelu(0.25),
            DensityProgram::Unary {
                kind: UnaryKind::QuarterNegative,
                input: Box::new(DensityProgram::Constant(0.0)),
            },
        ),
        (
            "squeeze",
            UnaryOp::Squeeze,
            DensityProgram::Unary {
                kind: UnaryKind::Squeeze,
                input: Box::new(DensityProgram::Constant(0.0)),
            },
        ),
    ] {
        for &input_bits in &EDGES {
            let input = f32::from_bits(input_bits);
            let mirror_program = match mirror {
                DensityProgram::Clamp { min, max, .. } => DensityProgram::Clamp {
                    input: Box::new(DensityProgram::Constant(input)),
                    min,
                    max,
                },
                DensityProgram::Unary { kind, .. } => DensityProgram::Unary {
                    kind,
                    input: Box::new(DensityProgram::Constant(input)),
                },
                _ => unreachable!("only clamp and unary mirrors are audited"),
            };
            let mirror = mirror_program.evaluate(PerlinSample::default());
            let sampler = UnarySampler {
                input: Arc::new(ConstantSampler(input)),
                operation,
            };
            let scalar = sampler
                .sample_value(&mut SamplerContext::default(), [0, 0, 0])
                .unwrap();
            let mut buffer = [0f32; 1];
            sampler
                .sample_volume(&mut SamplerContext::default(), &mut buffer, volume)
                .unwrap();
            println!(
                "unary,{name},{input_bits:08x},{:08x},{:08x},{:08x}",
                mirror.to_bits(),
                scalar.to_bits(),
                buffer[0].to_bits()
            );
        }
    }

    println!("# lerp,alpha_bits,first_bits,second_bits,mirror_bits,scalar_bits,bulk_bits");
    for &(first_bits, second_bits) in &LERP_PAIRS {
        let first = f32::from_bits(first_bits);
        let second = f32::from_bits(second_bits);
        for &alpha_bits in &EDGES {
            let alpha = f32::from_bits(alpha_bits);
            let mirror = DensityProgram::Lerp {
                alpha: Box::new(DensityProgram::Constant(alpha)),
                first: Box::new(DensityProgram::Constant(first)),
                second: Box::new(DensityProgram::Constant(second)),
            }
            .evaluate(PerlinSample::default());
            let sampler = LerpSampler {
                alpha: Arc::new(ConstantSampler(alpha)),
                first: DensityValue::Constant(first),
                second: DensityValue::Constant(second),
            };
            let scalar = sampler
                .sample_value(&mut SamplerContext::default(), [0, 0, 0])
                .unwrap();
            let mut buffer = [0f32; 1];
            sampler
                .sample_volume(&mut SamplerContext::default(), &mut buffer, volume)
                .unwrap();
            println!(
                "lerp,{alpha_bits:08x},{first_bits:08x},{second_bits:08x},{:08x},{:08x},{:08x}",
                mirror.to_bits(),
                scalar.to_bits(),
                buffer[0].to_bits()
            );
        }
    }
}
