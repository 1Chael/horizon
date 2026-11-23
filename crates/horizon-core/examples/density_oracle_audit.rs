//! Phase 50 oracle audit: compare the density-program CPU mirror against the
//! ACTUAL production samplers (not a reimplementation), bit-for-bit, over a
//! 60,000-voxel grid.
//!
//! The production reference for a GPU density tier is the *volume* path
//! (`PerlinNoise::add_to_volume` and each sampler's `sample_volume`), because
//! that is what fills chunk density. The scalar `get3` path is reported too,
//! because production's scalar and bulk Perlin use different association
//! orders and are not themselves bit-identical.
//!
//! Run: `cargo run -p horizon-core --example density_oracle_audit`

use horizon_core::density::program::{
    BinaryKind, DensityProgram, PerlinProgram, PerlinSample, UnaryKind,
};
use horizon_core::density::{
    ConstantSampler, CubicSpline, DensitySampler, DensityValue, LerpSampler, SampleError,
    SamplerContext, SplinePoint, SplineSampler, UnaryOp, UnarySampler,
};
use horizon_core::noise::{DensityVolume, PerlinNoise, wrap};
use horizon_core::random::LegacyRandom;
use std::sync::Arc;

const SIZES: [i32; 3] = [40, 30, 50]; // 40 * 30 * 50 = 60,000

/// A bound input that replays a precomputed per-voxel buffer. It lets the real
/// production arithmetic samplers run over exactly the inputs the mirror sees,
/// isolating the node under test from its input.
#[derive(Debug)]
struct GridInput {
    values: Vec<f32>,
    volume: DensityVolume,
}
impl DensitySampler for GridInput {
    fn sample_value(
        &self,
        _context: &mut SamplerContext,
        position: [i32; 3],
    ) -> Result<f32, SampleError> {
        let index = self
            .volume
            .index_of_block(position)
            .ok_or(SampleError::ExactBufferSizeRequired)?;
        Ok(self.values[index])
    }
    fn sample_volume(
        &self,
        _context: &mut SamplerContext,
        buffer: &mut [f32],
        volume: DensityVolume,
    ) -> Result<(), SampleError> {
        if volume.size() != self.values.len() || buffer.len() < self.values.len() {
            return Err(SampleError::ExactBufferSizeRequired);
        }
        buffer[..self.values.len()].copy_from_slice(&self.values);
        Ok(())
    }
}

fn mismatches(a: &[f32], b: &[f32]) -> usize {
    a.iter()
        .zip(b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count()
}

fn main() {
    let volume = DensityVolume::new(SIZES, [0, 0, 0], [1, 1, 1]).unwrap();
    let n = volume.size();
    assert_eq!(n, 60_000);

    let mut random = LegacyRandom::new(0x5eed_1234);
    let noise = PerlinNoise::new(&mut random);
    let program = PerlinProgram::from_permutation(noise.table().permutations());
    let offsets = *noise.table().offsets();

    // Narrow each grid voxel exactly as production add_volume does.
    let mut samples = Vec::with_capacity(n);
    let mut coords = Vec::with_capacity(n);
    for z in 0..SIZES[2] {
        for x in 0..SIZES[0] {
            for y in 0..SIZES[1] {
                let coord = [x as f64, y as f64, z as f64];
                let mut cell = [0i32; 3];
                let mut off = [0f32; 3];
                for axis in 0..3 {
                    let shifted = wrap(coord[axis]) + offsets[axis];
                    let c = shifted.floor() as i32;
                    cell[axis] = c;
                    off[axis] = (shifted - f64::from(c)) as f32;
                }
                samples.push(PerlinSample {
                    cell,
                    offset: off,
                    fade_y: off[1],
                });
                coords.push(coord);
            }
        }
    }

    // Production references.
    let mut prod_volume = vec![0f32; n];
    noise
        .add_to_volume(&mut prod_volume, volume, 1.0, 1.0, 1.0)
        .unwrap();
    let prod_scalar: Vec<f32> = coords
        .iter()
        .map(|c| noise.get3(c[0], c[1], c[2]))
        .collect();

    // Mirror references.
    let leaf = DensityProgram::Perlin(program.clone());
    let mirror_plain: Vec<f32> = samples.iter().map(|s| leaf.evaluate(*s)).collect();
    let mirror_fma: Vec<f32> = samples.iter().map(|s| leaf.evaluate_fma(*s)).collect();

    println!("== Phase 50 oracle audit (production = volume/bulk path) ==");
    println!("voxels: {n}; seed 0x5eed_1234; grid {SIZES:?}");
    println!();
    println!("-- Perlin leaf --");
    println!(
        "production add_volume vs production get3 : {}/{} mismatch",
        mismatches(&prod_volume, &prod_scalar),
        n
    );
    println!(
        "mirror evaluate     vs add_volume        : {}/{} mismatch",
        mismatches(&mirror_plain, &prod_volume),
        n
    );
    println!(
        "mirror evaluate_fma vs add_volume        : {}/{} mismatch",
        mismatches(&mirror_fma, &prod_volume),
        n
    );
    println!(
        "mirror evaluate     vs get3              : {}/{} mismatch",
        mismatches(&mirror_plain, &prod_scalar),
        n
    );
    println!(
        "mirror evaluate_fma vs get3              : {}/{} mismatch",
        mismatches(&mirror_fma, &prod_scalar),
        n
    );
    println!();

    // Arithmetic nodes: feed the production sampler the mirror's leaf values so
    // both sides see identical inputs and the node under test is isolated.
    let grid = || {
        Arc::new(GridInput {
            values: mirror_plain.clone(),
            volume,
        }) as Arc<dyn DensitySampler>
    };
    let leaf_prog = || DensityProgram::Perlin(program.clone());
    let constant = |v: f32| DensityProgram::Constant(v);

    let mut ctx = SamplerContext::default();
    let mut run_prod = |sampler: Arc<dyn DensitySampler>| -> Vec<f32> {
        let mut out = vec![0f32; n];
        sampler.sample_volume(&mut ctx, &mut out, volume).unwrap();
        out
    };
    let run_mirror = |p: &DensityProgram, fma: bool| -> Vec<f32> {
        samples
            .iter()
            .map(|s| {
                if fma {
                    p.evaluate_fma(*s)
                } else {
                    p.evaluate(*s)
                }
            })
            .collect()
    };

    // (name, mirror program, production sampler)
    let mut cases: Vec<(&str, DensityProgram, Arc<dyn DensitySampler>)> = Vec::new();

    // Lerp / Blend at interior and endpoint alphas.
    for (label, alpha) in [
        ("Lerp interior a=0.375", 0.375f32),
        ("Lerp alpha=0", 0.0),
        ("Lerp alpha=1", 1.0),
    ] {
        let mirror = DensityProgram::Lerp {
            alpha: Box::new(constant(alpha)),
            first: Box::new(leaf_prog()),
            second: Box::new(constant(-0.25)),
        };
        let prod = Arc::new(LerpSampler {
            alpha: Arc::new(ConstantSampler(alpha)),
            first: DensityValue::Sampler(grid()),
            second: DensityValue::Constant(-0.25),
        }) as Arc<dyn DensitySampler>;
        cases.push((label, mirror, prod));
    }

    // Spline: one segment wide enough that every leaf input is interior, so the
    // segment arithmetic (not endpoint extrapolation) is what is compared.
    {
        let mirror = DensityProgram::Spline {
            input: Box::new(leaf_prog()),
            x0: -4.0,
            x1: 4.0,
            y0: -0.75,
            y1: 0.875,
            d0: 0.125,
            d1: -0.25,
        };
        let spline = CubicSpline::multipoint(
            0,
            vec![
                SplinePoint {
                    location: -4.0,
                    value: CubicSpline::Constant(-0.75),
                    derivative: 0.125,
                },
                SplinePoint {
                    location: 4.0,
                    value: CubicSpline::Constant(0.875),
                    derivative: -0.25,
                },
            ],
        )
        .unwrap();
        let prod =
            Arc::new(SplineSampler::new(&spline, &[grid()]).unwrap()) as Arc<dyn DensitySampler>;
        cases.push(("Spline segment", mirror, prod));
    }

    // Add / Multiply with a constant right operand (production folds to unary).
    cases.push((
        "Add c=0.125",
        DensityProgram::Add(Box::new(leaf_prog()), Box::new(constant(0.125))),
        Arc::new(UnarySampler {
            input: grid(),
            operation: UnaryOp::Add(0.125),
        }),
    ));
    cases.push((
        "Multiply c=-0.5",
        DensityProgram::Multiply(Box::new(leaf_prog()), Box::new(constant(-0.5))),
        Arc::new(UnarySampler {
            input: grid(),
            operation: UnaryOp::Multiply(-0.5),
        }),
    ));

    // Divisor fold: raw divide vs production's multiply-by-reciprocal.
    cases.push((
        "Divide c=3 raw",
        DensityProgram::Binary {
            kind: BinaryKind::Divide,
            left: Box::new(leaf_prog()),
            right: Box::new(constant(3.0)),
        },
        Arc::new(UnarySampler {
            input: grid(),
            operation: UnaryOp::Multiply(1.0 / 3.0),
        }),
    ));
    cases.push((
        "Divide c=3 folded",
        DensityProgram::Multiply(Box::new(leaf_prog()), Box::new(constant(1.0 / 3.0))),
        Arc::new(UnarySampler {
            input: grid(),
            operation: UnaryOp::Multiply(1.0 / 3.0),
        }),
    ));

    // Min / Max against a constant bound (production bulk early-out semantics).
    cases.push((
        "Minimum c=0.1",
        DensityProgram::Binary {
            kind: BinaryKind::Minimum,
            left: Box::new(leaf_prog()),
            right: Box::new(constant(0.1)),
        },
        Arc::new(UnarySampler {
            input: grid(),
            operation: UnaryOp::Minimum(0.1),
        }),
    ));
    cases.push((
        "Maximum c=-0.1",
        DensityProgram::Binary {
            kind: BinaryKind::Maximum,
            left: Box::new(leaf_prog()),
            right: Box::new(constant(-0.1)),
        },
        Arc::new(UnarySampler {
            input: grid(),
            operation: UnaryOp::Maximum(-0.1),
        }),
    ));

    // Unary kinds.
    let unary_cases: &[(&str, UnaryKind, UnaryOp)] = &[
        ("Unary Abs", UnaryKind::Abs, UnaryOp::Abs),
        ("Unary Negate", UnaryKind::Negate, UnaryOp::Negate),
        ("Unary Square", UnaryKind::Square, UnaryOp::Square),
        ("Unary Cube", UnaryKind::Cube, UnaryOp::Cube),
        (
            "Unary HalfNegative",
            UnaryKind::HalfNegative,
            UnaryOp::LeakyRelu(0.5),
        ),
        (
            "Unary QuarterNegative",
            UnaryKind::QuarterNegative,
            UnaryOp::LeakyRelu(0.25),
        ),
        (
            "Unary Reciprocal",
            UnaryKind::Reciprocal,
            UnaryOp::Reciprocal,
        ),
        ("Unary Sign", UnaryKind::Sign, UnaryOp::Sign),
        ("Unary Squeeze", UnaryKind::Squeeze, UnaryOp::Squeeze),
    ];
    for (label, kind, op) in unary_cases {
        cases.push((
            label,
            DensityProgram::Unary {
                kind: *kind,
                input: Box::new(leaf_prog()),
            },
            Arc::new(UnarySampler {
                input: grid(),
                operation: *op,
            }),
        ));
    }

    // Clamp.
    cases.push((
        "Clamp [-0.5,0.5]",
        DensityProgram::Clamp {
            input: Box::new(leaf_prog()),
            min: -0.5,
            max: 0.5,
        },
        Arc::new(UnarySampler {
            input: grid(),
            operation: UnaryOp::Clamp {
                min: -0.5,
                max: 0.5,
            },
        }),
    ));

    println!("-- arithmetic nodes (mirror leaf fed to production sampler) --");
    println!("{:<26} {:>14} {:>14}", "node", "evaluate", "evaluate_fma");
    for (label, mirror, prod) in &cases {
        let expected = run_prod(prod.clone());
        let plain = run_mirror(mirror, false);
        let fma = run_mirror(mirror, true);
        println!(
            "{:<26} {:>10}/{} {:>10}/{}",
            label,
            mismatches(&plain, &expected),
            n,
            mismatches(&fma, &expected),
            n
        );
    }
    println!();
    println!("Offset: representational boundary (IR narrows f32 on CPU; production");
    println!("shifts f64 coordinates before narrowing). Audited separately; OPEN.");
}
