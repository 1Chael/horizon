//! Phase 55: the Offset / shifted-noise f64 boundary.
//!
//! Production shifted noise (`ShiftedNoiseSampler`) computes the Perlin input
//! coordinate in `f64`:
//!
//! ```text
//! X = x as f64 * xz_scale + shift_x as f64
//! Y = y as f64 * y_scale  (+ shift_y as f64, if present)
//! Z = z as f64 * xz_scale + shift_z as f64
//! ```
//!
//! and only then `PerlinNoise::coordinates` wraps each axis, adds the table
//! offset, floors, and narrows the remainder to `f32`. The narrowing is
//! **per-axis separable**, but for shifted noise `X` depends on the *shift
//! node's output*, so the narrowed cell/offset is a function of two graph
//! values, not of the block coordinate alone.
//!
//! The IR `DensityProgram::Offset` node instead adds an `f32` delta to an
//! already-narrowed `PerlinSample` (the historical "CPU pre-narrowed table"
//! shape). This audit measures how far that is from production.
//!
//! Run: `cargo run -p horizon-core --example density_offset_audit`

use horizon_core::density::program::{DensityProgram, PerlinProgram, PerlinSample};
use horizon_core::density::{
    DensitySampler, NoiseSampler, SampleError, SamplerContext, ShiftedNoiseSampler,
};
use horizon_core::noise::{DensityVolume, PerlinNoise, wrap};
use horizon_core::random::LegacyRandom;
use std::sync::Arc;

const SIZES: [i32; 3] = [40, 30, 50]; // 60,000 voxels
const MINIMUM: [i32; 3] = [-20, -10, -25];
const XZ_SCALE: f64 = 0.25;
const Y_SCALE: f64 = 0.0;

/// Replays a precomputed per-voxel f32 buffer, so both sides see identical
/// "shift node" outputs and the node under test is isolated.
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

/// Deterministic, per-voxel, per-axis shift value in roughly [-4, 4]. This is a
/// stand-in for `minecraft:shift_a` / `minecraft:shift_b` output.
fn shift_value(seed: u64, index: usize) -> f32 {
    let mut h = seed ^ (index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^= h >> 31;
    (h as f64 / u64::MAX as f64 * 2.0 - 1.0) as f32 * 4.0
}

/// Production-equivalent narrowing of an already-computed f64 coordinate.
fn narrow(x: f64, y: f64, z: f64, offsets: [f64; 3]) -> PerlinSample {
    let point = [x, y, z];
    let shifted: [f64; 3] = std::array::from_fn(|i| wrap(point[i]) + offsets[i]);
    let cell: [i32; 3] = shifted.map(|v| v.floor() as i32);
    let offset: [f32; 3] = std::array::from_fn(|i| (shifted[i] - f64::from(cell[i])) as f32);
    PerlinSample {
        cell,
        offset,
        fade_y: offset[1],
    }
}

/// The historical IR `Offset` shape: add an f32 delta to a pre-narrowed sample.
fn offset_sample(mut sample: PerlinSample, delta: [f32; 3]) -> PerlinSample {
    for (axis, add) in delta.into_iter().enumerate() {
        let shifted = sample.offset[axis] + add;
        let cells = shifted.floor() as i32;
        sample.cell[axis] = sample.cell[axis].wrapping_add(cells);
        sample.offset[axis] = shifted - cells as f32;
    }
    sample.fade_y = sample.offset[1];
    sample
}

fn main() {
    let volume = DensityVolume::new(SIZES, MINIMUM, [1, 1, 1]).unwrap();
    let n = volume.size();
    assert_eq!(n, 60_000);

    let mut random = LegacyRandom::new(0x0ff5_e7a1);
    let noise = PerlinNoise::new(&mut random);
    let program = PerlinProgram::from_permutation(noise.table().permutations());
    let offsets = *noise.table().offsets();
    let leaf = DensityProgram::Perlin(program);

    // Per-voxel shift node outputs and block coordinates, in flat (Z, X, Y) order.
    let mut shift_x = Vec::with_capacity(n);
    let mut shift_z = Vec::with_capacity(n);
    let mut coords = Vec::with_capacity(n);
    for z in 0..SIZES[2] {
        for x in 0..SIZES[0] {
            for y in 0..SIZES[1] {
                let position = [MINIMUM[0] + x, MINIMUM[1] + y, MINIMUM[2] + z];
                let index = volume.index_of_block(position).unwrap();
                shift_x.push(shift_value(0xa5a5_1234, index));
                shift_z.push(shift_value(0x5a5a_4321, index));
                coords.push(position);
            }
        }
    }

    // Production reference: the actual ShiftedNoiseSampler bulk path.
    let production = ShiftedNoiseSampler {
        source: NoiseSampler {
            noise: Arc::new(noise),
            xz_scale: XZ_SCALE,
            y_scale: Y_SCALE,
        },
        shift_x: Arc::new(GridInput {
            values: shift_x.clone(),
            volume,
        }),
        shift_y: None,
        shift_z: Arc::new(GridInput {
            values: shift_z.clone(),
            volume,
        }),
    };
    let mut prod = vec![0f32; n];
    production
        .sample_volume(&mut SamplerContext::default(), &mut prod, volume)
        .unwrap();

    // (a) Per-voxel CPU narrowing of the full f64 X/Y/Z (shift known).
    let exact: Vec<f32> = (0..n)
        .map(|i| {
            let [x, y, z] = coords[i];
            let cx = x as f64 * XZ_SCALE + f64::from(shift_x[i]);
            let cy = y as f64 * Y_SCALE;
            let cz = z as f64 * XZ_SCALE + f64::from(shift_z[i]);
            leaf.evaluate(narrow(cx, cy, cz, offsets))
        })
        .collect();

    // (b) The IR Offset shape: pre-narrow the *unshifted* coordinate, then add
    //     the f32 shift to the already-narrowed sample.
    let ir_offset: Vec<f32> = (0..n)
        .map(|i| {
            let [x, y, z] = coords[i];
            let base = narrow(
                x as f64 * XZ_SCALE,
                y as f64 * Y_SCALE,
                z as f64 * XZ_SCALE,
                offsets,
            );
            let shifted = offset_sample(base, [shift_x[i], 0.0, shift_z[i]]);
            leaf.evaluate(shifted)
        })
        .collect();

    // (c) A per-axis table keyed only on the block coordinate, unshifted.
    let table_only: Vec<f32> = (0..n)
        .map(|i| {
            let [x, y, z] = coords[i];
            leaf.evaluate(narrow(
                x as f64 * XZ_SCALE,
                y as f64 * Y_SCALE,
                z as f64 * XZ_SCALE,
                offsets,
            ))
        })
        .collect();

    println!("== Phase 55: Offset / shifted-noise f64 boundary ==");
    println!("voxels: {n}; grid {SIZES:?} at {MINIMUM:?}; xz_scale={XZ_SCALE}; y_scale={Y_SCALE}");
    println!("production oracle: ShiftedNoiseSampler::sample_volume (f64 coords)");
    println!();
    println!("-- shifted noise (shift is another node's f32 output) --");
    println!(
        "CPU f64 add+wrap+narrow per voxel   vs production: {}/{n} mismatch",
        mismatches(&exact, &prod)
    );
    println!(
        "IR Offset (f32 delta, pre-narrowed) vs production: {}/{n} mismatch",
        mismatches(&ir_offset, &prod)
    );
    println!(
        "per-axis table keyed on block coord vs production: {}/{n} mismatch",
        mismatches(&table_only, &prod)
    );
    println!();

    // Separability check: for a fixed axis value, does the narrowed axis result
    // depend on the other axes? (It must not: narrowing is per-axis.)
    let mut cross_axis = 0usize;
    for i in 0..n {
        let [x, _, _] = coords[i];
        let cx = x as f64 * XZ_SCALE + f64::from(shift_x[i]);
        let a = narrow(cx, 0.0, 0.0, offsets);
        let b = narrow(cx, 123.0, -456.0, offsets);
        if a.cell[0] != b.cell[0] || a.offset[0].to_bits() != b.offset[0].to_bits() {
            cross_axis += 1;
        }
    }
    println!("-- separability --");
    println!("narrowed X changes when Y/Z change: {cross_axis}/{n} (0 means per-axis separable)");

    // Demonstrate the actual cause: the same block X with different shifts maps
    // to different narrowed cells/offsets, so no table keyed on X alone can be
    // exact for a non-zero shift.
    let mut same_base_different_shift = 0usize;
    let mut previous: Option<(i32, f32)> = None;
    for i in 0..n {
        let [x, _, _] = coords[i];
        if let Some((px, po)) = previous {
            if px == x {
                let cx = x as f64 * XZ_SCALE + f64::from(shift_x[i]);
                let now = narrow(cx, 0.0, 0.0, offsets);
                if now.offset[0].to_bits() != po.to_bits() {
                    same_base_different_shift += 1;
                }
            }
        }
        let cx = x as f64 * XZ_SCALE + f64::from(shift_x[i]);
        let now = narrow(cx, 0.0, 0.0, offsets);
        previous = Some((x, now.offset[0]));
    }
    println!(
        "same block X, different shift -> different narrowed offset: {same_base_different_shift} cases"
    );
    println!();
    println!("Verdict: the narrowing itself is per-axis separable, but for shifted");
    println!("noise the coordinate depends on the shift node's output, so a table");
    println!("keyed on the block coordinate alone cannot reproduce production.");
    println!("Offset stays OPEN: production-exact requires the f64 add+wrap+narrow");
    println!("at runtime (a new leaf shape carrying f64), which is out of scope until");
    println!("the maintainers answer.");
}
