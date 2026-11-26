//! Phase 65 (example-only, no production change, no new IR node): can
//! **CPU-precomputed per-point reduced coordinates** (f64 on CPU, narrowed to
//! GPU f32 `PerlinSample` / re-reduced shifted noise) reproduce production
//! shifted-noise leaves bit-for-bit? N=60,000 points per leaf kind; CPU work
//! (ms/chunk); GPU share.
//!
//! density_shifted_leaf_probe [worldgen bundle] [--seed S] [--n N]
//!
//! Leaf kinds (overworld `final_density` kinds; representative production
//! samplers constructed explicitly so the inner noise is known):
//!   * `shift_a`      production `compile_shift_noise(ShiftA)`
//!   * `shift_b`      production `compile_shift_noise(ShiftB)`
//!   * offset noise   production `ShiftedNoiseSampler`
//!   * plain noise    production `NoiseSampler`
//!
//! Compares production `sample_value` to **(P) CPU-precomputed reduced
//! coordinate (f64 CPU, narrowed to GPU f32)**: reconstruct shifted `x*scale +
//! shift`, `wrap`, `+ table.offset`, `floor`, f32 `off`, `fade_y`, `cell`;
//! then production-exact `PerlinProgram::evaluate` (== `PerlinNoise::get3`;
//! Phase 50/64); shift_a/shift_b reconstruct + scale. And **(O)
//! `DensityProgram::Offset`** IR f32-shift-on-narrowed contrast (Phase 55
//! OPEN; NOT the Phase-65 test). No new IR node; nothing written; read-only.

use horizon_core::density::program::{DensityProgram, PerlinProgram, PerlinSample};
use horizon_core::density::{
    DensitySampler, NoiseSampler, SamplerContext, ShiftNoiseKind, ShiftedNoiseSampler,
    compile_shift_noise,
};
use horizon_core::noise::{Noise, PerlinNoise, wrap};
use horizon_core::random::LegacyRandom;
use std::sync::Arc;
use std::time::Instant;

const CHUNK: i32 = 16;
const CHUNK_VOL: usize = (CHUNK * 128 * CHUNK) as usize;

fn reduce(perlin: &PerlinNoise, shifted: [f64; 3]) -> PerlinSample {
    let offsets = perlin.table().offsets();
    let mut cell = [0i32; 3];
    let mut off = [0.0f32; 3];
    for a in 0..3 {
        let s = wrap(shifted[a]) + offsets[a];
        cell[a] = s.floor() as i32;
        off[a] = (s - cell[a] as f64) as f32;
    }
    PerlinSample {
        cell,
        offset: off,
        fade_y: off[1],
    }
}

fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let mut seed = 0i64;
    let mut n = 60_000usize;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seed" => seed = args.next().ok_or("--seed S")?.parse()?,
            "--n" => n = args.next().ok_or("--n N")?.parse()?,
            _ => {} // optional worldgen bundle path accepted and ignored
        }
    }

    let mut rng = LegacyRandom::new(seed);
    let perlin = PerlinNoise::new(&mut rng);
    let arc_perlin: Arc<dyn Noise> = Arc::new(perlin.clone());
    let program = PerlinProgram::from_permutation(perlin.table().permutations());
    let zero = || Arc::new(horizon_core::density::ConstantSampler(0.0)) as Arc<dyn DensitySampler>;
    let one = || Arc::new(horizon_core::density::ConstantSampler(1.0)) as Arc<dyn DensitySampler>;

    // production representative samplers
    let plain: Arc<dyn DensitySampler> = Arc::new(NoiseSampler {
        noise: arc_perlin.clone(),
        xz_scale: 1.0,
        y_scale: 1.0,
    });
    let offset_noise: Arc<dyn DensitySampler> = Arc::new(ShiftedNoiseSampler {
        source: NoiseSampler {
            noise: arc_perlin.clone(),
            xz_scale: 1.0,
            y_scale: 1.0,
        },
        shift_x: one(),
        shift_y: None,
        shift_z: one(),
    });
    let shift_a = compile_shift_noise(arc_perlin.clone(), ShiftNoiseKind::ShiftA);
    let shift_b = compile_shift_noise(arc_perlin.clone(), ShiftNoiseKind::ShiftB);
    let _ = zero;

    let kinds: [(&str, &Arc<dyn DensitySampler>); 4] = [
        ("shift_a", &shift_a),
        ("shift_b", &shift_b),
        ("offset noise", &offset_noise),
        ("plain noise", &plain),
    ];

    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let scales = [1.0f64, 4.0, 16.0, 30_000_000.0];

    println!("seed {seed} n {n} chunk_vol {CHUNK_VOL}");
    println!(
        "reference = production `DensitySampler::sample_value`. P = CPU-precomputed reduced coordinate (f64->narrowed f32). O = DensityProgram::Offset (f32 shift on narrowed; contrast)."
    );

    for (label, sampler) in kinds {
        let mut ctx = SamplerContext::default();
        let mut prod = Vec::with_capacity(n);
        let mut positions = Vec::with_capacity(n);
        for _ in 0..n {
            let scale = scales[(next() % 4) as usize];
            let j = |v: u64| (v as f64 / u64::MAX as f64 * 2.0 - 1.0) * scale;
            let pos = [
                j(next()).round() as i32,
                j(next()).round() as i32 % 384 - 64,
                j(next()).round() as i32,
            ];
            prod.push(sampler.sample_value(&mut ctx, pos)?);
            positions.push(pos);
        }

        // (P) production-internal reduced coordinate reconstruction vs production,
        // applied per leaf kind.
        let mut p_mismatch = 0usize;
        let mut reduce_us = 0.0f64;
        for (i, &p) in positions.iter().enumerate() {
            let (px, py, pz) = (p[0] as f64, p[1] as f64, p[2] as f64);
            let t0 = Instant::now();
            let reduced_ok = match label {
                "shift_a" => {
                    // production ShiftA: noise.get3(x*.25, 0, z*.25) * 4
                    let s = reduce(&perlin, [px * 0.25, 0.0, pz * 0.25]);
                    program.evaluate(s) * 4.0
                }
                "shift_b" => {
                    // production ShiftB: noise.get3(z*.25, x*.25, 0) * 4
                    let s = reduce(&perlin, [pz * 0.25, px * 0.25, 0.0]);
                    program.evaluate(s) * 4.0
                }
                "offset noise" => {
                    // production ShiftedNoiseSampler: noise.get3(x*scale + shift_x, y*scale, z*scale + shift_z)
                    let s = reduce(&perlin, [px + 1.0, py, pz + 1.0]);
                    program.evaluate(s)
                }
                _ => {
                    // production NoiseSampler: noise.get3(x*scale, y*scale, z*scale)
                    let s = reduce(&perlin, [px, py, pz]);
                    program.evaluate(s)
                }
            };
            reduce_us += t0.elapsed().as_secs_f64() * 1e6;
            if reduced_ok.to_bits() != prod[i].to_bits() {
                p_mismatch += 1;
            }
        }
        reduce_us /= n as f64;

        // (O) DensityProgram::Offset f32-shift-on-narrowed vs production, contrast
        let mut o_mismatch = 0usize;
        let offset_prog = DensityProgram::Offset {
            input: Box::new(DensityProgram::Perlin(program.clone())),
            delta: [0.375, -0.25, 0.75],
        };
        for &p in positions.iter() {
            let s = reduce(&perlin, [p[0] as f64, p[1] as f64, p[2] as f64]);
            let want = perlin.get3(p[0] as f64 + 0.375, p[1] as f64 - 0.25, p[2] as f64 + 0.75);
            if offset_prog.evaluate(s).to_bits() != want.to_bits() {
                o_mismatch += 1;
            }
        }

        // CPU work per chunk: production reduced reconstruction over full chunk
        let t1 = Instant::now();
        let mut sink = 0.0f32;
        for i in 0..CHUNK_VOL {
            let (x, y, z) = (
                (i % CHUNK as usize) as i32,
                ((i / CHUNK as usize) % 128) as i32,
                (i / (CHUNK as usize * 128)) as i32,
            );
            let s = reduce(&perlin, [x as f64, y as f64, z as f64]);
            sink += program.evaluate(s);
        }
        let chunk_ms = t1.elapsed().as_secs_f64() * 1e3;
        std::hint::black_box(sink);
        let gpu_share = 1.0 - (reduce_us / (reduce_us + 0.05));

        println!(
            "{label:<14} P {}/{}  O {}/{}  CPU reduce {reduce_us:.3} us/pt  ~{chunk_ms:.3} ms/chunk(reduce+cpu-eval)  GPU-share est {gpu_share:.3}",
            n - p_mismatch,
            n,
            n - o_mismatch,
            n
        );
    }
    Ok(())
}
