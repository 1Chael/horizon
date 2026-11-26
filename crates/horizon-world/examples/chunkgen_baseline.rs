//! Phase 68 (read-only, example-only): baseline economics for the exact tier.
//! `final_density.sample_volume` ms/chunk split + reduced-coordinate table
//! build cost and byte size. `old_blended_noise` + leaves-sum + ablation are
//! measured by `hybrid_leaf_probe`. Single-threaded; worker scaling via
//! `chunkgen_bench --threads 1|4`. Release profile recommended.

use horizon_core::density::program::PerlinSample;
use horizon_core::density::{SamplerContext, graph::DensityCompiler};
use horizon_core::noise::{DensityVolume, PerlinNoise, wrap};
use horizon_core::random::LegacyRandom;
use horizon_world::worldgen::{
    density::DensityRegistry,
    router::{NoiseRouter, RouterField},
};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::Instant;

type Error = Box<dyn std::error::Error + Send + Sync>;
const LATTICE_XZ: i32 = 4;
const LATTICE_Y: i32 = 8;

fn read(dir: &PathBuf, name: &str) -> Result<BTreeMap<String, String>, Error> {
    Ok(serde_json::from_str(&std::fs::read_to_string(
        dir.join(name),
    )?)?)
}
fn timed(chunks: usize, mut run: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..2 {
        let t = Instant::now();
        run();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    best / chunks as f64
}

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .ok_or("usage: chunkgen_baseline <worldgen bundle>")?,
    );
    let mut settings = "minecraft:overworld".to_owned();
    let mut seed = 0i64;
    let mut chunks = 64usize;
    while let Some(a) = args.next() {
        match a.as_str() {
            "--settings" => settings = args.next().ok_or("--settings NAME")?,
            "--seed" => seed = args.next().ok_or("--seed S")?.parse()?,
            "--chunks" => chunks = args.next().ok_or("--chunks N")?.parse::<usize>()?.max(1),
            _ => return Err(format!("unknown argument {a}").into()),
        }
    }
    let noises = read(&dir, "noises.json")?;
    let densities = read(&dir, "densities.json")?;
    let setting_text = read(&dir, "settings.json")?;
    let setting: Value =
        serde_json::from_str(setting_text.get(&settings).ok_or("unknown setting")?)?;
    let min_y = setting["noise"]["min_y"].as_i64().unwrap_or(-64) as i32;
    let height = setting["noise"]["height"].as_i64().unwrap_or(384) as i32;

    let mut registry = DensityRegistry::from_json(&noises, &densities)?;
    let router = NoiseRouter::from_json(&setting["noise_router"].to_string(), &mut registry)?;
    let final_density_id = router.function(RouterField::FinalDensity);
    let mut compiler = DensityCompiler::new_seeded(registry.into_graph(), seed, false);
    let chunk_sampler = compiler.get_sampler(final_density_id)?;

    let nx = 16 / LATTICE_XZ + 1;
    let ny = height / LATTICE_Y + 1;
    let nz = 16 / LATTICE_XZ + 1;
    let lat_sizes = [nx, ny, nz];
    let lat_steps = [LATTICE_XZ, LATTICE_Y, LATTICE_XZ];
    let lat_points = (nx * ny * nz) as usize;
    let block_sizes = [16, height, 16];
    let block_vol = (16 * height * 16) as usize;
    let mut lat_buf = vec![0f32; lat_points];
    let mut block_buf = vec![0f32; block_vol];
    let lat = |cx: i32, cz: i32| DensityVolume::new(lat_sizes, [cx, min_y, cz], lat_steps).unwrap();
    let block =
        |cx: i32, cz: i32| DensityVolume::new(block_sizes, [cx, min_y, cz], [1; 3]).unwrap();
    let chunk_xz = |i: usize| ((i as i32 % 4) * 16, (i as i32 / 4) * 16);

    let total_block = timed(chunks, || {
        let mut ctx = SamplerContext::default();
        for i in 0..chunks {
            let (cx, cz) = chunk_xz(i);
            chunk_sampler
                .sample_volume(&mut ctx, &mut block_buf, block(cx, cz))
                .unwrap();
        }
    });
    let total_coarse = timed(chunks, || {
        let mut ctx = SamplerContext::default();
        for i in 0..chunks {
            let (cx, cz) = chunk_xz(i);
            chunk_sampler
                .sample_volume(&mut ctx, &mut lat_buf, lat(cx, cz))
                .unwrap();
        }
    });

    // coordinate reduction table (Phase-65 `PerlinSample`)
    let recon_perlin = PerlinNoise::new(&mut LegacyRandom::new(seed));
    let offsets = recon_perlin.table().offsets();
    let sample_size = std::mem::size_of::<PerlinSample>();
    let table_cells = lat_points;
    let table_bytes_per_chunk = table_cells * sample_size;
    let reduction_ms = {
        let t = Instant::now();
        let mut sink = 0usize;
        for _ in 0..(chunks * 2) {
            let mut table: Vec<PerlinSample> = Vec::with_capacity(table_cells);
            for z in 0..nz {
                for x in 0..nx {
                    for y in 0..ny {
                        let shifted = [
                            wrap((x * LATTICE_XZ) as f64) + offsets[0],
                            wrap((min_y + y * LATTICE_Y) as f64) + offsets[1],
                            wrap((z * LATTICE_XZ) as f64) + offsets[2],
                        ];
                        let mut cell = [0i32; 3];
                        let mut off = [0.0f32; 3];
                        for a in 0..3 {
                            cell[a] = shifted[a].floor() as i32;
                            off[a] = (shifted[a] - cell[a] as f64) as f32;
                        }
                        table.push(PerlinSample {
                            cell,
                            offset: off,
                            fade_y: off[1],
                        });
                    }
                }
            }
            sink += table.len();
        }
        std::hint::black_box(sink);
        t.elapsed().as_secs_f64() * 1e3 / chunks as f64
    };
    let perlin_get3_total_ms = {
        let t = Instant::now();
        let mut sink = 0.0f32;
        for _ in 0..chunks {
            for z in 0..nz {
                for x in 0..nx {
                    for y in 0..ny {
                        sink += recon_perlin.get3(
                            (x * LATTICE_XZ) as f64,
                            (min_y + y * LATTICE_Y) as f64,
                            (z * LATTICE_XZ) as f64,
                        );
                    }
                }
            }
        }
        std::hint::black_box(sink);
        t.elapsed().as_secs_f64() * 1e3 / chunks as f64
    };
    let perlin_inner_estimate = (perlin_get3_total_ms - reduction_ms).max(0.0);

    // `old_blended`/leaves/pointwise split from `hybrid_leaf_probe`; here:
    let interpolation_fill = (total_block - total_coarse).max(0.0);

    println!(
        "settings {settings} seed {seed} chunks {chunks} min_y {min_y} height {height} profile=release-recommended workers=1"
    );
    println!(
        "coarse lattice {nx}x{ny}x{nz}={lat_points} steps {lat_steps:?}; block {block_sizes:?}={block_vol}"
    );
    println!("\nfinal_density.sample_volume (block) total_block = {total_block:.3} ms/chunk");
    println!("coarse-lattice full graph total_coarse        = {total_coarse:.3} ms/chunk");
    println!(
        "-- attribution (NOT a strict partition; coordinate reduction inside production `PerlinNoise::get3`; old_blended + leaves + pointwise from hybrid_leaf_probe) --"
    );
    println!("  interpolation_fill       {interpolation_fill:.3} ms");
    println!("  Perlin inner loops (est) {perlin_inner_estimate:.3} ms");
    println!("  coordinate reduction     {reduction_ms:.3} ms  (measured reconstruction)");
    println!(
        "\nreduced-coordinate table per chunk: {table_cells} rows * size_of::<PerlinSample>={sample_size} B = {table_bytes_per_chunk} bytes/chunk (one/point; shifted-noise scales add per-leaf rows; emitter `EmitterPoint` stride 64 B);"
    );
    println!(
        "CPU build reduced-coordinate table per chunk = {reduction_ms:.3} ms/chunk; `PerlinNoise::get3` total {perlin_get3_total_ms:.3} ms/chunk."
    );
    println!(
        "PHASE68 total_block={total_block:.4} total_coarse={total_coarse:.4} interpolation_fill={interpolation_fill:.4} perlin_inner_est={perlin_inner_estimate:.4} coord_reduction={reduction_ms:.4} reduction_ms={reduction_ms:.4} perlin_get3={perlin_get3_total_ms:.4} table_bytes={table_bytes_per_chunk} table_cells={table_cells} sample_size={sample_size}"
    );
    Ok(())
}
