//! Phase 12a A/B area generator: generate a fixed grid of overworld proto
//! chunks in one mode and write per-chunk dumps for cross-mode comparison.
//!
//! Usage: gen_area <client-resources-dir> <seed> <out-dir> [grid-side]
//!
//! Mode comes from the environment:
//! - `WGOCL_ENABLED=0` (or unset): CPU only.
//! - `WGOCL_ENABLED=1`: OpenCL provider active (global registration via
//!   `init_from_bundle`, independent of the protected per-pipeline edit;
//!   with that edit applied the per-pipeline provider takes precedence).
//! - `WGOCL_SHADOW=1` additionally dual-computes and compares in the
//!   wrapper (slower; release falls back to the CPU result on mismatch).
//!
//! Output: one `<x>_<z>.txt` per chunk (sections + heightmaps +
//! postprocessing; proto dumps carry no timestamps), plus stdout lines
//! with the mode, chunk count, and wrapper counters + served fraction.

use horizon_core::position::ChunkPos;
use horizon_world::{
    DATA_VERSION,
    heightmap::HeightmapType,
    nbt::Tag,
    registry::BlockRegistry,
    worldgen::generator::{GeneratorData, OverworldGenerator, ProtoChunk},
};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Error = Box<dyn std::error::Error + Send + Sync>;

fn tag(v: &Value) -> Tag {
    match v {
        Value::String(s) => Tag::String(s.as_str().into()),
        Value::Number(n) => Tag::Int(n.as_i64().unwrap() as i32),
        Value::Array(a) => Tag::List(a.iter().map(tag).collect()),
        Value::Object(o) => {
            Tag::Compound(o.iter().map(|(k, v)| (k.as_str().into(), tag(v))).collect())
        }
        _ => panic!("invalid registry metadata"),
    }
}

fn registry(resources: &Path) -> Result<&'static BlockRegistry, Error> {
    let facts: Value = serde_json::from_str(&fs::read_to_string(resources.join("facts.json"))?)?;
    let registry = BlockRegistry::from_nbt(&Tag::compound([
        ("DataVersion", Tag::Int(DATA_VERSION)),
        (
            "states",
            Tag::List(
                facts["states"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| tag(&v[4]))
                    .collect(),
            ),
        ),
        ("defaults", tag(&facts["defaults"])),
    ]))?;
    Ok(Box::leak(Box::new(registry)))
}

fn dump(chunk: &ProtoChunk) -> Vec<String> {
    let terrain = &chunk.terrain;
    let mut out = Vec::new();
    for section in 0..terrain.height() as usize / 16 {
        out.push(format!("section {section}"));
        let data = terrain.section(section).unwrap();
        for y in 0..16 {
            for z in 0..16 {
                let mut line = String::from("blocks");
                for x in 0..16 {
                    line += &format!(" {}", data.get((y << 8) | (z << 4) | x).unwrap().0);
                }
                out.push(line);
            }
        }
    }
    for kind in [HeightmapType::WorldSurfaceWg, HeightmapType::OceanFloorWg] {
        out.push(format!("heightmap {}", kind.name()));
        for word in terrain.heightmap(kind).unwrap().raw_data() {
            out.push(format!("{word:x}"));
        }
    }
    for (section, offsets) in terrain.postprocessing().iter().enumerate() {
        out.push(format!("post {section} {}", offsets.len()));
        out.extend(offsets.iter().map(u16::to_string));
    }
    out
}

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let resources = PathBuf::from(args.next().expect("client resource directory"));
    let seed: i64 = args
        .next()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let out_dir = PathBuf::from(args.next().expect("output directory"));
    let grid: i32 = args.next().and_then(|s| s.parse().ok()).unwrap_or(5);
    fs::create_dir_all(&out_dir)?;

    let gpu_enabled = horizon_world::worldgen::gpu_adapter::init_from_env();
    let registry = registry(&resources)?;
    let data = GeneratorData::load(&resources.join("worldgen"), registry)?;
    let data: Arc<GeneratorData> = data;

    // Global registration only when requested: with the protected
    // per-pipeline edit applied, generator builds create their own
    // provider and a second global one would just contend for the
    // device. ab_compare.sh sets WGOCL_GEN_GLOBAL=1 for builds
    // without the protected edit.
    let mut gpu_active = false;
    if gpu_enabled && std::env::var_os("WGOCL_GEN_GLOBAL").is_some() {
        match horizon_world::worldgen::gpu_adapter::init_from_bundle(
            &resources.join("worldgen"),
            "minecraft:overworld",
            seed,
        ) {
            Ok(()) => gpu_active = true,
            Err(e) => eprintln!("gen_area: GPU provider unavailable ({e}); falling back to CPU"),
        }
    } else if gpu_enabled {
        gpu_active = true; // per-pipeline path (protected edit)
    }

    let generator =
        OverworldGenerator::for_dimension(data.clone(), seed, "minecraft:normal", "minecraft:overworld")?;
    let mut worker = generator.worker();
    let half = grid / 2;
    let mut written = 0usize;
    for z in -half..=half {
        for x in -half..=half {
            let chunk = worker.generate_proto(ChunkPos::new(x, z))?;
            let text = dump(&chunk).join("\n");
            fs::write(out_dir.join(format!("{x}_{z}.txt")), text)?;
            written += 1;
        }
    }
    let counters = horizon_core::density::batch_counters();
    let eligible = counters.final_served + counters.final_declined_fill_false;
    let fraction = if eligible > 0 {
        counters.final_served as f64 / eligible as f64
    } else {
        0.0
    };
    for row in horizon_core::density::root_counters() {
        if row.requests > 0 || row.served > 0 || row.point_samples > 0 {
            println!(
                "gen_area root {} req={} served={} not_ready={} timeout={} dynamic={} unsupported={} shed={} fault={} point={}",
                row.name,
                row.requests,
                row.served,
                row.declined_not_ready,
                row.declined_timeout,
                row.declined_dynamic,
                row.declined_unsupported,
                row.declined_shed,
                row.declined_fault,
                row.point_samples,
            );
        }
    }
    println!(
        "gen_area mode={} chunks={written} final_calls={} final_served={} final_declined_dynamic={} final_declined_fill_false={} served={} shadow_compared={} shadow_mismatched={} served_fraction={fraction:.3}",
        if gpu_active { "gpu" } else { "cpu" },
        counters.final_calls,
        counters.final_served,
        counters.final_declined_dynamic,
        counters.final_declined_fill_false,
        counters.served,
        counters.shadow_compared,
        counters.shadow_mismatched,
    );
    Ok(())
}
