//! Phase 63: read-only census of subnormal / NaN / infinity values in the
//! production vanilla density graphs.
//!
//! density_subnormal_census <worldgen bundle dir> [--settings NAME,...]
//!     [--seeds 0,1234] [--chunks N] [--quiet]
//!
//! The bundle is the prepared `worldgen/` directory (`noises.json`,
//! `densities.json`, `settings.json`). For every requested noise setting and
//! seed this decodes the vanilla router, compiles the production
//! `DensityCompiler` samplers, and samples every reachable graph node over the
//! real chunk volumes.
//!
//! A node is sampled at the resolution at which its parent evaluates it:
//! ordinary nodes at the chunk's block resolution, and the input of an
//! `interpolated` node on that node's coarse lattice (4x8 in the overworld and
//! the nether, 8x4 in the end). `interpolated` results themselves are sampled
//! at block resolution, so the interpolation arithmetic is included.
//!
//! The census counts, per node kind:
//!   * result values that are subnormal, NaN, +inf, -inf or zero;
//!   * child values at the same lattice points that are subnormal, NaN, +inf,
//!     -inf or zero.
//! Child counts are an upper bound on the operands actually read: a
//! short-circuited operand (multiply by zero, min/max early-out, an unselected
//! range-choice branch) is still sampled by its own node. Result counts are
//! exact for the production sampler.
//!
//! World fields use the production fallbacks when no blender is attached:
//! blend_alpha = 1, blend_offset = 0, beardifier = 0. The census therefore
//! measures the density graph's own arithmetic, not structure beardification
//! or old-world blending (both are context inputs, not graph nodes).
//!
//! Nothing here is written to disk and no production file changes behaviour.

use horizon_core::density::{
    DensitySampler, SamplerContext,
    graph::{DensityCompiler, FunctionId, GraphNode},
};
use horizon_core::noise::DensityVolume;
use horizon_world::worldgen::{
    density::DensityRegistry,
    router::{NoiseRouter, RouterField},
};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

type Error = Box<dyn std::error::Error + Send + Sync>;

/// One node's definition, cloned out of the graph so the compiler can be
/// borrowed mutably for sampler compilation.
#[derive(Clone)]
struct NodeInfo {
    kind: String,
    children: Vec<FunctionId>,
    /// For `interpolated`: the input child and its coarse lattice step.
    interpolated: Option<(FunctionId, [i32; 3])>,
}

#[derive(Clone, Copy, Debug, Default)]
struct Tally {
    points: u64,
    subnormal: u64,
    nan: u64,
    positive_infinity: u64,
    negative_infinity: u64,
    zero: u64,
    nonzero: u64,
    /// FNV-1a over the raw result bits; a cheap witness that two seeds sample
    /// different data (not a cryptographic digest).
    hash: u64,
}

impl Tally {
    fn add(&mut self, value: f32) {
        self.points += 1;
        self.hash = (self.hash ^ u64::from(value.to_bits())).wrapping_mul(0x100_0000_01b3);
        if value.is_nan() {
            self.nan += 1;
        } else if value.is_infinite() {
            if value.is_sign_positive() {
                self.positive_infinity += 1;
            } else {
                self.negative_infinity += 1;
            }
        } else if value.is_subnormal() {
            self.subnormal += 1;
        }
        if value == 0.0 {
            self.zero += 1;
        } else {
            self.nonzero += 1;
        }
    }
}

#[derive(Clone, Debug, Default)]
struct KindTally {
    result: Tally,
    input: Tally,
}

fn kind_name(node: &GraphNode) -> String {
    match node {
        GraphNode::Constant(_) => "constant".to_owned(),
        GraphNode::Spline(_) => "spline".to_owned(),
        GraphNode::Noise { .. } => "noise".to_owned(),
        GraphNode::OffsetNoise { kind, .. } => format!("offset_noise:{kind:?}").to_lowercase(),
        GraphNode::BlendedNoise(_) => "blended_noise".to_owned(),
        GraphNode::EndIslands => "end_islands".to_owned(),
        GraphNode::WorldField(field) => format!("world_field:{field:?}").to_lowercase(),
        GraphNode::BlendDensity(_) => "blend_density".to_owned(),
        GraphNode::Reference { .. } => "reference".to_owned(),
        GraphNode::Gradient { .. } => "gradient".to_owned(),
        GraphNode::Unary { kind, .. } => format!("unary:{kind:?}").to_lowercase(),
        GraphNode::Binary { kind, .. } => format!("binary:{kind:?}").to_lowercase(),
        GraphNode::Round { .. } => "round".to_owned(),
        GraphNode::Power { .. } => "power".to_owned(),
        GraphNode::Clamp { .. } => "clamp".to_owned(),
        GraphNode::Choice { .. } => "choice".to_owned(),
        GraphNode::Lerp { .. } => "lerp".to_owned(),
        GraphNode::Slice { .. } => "slice".to_owned(),
        GraphNode::Cache(_) => "cache".to_owned(),
        GraphNode::Interpolated { .. } => "interpolated".to_owned(),
        GraphNode::Surface { .. } => "surface".to_owned(),
        GraphNode::IntervalSelect { .. } => "interval_select".to_owned(),
        GraphNode::DistanceToPoint { .. } => "distance_to_point".to_owned(),
    }
}

/// Point count of a lattice that covers `extent` blocks at `step`, including
/// the trailing corner when the extent is not a multiple of the step. This is
/// the same shape `InterpolatedSampler::sample_block_volume` builds.
fn lattice_size(extent: i32, step: i32) -> i32 {
    let maximum = extent - 1;
    let counts = maximum.div_euclid(step) + 1;
    let extra = i32::from(maximum.rem_euclid(step) != 0);
    counts + extra
}

fn lattice_sizes(height: i32, step: [i32; 3]) -> [i32; 3] {
    [
        lattice_size(16, step[0]),
        lattice_size(height, step[1]),
        lattice_size(16, step[2]),
    ]
}

fn read_bundle(dir: &PathBuf, name: &str) -> Result<BTreeMap<String, String>, Error> {
    Ok(serde_json::from_str(&std::fs::read_to_string(
        dir.join(name),
    )?)?)
}

fn main() -> Result<(), Error> {
    let mut args = std::env::args().skip(1);
    let dir = PathBuf::from(
        args.next()
            .ok_or("usage: density_subnormal_census <worldgen bundle>")?,
    );
    let mut settings = vec![
        "minecraft:overworld".to_owned(),
        "minecraft:nether".to_owned(),
        "minecraft:end".to_owned(),
    ];
    let mut seeds = vec![0i64, 1234];
    let mut chunks = 256usize;
    let mut quiet = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--settings" => {
                settings = args
                    .next()
                    .ok_or("--settings NAME,...")?
                    .split(',')
                    .map(str::to_owned)
                    .collect();
            }
            "--seeds" => {
                seeds = args
                    .next()
                    .ok_or("--seeds 0,1234")?
                    .split(',')
                    .map(|value| value.parse())
                    .collect::<Result<_, _>>()?;
            }
            "--chunks" => chunks = args.next().ok_or("--chunks N")?.parse()?,
            "--quiet" => quiet = true,
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    if chunks == 0 {
        return Err("--chunks must be positive".into());
    }
    let noises = read_bundle(&dir, "noises.json")?;
    let densities = read_bundle(&dir, "densities.json")?;
    let setting_text = read_bundle(&dir, "settings.json")?;

    let mut grand = BTreeMap::<String, KindTally>::new();
    let mut grand_chunks = 0u64;
    let mut grand_points = 0u64;
    let mut grand_nodes = 0u64;

    for name in &settings {
        let text = setting_text
            .get(name)
            .ok_or_else(|| format!("unknown noise setting {name}"))?;
        let setting: Value = serde_json::from_str(text)?;
        let min_y = setting["noise"]["min_y"].as_i64().ok_or("noise min_y")? as i32;
        let height = setting["noise"]["height"].as_i64().ok_or("noise height")? as i32;
        if height <= 0 || height % 16 != 0 {
            return Err(format!("{name}: unsupported noise height {height}").into());
        }

        for &seed in &seeds {
            let mut registry = DensityRegistry::from_json(&noises, &densities)?;
            let router =
                NoiseRouter::from_json(&setting["noise_router"].to_string(), &mut registry)?;
            let root = router.function(RouterField::FinalDensity);
            let graph = registry.into_graph();
            let mut compiler = DensityCompiler::new_seeded(graph, seed, false);

            // Traverse every reachable (node, resolution) pair. Ordinary edges
            // inherit the parent's lattice; an interpolated node's input runs on
            // that node's coarse lattice.
            let mut groups = BTreeMap::<[i32; 3], Vec<FunctionId>>::new();
            let mut info = HashMap::<FunctionId, NodeInfo>::new();
            let mut seen = HashSet::<(FunctionId, [i32; 3])>::new();
            let mut stack = vec![(root, [1, 1, 1])];
            while let Some((id, resolution)) = stack.pop() {
                if !seen.insert((id, resolution)) {
                    continue;
                }
                groups.entry(resolution).or_default().push(id);
                let Some(node) = compiler.graph().node(id) else {
                    continue;
                };
                let entry = info.entry(id).or_insert_with(|| NodeInfo {
                    kind: kind_name(node),
                    children: node.children(),
                    interpolated: None,
                });
                if let GraphNode::Interpolated { input, xz, y } = node {
                    let cell = [*xz, *y, *xz];
                    entry.interpolated = Some((*input, cell));
                    stack.push((*input, cell));
                } else {
                    for &child in &entry.children {
                        stack.push((child, resolution));
                    }
                }
            }

            let mut samplers = HashMap::<FunctionId, Arc<dyn DensitySampler>>::new();
            for ids in groups.values() {
                for &id in ids {
                    samplers.insert(id, compiler.get_sampler(id)?);
                }
            }

            let side = (chunks as f64).sqrt().ceil() as i32;
            let mut tallies = BTreeMap::<String, KindTally>::new();
            let mut points = 0u64;
            for chunk in 0..chunks {
                let x = (chunk as i32 % side) * 16;
                let z = (chunk as i32 / side) * 16;
                // Sample every resolution group for this chunk first; an
                // interpolated node's input lives in another group.
                let mut arrays = HashMap::<[i32; 3], HashMap<FunctionId, Vec<f32>>>::new();
                for (&resolution, ids) in &groups {
                    let sizes = lattice_sizes(height, resolution);
                    let volume =
                        DensityVolume::new(sizes, [x, min_y, z], resolution).map_err(|e| {
                            format!("{name} seed {seed}: volume {sizes:?} step {resolution:?}: {e}")
                        })?;
                    let mut group = HashMap::<FunctionId, Vec<f32>>::new();
                    for &id in ids {
                        let mut buffer = vec![0.0f32; volume.size()];
                        let mut context = SamplerContext::default();
                        samplers[&id].sample_volume(&mut context, &mut buffer, volume)?;
                        group.insert(id, buffer);
                    }
                    arrays.insert(resolution, group);
                }
                for (&resolution, ids) in &groups {
                    for &id in ids {
                        let node = &info[&id];
                        let result = &arrays[&resolution][&id];
                        let tally = tallies.entry(node.kind.clone()).or_default();
                        for &value in result {
                            tally.result.add(value);
                        }
                        points += result.len() as u64;
                        if let Some((input, cell)) = node.interpolated {
                            for &value in &arrays[&cell][&input] {
                                tally.input.add(value);
                            }
                        } else {
                            // All ordinary children share this node's lattice.
                            for &child in &node.children {
                                for &value in &arrays[&resolution][&child] {
                                    tally.input.add(value);
                                }
                            }
                        }
                    }
                }
            }

            let mut result_points = 0u64;
            let mut result_subnormal = 0u64;
            let mut result_nan = 0u64;
            let mut result_pinf = 0u64;
            let mut result_ninf = 0u64;
            let mut result_nonzero = 0u64;
            let mut result_hash = 0u64;
            let mut input_values = 0u64;
            let mut input_subnormal = 0u64;
            let mut input_nan = 0u64;
            let mut input_pinf = 0u64;
            let mut input_ninf = 0u64;
            let mut input_nonzero = 0u64;
            let mut input_hash = 0u64;
            for tally in tallies.values() {
                result_points += tally.result.points;
                result_subnormal += tally.result.subnormal;
                result_nan += tally.result.nan;
                result_pinf += tally.result.positive_infinity;
                result_ninf += tally.result.negative_infinity;
                result_nonzero += tally.result.nonzero;
                result_hash = result_hash
                    .wrapping_mul(0x100_0000_01b3)
                    .wrapping_add(tally.result.hash);
                input_values += tally.input.points;
                input_subnormal += tally.input.subnormal;
                input_nan += tally.input.nan;
                input_pinf += tally.input.positive_infinity;
                input_ninf += tally.input.negative_infinity;
                input_nonzero += tally.input.nonzero;
                input_hash = input_hash
                    .wrapping_mul(0x100_0000_01b3)
                    .wrapping_add(tally.input.hash);
            }

            println!("\n== {name} seed {seed} ==");
            println!(
                "nodes {} at {} resolutions {:?}; chunks {}; y {}..{}; lattice groups {}",
                samplers.len(),
                groups.len(),
                groups.keys().collect::<Vec<_>>(),
                chunks,
                min_y,
                min_y + height - 1,
                groups
                    .iter()
                    .map(|(step, ids)| format!(
                        "{:?}: {} nodes, {:?} points",
                        step,
                        ids.len(),
                        lattice_sizes(height, *step)
                    ))
                    .collect::<Vec<_>>()
                    .join("; ")
            );
            if !quiet {
                println!(
                    "{:<28} {:>12} {:>10} {:>8} {:>8} {:>8} {:>10} | {:>12} {:>10} {:>8} {:>8} {:>8}",
                    "kind",
                    "result pts",
                    "subnorm",
                    "NaN",
                    "+inf",
                    "-inf",
                    "zero",
                    "input vals",
                    "subnorm",
                    "NaN",
                    "+inf",
                    "-inf"
                );
                for (kind, tally) in &tallies {
                    println!(
                        "{kind:<28} {:>12} {:>10} {:>8} {:>8} {:>8} {:>10} | {:>12} {:>10} {:>8} {:>8} {:>8}",
                        tally.result.points,
                        tally.result.subnormal,
                        tally.result.nan,
                        tally.result.positive_infinity,
                        tally.result.negative_infinity,
                        tally.result.zero,
                        tally.input.points,
                        tally.input.subnormal,
                        tally.input.nan,
                        tally.input.positive_infinity,
                        tally.input.negative_infinity,
                    );
                }
            }
            println!(
                "TOTAL {name} seed {seed}: result points {result_points}, subnormal {result_subnormal}, NaN {result_nan}, +inf {result_pinf}, -inf {result_ninf}, nonzero {result_nonzero}, hash {result_hash:016x}; input values {input_values}, subnormal {input_subnormal}, NaN {input_nan}, +inf {input_pinf}, -inf {input_ninf}, nonzero {input_nonzero}, hash {input_hash:016x}"
            );
            if result_subnormal + input_subnormal == 0 {
                println!(
                    "VERDICT {name} seed {seed}: no subnormal result or input at these points; denormal flush is moot for this graph, seed and lattice sample."
                );
            } else {
                println!(
                    "VERDICT {name} seed {seed}: SUBNORMALS OBSERVED; the denormal question is live for this graph."
                );
            }

            for (kind, tally) in tallies {
                let total = grand.entry(kind).or_default();
                total.result.points += tally.result.points;
                total.result.subnormal += tally.result.subnormal;
                total.result.nan += tally.result.nan;
                total.result.positive_infinity += tally.result.positive_infinity;
                total.result.negative_infinity += tally.result.negative_infinity;
                total.result.zero += tally.result.zero;
                total.result.nonzero += tally.result.nonzero;
                total.result.hash = total
                    .result
                    .hash
                    .wrapping_mul(0x100_0000_01b3)
                    .wrapping_add(tally.result.hash);
                total.input.points += tally.input.points;
                total.input.subnormal += tally.input.subnormal;
                total.input.nan += tally.input.nan;
                total.input.positive_infinity += tally.input.positive_infinity;
                total.input.negative_infinity += tally.input.negative_infinity;
                total.input.nonzero += tally.input.nonzero;
                total.input.hash = total
                    .input
                    .hash
                    .wrapping_mul(0x100_0000_01b3)
                    .wrapping_add(tally.input.hash);
            }
            grand_chunks += chunks as u64;
            grand_points += points;
            grand_nodes += samplers.len() as u64;
        }
    }

    let mut total_result_subnormal = 0u64;
    let mut total_result_nan = 0u64;
    let mut total_result_pinf = 0u64;
    let mut total_result_ninf = 0u64;
    let mut total_input_subnormal = 0u64;
    let mut total_input_nan = 0u64;
    let mut total_input_pinf = 0u64;
    let mut total_input_ninf = 0u64;
    let mut total_result_nonzero = 0u64;
    let mut total_result_hash = 0u64;
    let mut total_input_nonzero = 0u64;
    let mut total_input_hash = 0u64;
    for tally in grand.values() {
        total_result_subnormal += tally.result.subnormal;
        total_result_nan += tally.result.nan;
        total_result_pinf += tally.result.positive_infinity;
        total_result_ninf += tally.result.negative_infinity;
        total_result_nonzero += tally.result.nonzero;
        total_result_hash = total_result_hash
            .wrapping_mul(0x100_0000_01b3)
            .wrapping_add(tally.result.hash);
        total_input_subnormal += tally.input.subnormal;
        total_input_nan += tally.input.nan;
        total_input_pinf += tally.input.positive_infinity;
        total_input_ninf += tally.input.negative_infinity;
        total_input_nonzero += tally.input.nonzero;
        total_input_hash = total_input_hash
            .wrapping_mul(0x100_0000_01b3)
            .wrapping_add(tally.input.hash);
    }
    println!("\n== grand total ==");
    println!(
        "settings {} x seeds {}, chunks {}, node samplings {}; result points {grand_points}",
        settings.len(),
        seeds.len(),
        grand_chunks,
        grand_nodes,
    );
    println!(
        "subnormal results {total_result_subnormal}; subnormal inputs {total_input_subnormal}; NaN results {total_result_nan}; NaN inputs {total_input_nan}; +inf results {total_result_pinf}; +inf inputs {total_input_pinf}; -inf results {total_result_ninf}; -inf inputs {total_input_ninf}"
    );
    println!(
        "nonzero results {total_result_nonzero} (hash {total_result_hash:016x}); nonzero inputs {total_input_nonzero} (hash {total_input_hash:016x})"
    );
    if total_result_subnormal + total_input_subnormal == 0 {
        println!(
            "GRAND VERDICT: no subnormal result or input in any sampled vanilla graph. The denormal question is moot for vanilla density graphs at these settings, seeds and chunk samples."
        );
    } else {
        println!(
            "GRAND VERDICT: subnormals observed; see the per-setting tables and do not treat the denormal question as moot."
        );
    }
    Ok(())
}
