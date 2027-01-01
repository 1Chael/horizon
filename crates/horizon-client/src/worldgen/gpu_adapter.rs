//! Host adapter for the standalone OpenCL worldgen provider (Phase 6).
//!
//! Builds a `worldgen_ocl::graph::GraphDump` from the live density registry
//! for one settings preset, starts the dispatcher provider, and registers
//! it as the process-wide `DensityBatchProvider`. Single-settings scope:
//! the registered provider serves the settings it was initialized with
//! (per-pipeline injection is Phase 6 RFC material; see patches README).

use horizon_core::density::CubicSpline;
use horizon_core::density::graph::{FunctionId, GraphNode, NoiseId};
use horizon_core::density::{
    DeclineReason, DensityBatchProvider, FillOutcome, register_density_batch_provider,
};
use horizon_core::noise::{
    DensityVolume, NoiseStack, NormalNoise, PerlinNoise, SmearedPerlinNoise,
};
use horizon_core::random::{LegacyRandom, PositionalRandom, RandomSource, XoroshiroRandom};
use horizon_world::worldgen::aquifer::{AquiferConfig, AquiferField};
use horizon_world::worldgen::density::DensityRegistry;
use horizon_world::worldgen::router::{NoiseRouter, RouterField};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::path::Path;
use std::sync::Arc;
use worldgen_ocl::graph::{DumpNode, DumpNoise, GraphDump, SplineValue, SubSpline, VolumeSpec};
use worldgen_ocl::leaves::OctaveParams;

struct LayerDump {
    offsets: [f64; 3],
    perm: [u8; 256],
    freq: f64,
    amp: f32,
    smear: Option<f64>,
}

fn perlin_layer(perlin: &PerlinNoise, freq: f64, amp: f32) -> LayerDump {
    LayerDump {
        offsets: *perlin.table().offsets(),
        perm: *perlin.table().permutations(),
        freq,
        amp,
        smear: None,
    }
}

fn replicate_normal<R: RandomSource>(
    definition: &NormalNoise,
    source: &mut R,
) -> (NoiseStack, Vec<LayerDump>)
where
    R::Positional: PositionalRandom<Source = R>,
{
    let first = source.fork_positional();
    let second = source.fork_positional();
    let mut builder = NoiseStack::builder();
    let mut layers = Vec::new();
    for octave in definition.octaves() {
        let name = octave.seed();
        let a = PerlinNoise::new(&mut first.from_hash_of(&name));
        let b = PerlinNoise::new(&mut second.from_hash_of(&name));
        let amplitude = (definition.normalization_factor() * octave.amplitude) as f32;
        layers.push(perlin_layer(&a, octave.frequency, amplitude));
        layers.push(perlin_layer(
            &b,
            octave.frequency * 1.018_126_888_217_522_7,
            amplitude,
        ));
        builder.add(Arc::new(a), octave.frequency, amplitude);
        builder.add(
            Arc::new(b),
            octave.frequency * 1.018_126_888_217_522_7,
            amplitude,
        );
    }
    (builder.build().unwrap(), layers)
}

fn manual_blended_fbm<R: RandomSource>(
    random: &mut R,
    first_octave: i32,
    smear: f64,
    amplitude_in: f64,
) -> (NoiseStack, Vec<LayerDump>) {
    let count = (1 - first_octave) as usize;
    let power = f64::from_bits(((count + 1023) as u64) << 52);
    let mut amplitude = amplitude_in / (power - 1.0);
    let mut frequency = 1.0f64;
    let mut builder = NoiseStack::builder();
    let mut layers = Vec::new();
    for _ in 0..count {
        let layer = SmearedPerlinNoise::new(random, smear * frequency);
        let table = layer.table();
        layers.push(LayerDump {
            offsets: *table.offsets(),
            perm: *table.permutations(),
            freq: frequency,
            amp: amplitude as f32,
            smear: Some(smear * frequency),
        });
        builder.add(Arc::new(layer), frequency, amplitude as f32);
        frequency /= 2.0;
        amplitude *= 2.0;
    }
    (builder.build().unwrap(), layers)
}

fn build_blended_stacks(
    def: &horizon_core::density::BlendedNoise,
    seed: i64,
    legacy: bool,
) -> [Vec<OctaveParams>; 3] {
    let smear = (684.412 * def.y_scale) * def.smear_scale_multiplier;
    let main_smear = smear / def.y_factor;
    let convert = |layers: Vec<LayerDump>| -> Vec<OctaveParams> {
        layers
            .into_iter()
            .map(|layer| OctaveParams {
                offsets: layer.offsets,
                perm: layer.perm,
                freq: layer.freq,
                amp: layer.amp,
                smear: layer.smear,
            })
            .collect()
    };
    if legacy {
        let mut rng = LegacyRandom::new(seed);
        let min = manual_blended_fbm(&mut rng, -15, smear, 0.9999847412109375).1;
        let max = manual_blended_fbm(&mut rng, -15, smear, 0.9999847412109375).1;
        let main = manual_blended_fbm(&mut rng, -7, main_smear, 12.75).1;
        [convert(min), convert(max), convert(main)]
    } else {
        let base = XoroshiroRandom::new(seed).fork_positional();
        let mut rng = base.from_hash_of("minecraft:terrain");
        let min = manual_blended_fbm(&mut rng, -15, smear, 0.9999847412109375).1;
        let max = manual_blended_fbm(&mut rng, -15, smear, 0.9999847412109375).1;
        let main = manual_blended_fbm(&mut rng, -7, main_smear, 12.75).1;
        [convert(min), convert(max), convert(main)]
    }
}

fn convert_spline(
    spline: &CubicSpline<FunctionId>,
    subsplines: &mut BTreeMap<usize, SubSpline>,
    next_sub: &mut usize,
) -> Result<SplineValue, std::io::Error> {
    match spline {
        CubicSpline::Constant(value) => Ok(SplineValue::Const(value.to_bits())),
        CubicSpline::Multipoint(_) => {
            let (coordinate, source_points) = spline.multipoint_parts().ok_or_else(|| {
                std::io::Error::other("multipoint spline did not expose its points")
            })?;
            let sub_id = *next_sub;
            *next_sub += 1;
            let mut points = Vec::new();
            for point in source_points {
                let value = convert_spline(&point.value, subsplines, next_sub)?;
                points.push((point.location.to_bits(), point.derivative.to_bits(), value));
            }
            subsplines.insert(
                sub_id,
                SubSpline {
                    coord: coordinate.index(),
                    points,
                },
            );
            Ok(SplineValue::Sub(sub_id))
        }
    }
}

fn convert_node(
    node: &GraphNode,
    subsplines: &mut BTreeMap<usize, SubSpline>,
    next_sub: &mut usize,
) -> Result<DumpNode, std::io::Error> {
    Ok(match node {
        GraphNode::Constant(v) => DumpNode::Const(v.to_bits()),
        GraphNode::Spline(spline) => match convert_spline(spline, subsplines, next_sub)? {
            SplineValue::Const(bits) => DumpNode::SplineConst(bits),
            SplineValue::Sub(id) => DumpNode::SplineSub(id),
            SplineValue::Func(id) => DumpNode::SplineSub(id),
        },
        GraphNode::Noise {
            noise,
            xz_scale,
            y_scale,
            shift_x,
            shift_y,
            shift_z,
        } => DumpNode::Noise {
            noise: (*noise).index(),
            xz_scale: xz_scale.to_bits(),
            y_scale: y_scale.to_bits(),
            shifts: [(*shift_x).index(), (*shift_y).index(), (*shift_z).index()],
        },
        GraphNode::OffsetNoise { noise, kind } => DumpNode::OffsetNoise {
            noise: (*noise).index(),
            kind: format!("{kind:?}"),
        },
        GraphNode::BlendedNoise(_) => DumpNode::BlendedNoise {
            xz_scale: 0,
            y_scale: 0,
            xz_factor: 0,
            y_factor: 0,
            smear_mult: 0,
        },
        GraphNode::EndIslands => DumpNode::EndIslands,
        GraphNode::WorldField(field) => DumpNode::WorldField(format!("{field:?}")),
        GraphNode::BlendDensity(input) => DumpNode::BlendDensity(input.index()),
        GraphNode::Reference { input, .. } => DumpNode::Reference(input.index()),
        GraphNode::Gradient {
            axis,
            tiling,
            from,
            to,
            low,
            high,
        } => DumpNode::Gradient {
            axis: *axis as usize,
            tiling: format!("{tiling:?}"),
            from: *from,
            to: *to,
            low: low.to_bits(),
            high: high.to_bits(),
        },
        GraphNode::Unary { kind, input } => DumpNode::Unary {
            kind: format!("{kind:?}"),
            input: (*input).index(),
        },
        GraphNode::Binary { kind, left, right } => DumpNode::Binary {
            kind: format!("{kind:?}"),
            left: (*left).index(),
            right: (*right).index(),
        },
        GraphNode::Round { .. } => DumpNode::Round,
        GraphNode::Power { .. } => DumpNode::Power,
        GraphNode::Clamp { input, min, max } => DumpNode::Clamp {
            input: (*input).index(),
            min: min.to_bits(),
            max: max.to_bits(),
        },
        GraphNode::Choice {
            input,
            min,
            max,
            inside,
            outside,
        } => DumpNode::Choice {
            input: (*input).index(),
            min: min.to_bits(),
            max: max.to_bits(),
            inside: (*inside).index(),
            outside: (*outside).index(),
        },
        GraphNode::Lerp {
            alpha,
            first,
            second,
        } => DumpNode::Lerp {
            alpha: (*alpha).index(),
            first: (*first).index(),
            second: (*second).index(),
        },
        GraphNode::Slice { .. } => DumpNode::Slice,
        GraphNode::Cache(input) => DumpNode::Cache(input.index()),
        GraphNode::Interpolated { input, xz, y } => DumpNode::Interpolated {
            input: (*input).index(),
            xz: *xz,
            y: *y,
        },
        GraphNode::Surface { .. } => DumpNode::Surface,
        GraphNode::IntervalSelect {
            input,
            thresholds,
            branches,
        } => DumpNode::IntervalSelect {
            input: (*input).index(),
            thresholds: thresholds.iter().map(|t| t.to_bits()).collect(),
            branches: branches.iter().map(|b| (*b).index()).collect(),
        },
        GraphNode::DistanceToPoint { .. } => DumpNode::DistanceToPoint,
        GraphNode::DomainWarp { .. } | GraphNode::Upscale { .. } => DumpNode::Bound,
    })
}

fn unsupported_gpu_nodes(
    graph: &horizon_core::density::graph::DensityGraph,
    root: FunctionId,
) -> Vec<(usize, &'static str)> {
    let mut seen = BTreeSet::new();
    let mut queue = VecDeque::from([root]);
    let mut reasons = BTreeMap::new();
    while let Some(id) = queue.pop_front() {
        if !seen.insert(id.index()) {
            continue;
        }
        let Some(node) = graph.node(id) else {
            continue;
        };
        match node {
            GraphNode::DomainWarp { .. } => {
                reasons.insert(id.index(), "DomainWarp");
            }
            GraphNode::Upscale { .. } => {
                reasons.insert(id.index(), "Upscale");
            }
            _ => {}
        }
        queue.extend(node.children());
    }
    reasons.into_iter().collect()
}

/// Build a `GpuProvider` for one (settings, seed) from in-memory
/// bundle maps.
///
/// # Errors
/// Decode/noise-replication failure, no eligible device, or provider
/// start failure.
fn build_provider(
    noises: &BTreeMap<String, String>,
    densities: &BTreeMap<String, String>,
    setting: &serde_json::Value,
    settings_name: &str,
    seed: i64,
) -> Result<Arc<GpuProvider>, Box<dyn std::error::Error + Send + Sync>> {
    let legacy = setting["legacy_random_source"].as_bool().unwrap_or(false);
    let level_min_y = setting["noise"]["min_y"].as_i64().unwrap_or(-64) as i32;
    let level_height = setting["noise"]["height"].as_i64().unwrap_or(384) as i32;
    let mut registry = DensityRegistry::from_json(noises, densities)?;
    let router = NoiseRouter::from_json(&setting["noise_router"].to_string(), &mut registry)?;
    let aquifer = setting
        .get("aquifers")
        .and_then(|v| AquiferConfig::from_json(&v.to_string(), &mut registry).ok());
    let graph = registry.graph().clone();
    let mut roots: Vec<(String, FunctionId)> = Vec::new();
    for field in RouterField::ALL {
        roots.push((format!("router.{}", field.name()), router.function(field)));
    }
    if let Some(config) = aquifer {
        for field in AquiferField::ALL {
            roots.push((format!("aquifer.{}", field.name()), config.function(field)));
        }
    }
    if std::env::var_os("WGOCL_TIMING").is_some() {
        for (name, root) in &roots {
            let mut grouped: BTreeMap<&'static str, Vec<usize>> = BTreeMap::new();
            for (node, kind) in unsupported_gpu_nodes(&graph, *root) {
                grouped.entry(kind).or_default().push(node);
            }
            if grouped.is_empty() {
                continue;
            }
            let details = grouped
                .into_iter()
                .map(|(kind, nodes)| {
                    let shown = nodes
                        .iter()
                        .take(8)
                        .map(usize::to_string)
                        .collect::<Vec<_>>();
                    let remaining = nodes.len().saturating_sub(shown.len());
                    let suffix = if remaining == 0 {
                        String::new()
                    } else {
                        format!(", +{remaining} more")
                    };
                    format!("{kind} nodes [{}{suffix}]", shown.join(", "))
                })
                .collect::<Vec<_>>()
                .join("; ");
            eprintln!("[wgoCL-timing] skip {name}: unsupported {details}");
        }
    }
    // Reachable walk.
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut queue: VecDeque<FunctionId> = roots.iter().map(|(_, id)| *id).collect();
    let mut reachable: Vec<FunctionId> = Vec::new();
    let mut noise_ids: Vec<NoiseId> = Vec::new();
    while let Some(id) = queue.pop_front() {
        if !seen.insert(id.index()) {
            continue;
        }
        reachable.push(id);
        let Some(node) = graph.node(id) else { continue };
        if let GraphNode::Noise { noise, .. } | GraphNode::OffsetNoise { noise, .. } = node
            && !noise_ids.contains(noise)
        {
            noise_ids.push(*noise);
        }
        for child in node.children() {
            queue.push_back(child);
        }
    }
    let mut subsplines: BTreeMap<usize, SubSpline> = BTreeMap::new();
    let mut next_sub = 0usize;
    let mut nodes: BTreeMap<usize, DumpNode> = BTreeMap::new();
    let mut blended_stacks: BTreeMap<usize, [Vec<OctaveParams>; 3]> = BTreeMap::new();
    for id in &reachable {
        let Some(node) = graph.node(*id) else {
            nodes.insert((*id).index(), DumpNode::Bound);
            continue;
        };
        if let GraphNode::BlendedNoise(def) = node {
            blended_stacks.insert((*id).index(), build_blended_stacks(def, seed, legacy));
            nodes.insert(
                id.index(),
                DumpNode::BlendedNoise {
                    xz_scale: def.xz_scale.to_bits(),
                    y_scale: def.y_scale.to_bits(),
                    xz_factor: def.xz_factor.to_bits(),
                    y_factor: def.y_factor.to_bits(),
                    smear_mult: def.smear_scale_multiplier.to_bits(),
                },
            );
            continue;
        }
        nodes.insert(
            (*id).index(),
            convert_node(node, &mut subsplines, &mut next_sub)?,
        );
    }
    let mut noises_out: BTreeMap<usize, DumpNoise> = BTreeMap::new();
    for noise_id in &noise_ids {
        let Some((name, definition)) = graph.noise_definition(*noise_id) else {
            continue;
        };
        let layers = replicate_noise_layers(definition, name, seed, legacy);
        noises_out.insert(
            noise_id.index(),
            DumpNoise {
                name: name.to_owned(),
                layers,
            },
        );
    }
    let dump = GraphDump {
        seed,
        settings: settings_name.to_string(),
        legacy,
        roots: roots
            .iter()
            .map(|(name, id)| (name.clone(), (*id).index()))
            .collect(),
        nodes,
        noises: noises_out,
        subsplines,
        samples: BTreeMap::new(),
        blended_stacks,
        volumes: BTreeMap::new(),
    };
    let provider = GpuProvider::start(dump, level_min_y, level_height)?;
    Ok(provider)
}

/// Initialize the global GPU density provider from a worldgen bundle.
pub fn init_from_bundle(
    bundle: &Path,
    settings_name: &str,
    seed: i64,
) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    if provider_mode() == worldgen_ocl::ProviderMode::Off {
        eprintln!("[wgoCL] WGOCL_MODE=off: GPU provider not started (CPU path)");
        return Ok(());
    }
    let read =
        |name: &str| -> Result<BTreeMap<String, String>, Box<dyn std::error::Error + Send + Sync>> {
            let text = std::fs::read_to_string(bundle.join(name))?;
            Ok(serde_json::from_str(&text)?)
        };
    let noises = read("noises.json")?;
    let densities = read("densities.json")?;
    let settings_text = read("settings.json")?;
    let setting: serde_json::Value =
        serde_json::from_str(settings_text.get(settings_name).ok_or("settings missing")?)?;
    let provider = build_provider(&noises, &densities, &setting, settings_name, seed)?;
    register_density_batch_provider(provider);
    Ok(())
}

static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Entry-point init hook (Phase 11.5): enables per-pipeline GPU
/// providers when `WGOCL_ENABLED` is `1`/`true`. Game binaries and
/// probe mains call this once at startup; pipeline builds then create
/// providers lazily via [`provider_for_data`]. Without the call (or
/// the env var) everything stays on the CPU path. Returns whether
/// GPU providers are enabled afterwards.
pub fn init_from_env() -> bool {
    let _ = horizon_world::worldgen::batch_provider::install(provider_for_data);
    match std::env::var("WGOCL_ENABLED").as_deref() {
        Ok("1") | Ok("true") => {
            ENABLED.store(true, std::sync::atomic::Ordering::SeqCst);
        }
        Ok("0") | Ok("false") => {
            ENABLED.store(false, std::sync::atomic::Ordering::SeqCst);
        }
        _ => {
            if let Some(enabled) = STARTUP_ENABLED.get() {
                ENABLED.store(*enabled, std::sync::atomic::Ordering::SeqCst);
            }
        }
    }
    gpu_pipeline_enabled()
}

/// Aggregate per-kernel stats over cached providers (Phase 12b
/// playtest tables): `(label, launches, points, enqueue_ns, device_ns)`.
#[must_use]
pub fn playtest_kernel_stats() -> Vec<(String, u64, u64, u128, u128)> {
    let Some(cache) = PROVIDER_CACHE.get() else {
        return Vec::new();
    };
    let Ok(guard) = cache.lock() else {
        return Vec::new();
    };
    let mut merged: std::collections::HashMap<String, (u64, u64, u128, u128)> =
        std::collections::HashMap::new();
    for provider in guard.values() {
        for (label, launches, points, enqueue_ns, device_ns) in provider.kernel_stats_snapshot() {
            let entry = merged.entry(label).or_default();
            entry.0 = entry.0.saturating_add(launches);
            entry.1 = entry.1.saturating_add(points);
            entry.2 = entry.2.saturating_add(enqueue_ns);
            entry.3 = entry.3.saturating_add(device_ns);
        }
    }
    let mut rows: Vec<(String, u64, u64, u128, u128)> = merged
        .into_iter()
        .map(|(label, (l, pts, enq, dev))| (label, l, pts, enq, dev))
        .collect();
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    rows
}

/// Pending async chains + transfer totals aggregated over cached
/// providers (Phase 12b): `(pending, transfer_ns, transfer_bytes)`.
#[must_use]
pub fn playtest_pending() -> (u64, u64, u64) {
    let Some(cache) = PROVIDER_CACHE.get() else {
        return (0, 0, 0);
    };
    let Ok(guard) = cache.lock() else {
        return (0, 0, 0);
    };
    let mut total = (0u64, 0u64, 0u64);
    for provider in guard.values() {
        let (pending, ns, bytes) = provider.pending_snapshot();
        total.0 = total.0.saturating_add(pending);
        total.1 = total.1.saturating_add(ns);
        total.2 = total.2.saturating_add(bytes);
    }
    total
}

/// Enable/disable every cached per-pipeline provider (`/ocl off`,
/// Phase 12b). Returns how many providers were visited.
pub fn set_all_enabled(enabled: bool) -> usize {
    let Some(cache) = PROVIDER_CACHE.get() else {
        return 0;
    };
    let Ok(guard) = cache.lock() else {
        return 0;
    };
    let mut visited = 0usize;
    for provider in guard.values() {
        provider.set_enabled(enabled);
        visited += 1;
    }
    visited
}

/// Prefetch cache byte cap (Phase 13 table display).
#[must_use]
pub fn cache_cap_bytes_for_table() -> usize {
    prefetch_cap_bytes()
}

/// Aggregate runtime stats over cached providers (Phase 13):
/// `(batches, exec_ns_total, service_ewma_ns_max, shed_sync,
/// declined_not_ready, declined_timeout)`; counts summed, EWMA max.
#[must_use]
pub fn playtest_runtime_stats() -> (u64, u64, u64, u64, u64, u64) {
    let Some(cache) = PROVIDER_CACHE.get() else {
        return (0, 0, 0, 0, 0, 0);
    };
    let Ok(guard) = cache.lock() else {
        return (0, 0, 0, 0, 0, 0);
    };
    let mut total = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for provider in guard.values() {
        let (b, exec_ns, ewma, shed, not_ready, timeout) = provider.runtime_stats_snapshot();
        total.0 = total.0.saturating_add(b);
        total.1 = total.1.saturating_add(exec_ns);
        total.2 = total.2.max(ewma);
        total.3 = total.3.saturating_add(shed);
        total.4 = total.4.saturating_add(not_ready);
        total.5 = total.5.saturating_add(timeout);
    }
    total
}

/// Aggregate cache misses + occupancy bytes over cached providers.
#[must_use]
pub fn playtest_cache_stats() -> (u64, u64) {
    let Some(cache) = PROVIDER_CACHE.get() else {
        return (0, 0);
    };
    let Ok(guard) = cache.lock() else {
        return (0, 0);
    };
    let mut total = (0u64, 0u64);
    for provider in guard.values() {
        total.0 = total.0.saturating_add(provider.cache_misses_snapshot());
        total.1 = total.1.saturating_add(provider.cache_bytes_snapshot());
    }
    total
}

/// Mean/min current CPU frequency from cpufreq sysfs, e.g.
/// `mean=3.30GHz min=3.21GHz` (Phase 16: clock context in every
/// table; `n/a` when sysfs is unavailable). Instantaneous values.
#[must_use]
pub fn cpu_freq_table() -> String {
    let mut total: u64 = 0;
    let mut count: u64 = 0;
    let mut min_khz: u64 = u64::MAX;
    if let Ok(entries) = std::fs::read_dir("/sys/devices/system/cpu/cpufreq") {
        for entry in entries.flatten() {
            if !entry.file_name().to_string_lossy().starts_with("policy") {
                continue;
            }
            if let Ok(text) = std::fs::read_to_string(entry.path().join("scaling_cur_freq"))
                && let Ok(khz) = text.trim().parse::<u64>()
            {
                total = total.saturating_add(khz);
                count = count.saturating_add(1);
                min_khz = min_khz.min(khz);
            }
        }
    }
    if count == 0 {
        return "n/a".to_string();
    }
    format!(
        "mean={:.2}GHz min={:.2}GHz",
        total as f64 / count as f64 / 1_000_000.0,
        min_khz as f64 / 1_000_000.0
    )
}

/// Program-cache counters `(load_hits, builds, corrupt_rebuilt)`
/// summed over providers (Phase 16.2 observability).
#[must_use]
pub fn playtest_cache_counters() -> (u64, u64, u64) {
    let Some(cache) = PROVIDER_CACHE.get() else {
        return (0, 0, 0);
    };
    let Ok(guard) = cache.lock() else {
        return (0, 0, 0);
    };
    let mut total = (0u64, 0u64, 0u64);
    for provider in guard.values() {
        let (hits, builds, corrupt) = provider.cache_counters_snapshot();
        total.0 = total.0.saturating_add(hits);
        total.1 = total.1.saturating_add(builds);
        total.2 = total.2.saturating_add(corrupt);
    }
    total
}

/// Drop every cached provider (clean game exit, Phase 17 B2):
/// dropping joins each dispatcher so sessions close and crash
/// sentinels are removed before the process exits.
pub fn shutdown_all_providers() {
    let Some(cache) = PROVIDER_CACHE.get() else {
        return;
    };
    let drained: Vec<_> = {
        let Ok(mut guard) = cache.lock() else {
            return;
        };
        for provider in guard.values() {
            provider.shutdown_lane();
        }
        guard.drain().map(|(_, provider)| provider).collect()
    };
    drop(drained);
}

pub fn playtest_wasted() -> u64 {
    let Some(cache) = PROVIDER_CACHE.get() else {
        return 0;
    };
    let Ok(guard) = cache.lock() else {
        return 0;
    };
    let mut total = 0u64;
    for provider in guard.values() {
        total = total.saturating_add(provider.wasted_snapshot());
    }
    total
}

/// Aggregate adapter stats over all cached per-pipeline providers
/// (Phase 12a playtest counters): counts are summed; collect/EWMA
/// averages are the max across providers (approximate); fault is
/// "any provider fault-disabled".
#[must_use]
pub fn playtest_stats() -> (u64, u64, u64, u64, u64, u64) {
    let Some(cache) = PROVIDER_CACHE.get() else {
        return (0, 0, 0, 0, 0, 0);
    };
    let Ok(guard) = cache.lock() else {
        return (0, 0, 0, 0, 0, 0);
    };
    let mut total = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    for provider in guard.values() {
        let (pre, hits, evicted, collect_ms, ewma_ms, fault) = provider.provider_stats();
        total.0 = total.0.saturating_add(pre);
        total.1 = total.1.saturating_add(hits);
        total.2 = total.2.saturating_add(evicted);
        total.3 = total.3.max(collect_ms);
        total.4 = total.4.max(ewma_ms);
        total.5 = total.5.max(fault);
    }
    total
}

/// Whether per-pipeline GPU providers are enabled (entry hook or env).
#[must_use]
pub fn gpu_pipeline_enabled() -> bool {
    ENABLED.load(std::sync::atomic::Ordering::SeqCst)
        || matches!(
            std::env::var("WGOCL_ENABLED").as_deref(),
            Ok("1") | Ok("true")
        )
}

static PROVIDER_CACHE: std::sync::OnceLock<
    std::sync::Mutex<std::collections::HashMap<(u64, i64), Arc<dyn DensityBatchProvider>>>,
> = std::sync::OnceLock::new();

/// Per-pipeline provider for one (settings, seed) pipeline (Phase
/// 11.5): cached by settings-content hash + seed, created on first
/// use. Returns `None` when GPU pipelines are not enabled, no
/// eligible device exists, or construction fails (CPU path then
/// applies unchanged).
#[must_use]
pub fn provider_for_data(
    noises: &BTreeMap<String, String>,
    densities: &BTreeMap<String, String>,
    setting_json_text: &str,
    seed: i64,
) -> Option<Arc<dyn DensityBatchProvider>> {
    if provider_mode() == worldgen_ocl::ProviderMode::Off || !gpu_pipeline_enabled() {
        // One explanatory line only when the user explicitly chose off
        // (a default-off setting stays silent). Phase 18 P8.
        if provider_mode() == worldgen_ocl::ProviderMode::Off
            && (STARTUP_MODE.get().is_some() || std::env::var_os("WGOCL_MODE").is_some())
        {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| eprintln!("[wgoCL] OpenCL worldgen off (setting); CPU path"));
        }
        return None;
    }
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    std::hash::Hash::hash(setting_json_text, &mut hasher);
    let key = (std::hash::Hasher::finish(&hasher), seed);
    let cache =
        PROVIDER_CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    if let Some(provider) = cache.lock().unwrap().get(&key) {
        return Some(provider.clone());
    }
    let setting: serde_json::Value = serde_json::from_str(setting_json_text).ok()?;
    let provider: Arc<dyn DensityBatchProvider> =
        match build_provider(noises, densities, &setting, "pipeline", seed) {
            Ok(provider) => provider,
            Err(e) => {
                use std::sync::atomic::Ordering;
                static REPORTED: std::sync::atomic::AtomicBool =
                    std::sync::atomic::AtomicBool::new(false);
                if !REPORTED.swap(true, Ordering::SeqCst) {
                    eprintln!("gpu_adapter: pipeline provider unavailable: {e}");
                }
                return None;
            }
        };
    cache.lock().unwrap().insert(key, provider.clone());
    Some(provider)
}

fn replicate_noise_layers(
    definition: &NormalNoise,
    name: &str,
    seed: i64,
    legacy: bool,
) -> Vec<OctaveParams> {
    let is_legacy_special = matches!(
        name,
        "minecraft:nether/temperature" | "minecraft:nether/vegetation"
    );
    if is_legacy_special {
        // Tables unavailable (private builder parameters); graph classified
        // unsupported for roots using these noises.
        return Vec::new();
    }
    let layers = if legacy {
        let base = LegacyRandom::new(seed).fork_positional();
        let mut source = base.from_hash_of(name);
        replicate_normal(definition, &mut source).1
    } else {
        let base = XoroshiroRandom::new(seed).fork_positional();
        let mut source = base.from_hash_of(name);
        replicate_normal(definition, &mut source).1
    };
    layers
        .into_iter()
        .map(|layer| OctaveParams {
            offsets: layer.offsets,
            perm: layer.perm,
            freq: layer.freq,
            amp: layer.amp,
            smear: layer.smear,
        })
        .collect()
}

/// Prefetch cache key: (root id, sizes, minimum, steps).
type PrefetchKey = (usize, [usize; 3], [i32; 3], [i32; 3]);

/// Bounded async look-ahead cache (Phase 11.5/13.1): entries are
/// `Pending` (feeder will submit/collect) or `Ready` (values in cache).
enum CacheEntry {
    Pending,
    Ready(Vec<f32>),
}

struct PrefetchState {
    map: std::collections::HashMap<PrefetchKey, CacheEntry>,
    order: VecDeque<PrefetchKey>,
    bytes: usize,
}

fn entry_bytes_of(key: &PrefetchKey) -> usize {
    key.1
        .iter()
        .fold(1usize, |acc, dim| acc.saturating_mul(*dim))
        .saturating_mul(4)
}

/// Prefetch entry-count cap (`WGOCL_CACHE_ENTRIES`, default 1024).
fn prefetch_cap_entries() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("WGOCL_CACHE_ENTRIES")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024)
            .max(1)
    })
}

/// Prefetch cache bound in bytes (Phase 13): `WGOCL_CACHE_MB`,
/// default 256 MB (≈650 finished 393 KB volumes).
fn prefetch_cap_bytes() -> usize {
    static CAP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *CAP.get_or_init(|| {
        let mb: usize = std::env::var("WGOCL_CACHE_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(256);
        mb.saturating_mul(1024 * 1024)
    })
}

/// One-time startup banner (Phase 12b observability): everything a
/// playtester needs to tell what the GPU path is doing.
static DEVICE_LABEL: std::sync::OnceLock<String> = std::sync::OnceLock::new();

/// Label of the device the (first) provider is using, for
/// status/F3 lines (Phase 12b). `None` until a provider starts.
#[must_use]
pub fn device_label() -> Option<&'static str> {
    DEVICE_LABEL.get().map(|s| s.as_str())
}

fn print_banner(
    cert: &worldgen_ocl::DeviceCertificate,
    mode: &worldgen_ocl::ProviderMode,
    options: &str,
) {
    static PRINTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    let _ = DEVICE_LABEL.set(format!("{} / {}", cert.platform_name, cert.device_name));
    let _ = PRINTED.get_or_init(|| {
        let mut overrides: Vec<String> = std::env::vars()
            .filter(|(key, _)| {
                key.starts_with("RUSTICL_")
                    || key.contains("HSA_OVERRIDE")
                    || key.contains("GFX")
                    || key == "OCL_ICD_VENDORS"
                    || key == "OCL_ICD_FILENAMES"
            })
            .map(|(key, value)| format!("{key}={value}"))
            .collect();
        overrides.sort();
        eprintln!(
            "[wgoCL] OpenCL worldgen ON (exact-or-off; slower than CPU on the test machine — throwaway worlds only)\n\
             [wgoCL] platform: {} ({})\n\
             [wgoCL] device: {} | driver {} | OpenCL {}\n\
             [wgoCL] mode: {:?} | options: {options} | max_wait_ms: {} | cpu_cost_ms: {}\n\
             [wgoCL] fp64: {} | compute_units: {} | global_mem_mb: {} | host_unified: {}\n\
             [wgoCL] env overrides: {}\n\
             [wgoCL] tiers: Tier0 leaves + Tier1a graph + Tier1b segmented (mono, device fill)\n\
             [wgoCL] governor: WGOCL_GUARD=off|warn|shed (default auto=shed, force=warn: lane stays on); async shed on EWMA>25ms with backlog>=32\n\
             [wgoCL] note: another OpenCL app on this GPU makes timing meaningless — close it before timing runs",
            cert.platform_name,
            cert.platform_version,
            cert.device_name,
            cert.driver_version,
            cert.device_version,
            mode,
            max_wait().as_millis(),
            cpu_cost_ms(),
            cert.capability.fp64_advertised,
            cert.compute_units,
            cert.global_mem_bytes / (1024 * 1024),
            cert.host_unified_memory,
            if overrides.is_empty() {
                "none".to_string()
            } else {
                overrides.join(", ")
            },
        );
    });
}

struct GpuProvider {
    inner: worldgen_ocl::Provider,
    dump: Arc<GraphDump>,
    roots_by_name: BTreeMap<String, usize>,
    world_field: worldgen_ocl::graph::WorldFieldFn,
    prefetch: std::sync::Mutex<PrefetchState>,
    prefetched: std::sync::atomic::AtomicU64,
    cache_hits: std::sync::atomic::AtomicU64,
    evicted: std::sync::atomic::AtomicU64,
    collect_ns: std::sync::atomic::AtomicU64,
    collect_calls: std::sync::atomic::AtomicU64,
    cache_misses: std::sync::atomic::AtomicU64,
    cache_wasted: std::sync::atomic::AtomicU64,
    provider_mode: worldgen_ocl::ProviderMode,
    cpu_push_calls: std::sync::atomic::AtomicU64,
    supported_roots: std::collections::HashMap<usize, bool>,
    feeder_tx: Vec<std::sync::mpsc::Sender<PrefetchKey>>,
    feeder_next: std::sync::atomic::AtomicUsize,
    cache_condvar: std::sync::Condvar,
}

/// Bounded-collect grace for prefetched volumes (Phase 11.5 hybrid
/// lane): workers wait at most this long for a prefetched chain,
/// then compute on CPU. `WGOCL_COLLECT_GRACE_MS`, default 3ms.
/// Operating mode from `WGOCL_MODE` (off|auto|force; default force
/// for the playtest build, Phase 12b).
static STARTUP_MODE: std::sync::OnceLock<String> = std::sync::OnceLock::new();
static STARTUP_ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

/// Apply the startup setting (Phase 17 B5: CLI / options.txt /
/// server.properties), read once. Env vars still win (dev knobs).
/// First call wins.
pub fn apply_startup_settings(enabled: bool, mode: &str) {
    let _ = STARTUP_ENABLED.set(enabled);
    let _ = STARTUP_MODE.set(mode.to_string());
}

fn provider_mode() -> worldgen_ocl::ProviderMode {
    if let Some(mode) = STARTUP_MODE.get() {
        return match mode.as_str() {
            "off" => worldgen_ocl::ProviderMode::Off,
            "force" => worldgen_ocl::ProviderMode::Force,
            _ => worldgen_ocl::ProviderMode::Auto,
        };
    }
    match std::env::var("WGOCL_MODE").as_deref() {
        Ok("off") => worldgen_ocl::ProviderMode::Off,
        Ok("auto") => worldgen_ocl::ProviderMode::Auto,
        Ok("force") => worldgen_ocl::ProviderMode::Force,
        _ => worldgen_ocl::ProviderMode::Auto,
    }
}

/// Bounded sync wait from `WGOCL_MAX_WAIT_MS` (default 50).
fn max_wait() -> std::time::Duration {
    let ms: u64 = std::env::var("WGOCL_MAX_WAIT_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(50);
    std::time::Duration::from_millis(ms)
}

/// CPU density-cost reference (ms) from `WGOCL_CPU_COST_MS`.
fn cpu_cost_ms() -> f64 {
    std::env::var("WGOCL_CPU_COST_MS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3.39)
}

/// Lane-disable latch (Phase 14 Part A hardening): set on any
/// provider panic so later fills decline to CPU immediately instead
/// of re-entering panicking code. Sticky for the session.
static LANE_DISABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

static PANIC_REPORTED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Run provider work under `catch_unwind` (Phase 14 Part A): a panic
/// disables the lane and returns `fallback`; never propagates into
/// generation workers.
fn report_provider_panic(what: &str) {
    if !PANIC_REPORTED.swap(true, std::sync::atomic::Ordering::SeqCst) {
        eprintln!("[wgoCL] provider panic in {what} — lane disabled, CPU fallback");
    }
}

fn run_guarded<T: Copy>(what: &str, fallback: T, f: impl FnOnce() -> T) -> T {
    if LANE_DISABLED.load(std::sync::atomic::Ordering::SeqCst) {
        return fallback;
    }
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(value) => value,
        Err(payload) => {
            LANE_DISABLED.store(true, std::sync::atomic::Ordering::SeqCst);
            if !PANIC_REPORTED.swap(true, std::sync::atomic::Ordering::SeqCst) {
                let message = if let Some(s) = payload.downcast_ref::<&str>() {
                    (*s).to_string()
                } else if let Some(s) = payload.downcast_ref::<String>() {
                    s.clone()
                } else {
                    "non-string panic payload".to_string()
                };
                eprintln!(
                    "[wgoCL] provider panic in {what}: {message} — lane disabled, CPU fallback"
                );
            }
            fallback
        }
    }
}

/// Remaining collect grace (`None` once expired). Never subtracts
/// durations unchecked (Phase 14 Part A crash fix).
#[must_use]
fn grace_remaining(
    grace: std::time::Duration,
    started: std::time::Instant,
) -> Option<std::time::Duration> {
    grace.checked_sub(started.elapsed())
}

/// Lock the prefetch state, tolerating poisoning (a panicked holder
/// must not cascade panics into later fills).
fn lock_prefetch(
    mutex: &std::sync::Mutex<PrefetchState>,
) -> std::sync::MutexGuard<'_, PrefetchState> {
    match mutex.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Bounded-collect grace for prefetched volumes:
/// `WGOCL_COLLECT_GRACE_MS`, default 3ms (Phase 15 sweep with the
/// cache-consume fix: 1–3ms beats 15ms; workers must not wait longer
/// than the ~3.4ms CPU density cost).
fn collect_grace() -> std::time::Duration {
    static GRACE: std::sync::OnceLock<std::time::Duration> = std::sync::OnceLock::new();
    *GRACE.get_or_init(|| {
        let ms: u64 = std::env::var("WGOCL_COLLECT_GRACE_MS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3);
        std::time::Duration::from_millis(ms)
    })
}

impl std::fmt::Debug for GpuProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GpuProvider").finish_non_exhaustive()
    }
}

impl GpuProvider {
    fn supported(&self, root_fid: usize) -> bool {
        self.supported_roots
            .get(&root_fid)
            .copied()
            .unwrap_or(false)
    }

    fn root_fid_for(&self, root: &str) -> Option<usize> {
        self.roots_by_name
            .get(&format!("router.{root}"))
            .or_else(|| self.roots_by_name.get(&format!("aquifer.{root}")))
            .copied()
    }

    fn spec_for(volume: DensityVolume) -> VolumeSpec {
        VolumeSpec {
            sizes: volume.sizes().map(usize::try_from).map(|s| s.unwrap_or(0)),
            minimum: volume.minimum(),
            steps: volume.steps(),
        }
    }

    fn prefetch_volume_inner(&self, root: &str, volume: DensityVolume) -> bool {
        use std::sync::atomic::Ordering;
        let Some(root_fid) = self.root_fid_for(root) else {
            return false;
        };
        let spec = Self::spec_for(volume);
        let key: PrefetchKey = (root_fid, spec.sizes, spec.minimum, spec.steps);
        let entry_bytes = entry_bytes_of(&key);
        // Dedup before classification: feeder-ahead calls mostly hit
        // here and must stay cheap (Phase 13).
        {
            let state = lock_prefetch(&self.prefetch);
            if state.map.contains_key(&key) {
                return true;
            }
        }
        if !self.supported(root_fid) {
            return false;
        }
        {
            let mut state = lock_prefetch(&self.prefetch);
            if state.map.contains_key(&key) {
                return true;
            }
            while !state.map.is_empty()
                && (state.map.len() >= prefetch_cap_entries()
                    || state.bytes.saturating_add(entry_bytes) > prefetch_cap_bytes())
            {
                let Some(old) = state.order.pop_front() else {
                    break;
                };
                if state.map.remove(&old).is_some() {
                    state.bytes = state.bytes.saturating_sub(entry_bytes_of(&old));
                    self.evicted.fetch_add(1, Ordering::Relaxed);
                }
            }
            state.bytes = state.bytes.saturating_add(entry_bytes);
            state.map.insert(key, CacheEntry::Pending);
            state.order.push_back(key);
        }
        self.prefetched.fetch_add(1, Ordering::Relaxed);
        // Hand off to a feeder thread (non-blocking, round-robin).
        // If the feeders are gone the entry simply never completes
        // and is evicted.
        let slot = self.feeder_next.fetch_add(1, Ordering::Relaxed) % self.feeder_tx.len().max(1);
        if let Some(tx) = self.feeder_tx.get(slot) {
            let _ = tx.send(key);
        }
        true
    }

    fn fill_volume_inner(&self, root: &str, volume: DensityVolume, out: &mut [f32]) -> FillOutcome {
        use std::sync::atomic::Ordering;
        // Experiment (Phase 13): climate roots via sync segmented fills
        // compete with final_density chains for dispatcher/device time;
        // WGOCL_SERVE_CLIMATE=0 declines them to CPU immediately.
        static SERVE_CLIMATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !*SERVE_CLIMATE
            .get_or_init(|| std::env::var("WGOCL_SERVE_CLIMATE").is_ok_and(|v| v != "0"))
            && matches!(
                root,
                "temperature" | "vegetation" | "continents" | "erosion" | "depth" | "ridges"
            )
        {
            return FillOutcome::Declined(DeclineReason::Other);
        }
        let Some(root_fid) = self.root_fid_for(root) else {
            return FillOutcome::Declined(DeclineReason::UnsupportedRoot);
        };
        // Classification pre-check: unsupported roots decline cheaply and
        // must never be submitted (a submitted unsupported root would
        // fault-poison the whole provider session).
        if !self.supported(root_fid) {
            return FillOutcome::Declined(DeclineReason::UnsupportedRoot);
        }
        let spec = Self::spec_for(volume);
        if spec.size() != out.len() {
            return FillOutcome::Declined(DeclineReason::Other);
        }
        // Async look-ahead hit (Phase 13.1 feeder): Ready entries
        // copy out immediately; Pending entries wait on the condvar
        // for at most the collect grace, then decline to CPU.
        let key: PrefetchKey = (root_fid, spec.sizes, spec.minimum, spec.steps);
        enum Hit {
            Ready(Vec<f32>),
            Pending,
            Absent,
        }
        let hit = {
            // Consuming a Ready entry removes it (Phase 15 H2): dead
            // entries previously filled the byte cap until eviction.
            let mut state = lock_prefetch(&self.prefetch);
            match state.map.remove(&key) {
                Some(CacheEntry::Ready(values)) => {
                    state.bytes = state.bytes.saturating_sub(entry_bytes_of(&key));
                    state.order.retain(|existing| existing != &key);
                    Hit::Ready(values)
                }
                Some(CacheEntry::Pending) => {
                    state.map.insert(key, CacheEntry::Pending);
                    Hit::Pending
                }
                None => Hit::Absent,
            }
        };
        match hit {
            Hit::Ready(values) => {
                if values.len() == out.len() {
                    out.copy_from_slice(&values);
                    self.cache_hits.fetch_add(1, Ordering::Relaxed);
                    return FillOutcome::Filled;
                }
                return FillOutcome::Declined(DeclineReason::Other);
            }
            Hit::Pending => {
                let started = std::time::Instant::now();
                let grace = collect_grace();
                let mut state = lock_prefetch(&self.prefetch);
                loop {
                    // Consume-on-ready: take the entry out (Phase 15 H2).
                    if matches!(state.map.get(&key), Some(CacheEntry::Ready(_)))
                        && let Some(CacheEntry::Ready(values)) = state.map.remove(&key)
                    {
                        state.bytes = state.bytes.saturating_sub(entry_bytes_of(&key));
                        state.order.retain(|existing| existing != &key);
                        drop(state);
                        self.collect_ns.fetch_add(
                            u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                            Ordering::Relaxed,
                        );
                        self.collect_calls.fetch_add(1, Ordering::Relaxed);
                        if values.len() == out.len() {
                            out.copy_from_slice(&values);
                            self.cache_hits.fetch_add(1, Ordering::Relaxed);
                            return FillOutcome::Filled;
                        }
                        return FillOutcome::Declined(DeclineReason::Other);
                    }
                    match state.map.get(&key) {
                        Some(CacheEntry::Ready(_)) => continue,
                        Some(CacheEntry::Pending) if grace_remaining(grace, started).is_some() => {
                            // checked_sub inside grace_remaining: the
                            // wait can never underflow (Phase 14 crash).
                            let remaining = grace_remaining(grace, started)
                                .unwrap_or(std::time::Duration::ZERO);
                            let (guard, _timeout) = self
                                .cache_condvar
                                .wait_timeout(state, remaining)
                                .unwrap_or_else(|poisoned| poisoned.into_inner());
                            state = guard;
                        }
                        Some(CacheEntry::Pending) => {
                            // Grace expired: CPU lane computes it; drop
                            // the entry so the feeder discards its
                            // result on completion instead of caching
                            // a volume nobody will collect.
                            state.order.retain(|existing| existing != &key);
                            state.bytes = state.bytes.saturating_sub(entry_bytes_of(&key));
                            state.map.remove(&key);
                            drop(state);
                            self.collect_ns.fetch_add(
                                u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                                Ordering::Relaxed,
                            );
                            self.collect_calls.fetch_add(1, Ordering::Relaxed);
                            return FillOutcome::Declined(DeclineReason::Timeout);
                        }
                        None => break,
                    }
                }
                // Evicted while waiting: fall through to the sync path.
            }
            Hit::Absent => {
                self.cache_misses.fetch_add(1, Ordering::Relaxed);
            }
        }
        let world_field = Arc::clone(&self.world_field);
        match self
            .inner
            .try_eval_segmented(Arc::clone(&self.dump), root_fid, &spec, world_field)
        {
            Ok(values) => {
                if values.len() == out.len() {
                    out.copy_from_slice(&values);
                    FillOutcome::Filled
                } else {
                    FillOutcome::Declined(DeclineReason::Other)
                }
            }
            Err(worldgen_ocl::SubmitError::Declined) => FillOutcome::Declined(DeclineReason::Fault),
            Err(worldgen_ocl::SubmitError::Failed(message)) => {
                if let Some(reason) = message.strip_prefix("declined: ") {
                    FillOutcome::Declined(match reason {
                        "not_ready" => DeclineReason::NotReady,
                        "timeout (max_wait exceeded)" => DeclineReason::Timeout,
                        "shed_by_governor" | "auto_off" => DeclineReason::ShedByGovernor,
                        _ => DeclineReason::Other,
                    })
                } else {
                    use std::sync::atomic::{AtomicBool, Ordering};
                    static REPORTED: AtomicBool = AtomicBool::new(false);
                    if !REPORTED.swap(true, Ordering::SeqCst) {
                        eprintln!("gpu_adapter fill_volume root={root} failed: {message}");
                    }
                    FillOutcome::Declined(DeclineReason::Fault)
                }
            }
            Err(_) => FillOutcome::Declined(DeclineReason::Fault),
        }
    }
    fn start(
        dump: GraphDump,
        level_min_y: i32,
        level_height: i32,
    ) -> Result<Arc<Self>, Box<dyn std::error::Error + Send + Sync>> {
        let loaded = worldgen_ocl::OclRuntime::try_load()?;
        let Some(runtime) = loaded else {
            eprintln!("[wgoCL] OpenCL runtime not found; CPU path");
            return Err("OpenCL runtime not found".into());
        };
        let certificates = match runtime.certificates() {
            Ok(certificates) => certificates,
            Err(e) => {
                // ICD loader present but zero platforms (no ICD files,
                // or a vendor library that failed to load). Phase 18 P8.
                eprintln!("[wgoCL] no OpenCL devices found ({e}); CPU path");
                return Err(format!("OpenCL enumeration failed: {e}").into());
            }
        };
        if certificates.is_empty() {
            eprintln!("[wgoCL] no OpenCL devices found; CPU path");
            return Err("no OpenCL devices".into());
        }
        static SKIPS_PRINTED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
        if SKIPS_PRINTED.set(()).is_ok() {
            for skipped in &certificates {
                if !skipped.capability.eligible {
                    let reasons = if skipped.capability.rejection_reasons.is_empty() {
                        "failed probe".to_string()
                    } else {
                        skipped.capability.rejection_reasons.join("; ")
                    };
                    eprintln!(
                        "[wgoCL] skip {} / {}: {}",
                        skipped.platform_name, skipped.device_name, reasons
                    );
                }
            }
        }
        let cert = certificates
            .iter()
            .find(|c| c.capability.eligible)
            .ok_or("no eligible OpenCL device")?;
        let label = format!("{} / {}", cert.platform_name, cert.device_name);
        let mode = provider_mode();
        let options = worldgen_ocl::probe::ladder_modes(cert.single_fp_config)
            .first()
            .map(|m| m.options.clone())
            .unwrap_or_default();
        print_banner(cert, &mode, &options);
        let roots_by_name: BTreeMap<String, usize> = dump
            .roots
            .iter()
            .map(|(name, id)| (name.clone(), *id))
            .collect();
        let world_field: worldgen_ocl::graph::WorldFieldFn =
            Arc::new(|kind, vol| vec![if kind == "BlendAlpha" { 1.0 } else { 0.0 }; vol.size()]);
        // Keep the first-contact driver probe in its child process, but
        // never authorize binary loads in the game process: a later
        // clCreateProgramWithBinary call crashed even after child success.
        // Runtime loading, enumeration, and session creation still happen
        // in-process before this probe.
        if let Some(cache_dir) = runtime.program_cache_dir() {
            match runtime.probe_child_first_contact(&cache_dir) {
                Ok(worldgen_ocl::ChildProbeOutcome::Validated { mode: validated }) => {
                    eprintln!("[wgoCL] first-contact probe (child): validated mode={validated}");
                }
                Ok(worldgen_ocl::ChildProbeOutcome::Unsafe { reason }) => {
                    eprintln!(
                        "[wgoCL] first-contact probe (child): UNSAFE — {reason}; GPU lane disabled"
                    );
                    return Err(format!("OpenCL first-contact probe unsafe: {reason}").into());
                }
                Ok(worldgen_ocl::ChildProbeOutcome::Unavailable) => {
                    eprintln!(
                        "[wgoCL] wgocl-probe child not found beside executable; continuing with binary cache loads disabled"
                    );
                }
                Err(e) => {
                    eprintln!(
                        "[wgoCL] first-contact probe (child) errored: {e}; continuing with binary cache loads disabled"
                    );
                }
            }
        }
        let render_duty = std::env::var("WGOCL_RENDER_DUTY")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .map_or_else(
                || {
                    let dedicated = std::env::var_os("WGOCL_PREGEN").is_some()
                        || std::env::args().any(|a| a == "--dedicated");
                    if dedicated { 1.0 } else { 0.5 }
                },
                |v| v.clamp(0.0, 1.0),
            );
        let provider = runtime.into_provider(worldgen_ocl::ProviderConfig {
            device_label: label,
            options,
            timeout: std::time::Duration::from_secs(30),
            mode,
            max_wait: max_wait(),
            cpu_cost_ms: cpu_cost_ms(),
            render_duty,
            profiling: std::env::var_os("WGOCL_TIMING").is_some(),
            program_cache_load_authorized: false,
            ..worldgen_ocl::ProviderConfig::default()
        })?;
        // Background-compile warmups for every router root (Phase 12b):
        // programs build on the dispatcher when idle; until then
        // requests decline `not_ready` to CPU instead of stalling.
        let warmup_spec = VolumeSpec {
            sizes: [16, usize::try_from(level_height.max(1)).unwrap_or(1), 16],
            minimum: [0, level_min_y, 0],
            steps: [1, 1, 1],
        };
        let dump_arc = Arc::new(dump);
        // final_density first (the hot root), then other supported
        // router roots; unsupported roots are skipped entirely.
        let mut preload_order: Vec<&String> = roots_by_name.keys().collect();
        preload_order.sort_by(|a, b| {
            let rank = |name: &str| {
                if name == "router.final_density" { 0 } else { 1 }
            };
            rank(a).cmp(&rank(b)).then_with(|| a.cmp(b))
        });
        for name in preload_order {
            let Some(fid) = roots_by_name.get(name).copied() else {
                continue;
            };
            if name.starts_with("router.")
                && worldgen_ocl::graph::segmented_unsupported_reasons(&dump_arc, fid).is_empty()
            {
                let _ = provider.preload_segmented(
                    Arc::clone(&dump_arc),
                    fid,
                    &warmup_spec,
                    Arc::clone(&world_field),
                );
            }
        }
        let feeder_count = std::env::var("WGOCL_FEEDERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(3usize)
            .max(1);
        let mut feeder_txs = Vec::new();
        let mut feeder_rxs = Vec::new();
        for _ in 0..feeder_count {
            let (tx, rx) = std::sync::mpsc::channel::<PrefetchKey>();
            feeder_txs.push(tx);
            feeder_rxs.push(rx);
        }
        let supported_roots: std::collections::HashMap<usize, bool> = dump_arc
            .roots
            .iter()
            .map(|(_, fid)| {
                (
                    *fid,
                    worldgen_ocl::graph::segmented_unsupported_reasons(&dump_arc, *fid).is_empty(),
                )
            })
            .collect();
        let me = Arc::new(Self {
            inner: provider,
            dump: dump_arc,
            roots_by_name,
            prefetch: std::sync::Mutex::new(PrefetchState {
                map: std::collections::HashMap::new(),
                order: VecDeque::new(),
                bytes: 0,
            }),
            prefetched: std::sync::atomic::AtomicU64::new(0),
            cache_hits: std::sync::atomic::AtomicU64::new(0),
            evicted: std::sync::atomic::AtomicU64::new(0),
            collect_ns: std::sync::atomic::AtomicU64::new(0),
            collect_calls: std::sync::atomic::AtomicU64::new(0),
            cache_misses: std::sync::atomic::AtomicU64::new(0),
            cache_wasted: std::sync::atomic::AtomicU64::new(0),
            provider_mode: mode,
            cpu_push_calls: std::sync::atomic::AtomicU64::new(0),
            supported_roots,
            // One shared Arc so the dispatcher can group batched requests
            // by world-field identity (Phase 11.3).
            world_field,
            feeder_tx: feeder_txs,
            feeder_next: std::sync::atomic::AtomicUsize::new(0),
            cache_condvar: std::sync::Condvar::new(),
        });
        // Feeder thread (Phase 13.1): submits prefetches and collects
        // them off the worker threads into Ready cache entries.
        // Holds only a Weak ref — exits when the provider is dropped.
        for rx in feeder_rxs {
            let weak = Arc::downgrade(&me);
            std::thread::spawn(move || feeder_loop(weak, rx));
        }
        Ok(me)
    }
}

/// Feeder loop (Phase 13.1): drain prefetch keys, submit them in one
/// burst, then collect in submission order into `Ready` entries.
/// Runs until the provider is dropped (Weak upgrade fails) or the
/// channel closes.
fn feeder_loop(weak: std::sync::Weak<GpuProvider>, rx: std::sync::mpsc::Receiver<PrefetchKey>) {
    use std::sync::atomic::Ordering;
    loop {
        let Some(provider) = weak.upgrade() else {
            return;
        };
        let mut keys: Vec<PrefetchKey> = Vec::new();
        match rx.recv_timeout(std::time::Duration::from_millis(50)) {
            Ok(first) => keys.push(first),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => return,
        }
        while keys.len() < 64 {
            match rx.try_recv() {
                Ok(key) => keys.push(key),
                Err(_) => break,
            }
        }
        let phase_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // Submit phase: only keys still Pending (eviction races are
            // honoured by re-checking under the lock).
            let mut tickets: Vec<(PrefetchKey, worldgen_ocl::SegmentedTicket)> = Vec::new();
            for key in keys {
                let still_pending = {
                    let state = lock_prefetch(&provider.prefetch);
                    matches!(state.map.get(&key), Some(CacheEntry::Pending))
                };
                if !still_pending {
                    continue;
                }
                let (root_fid, sizes, minimum, steps) = key;
                let spec = VolumeSpec {
                    sizes,
                    minimum,
                    steps,
                };
                match provider.inner.try_submit_segmented_async(
                    Arc::clone(&provider.dump),
                    root_fid,
                    &spec,
                    Arc::clone(&provider.world_field),
                ) {
                    Ok(ticket) => tickets.push((key, ticket)),
                    Err(_) => {
                        let mut state = lock_prefetch(&provider.prefetch);
                        if matches!(state.map.get(&key), Some(CacheEntry::Pending)) {
                            state.bytes = state.bytes.saturating_sub(entry_bytes_of(&key));
                            state.map.remove(&key);
                        }
                        drop(state);
                        provider.cache_condvar.notify_all();
                    }
                }
            }
            // Collect phase (blocking here is fine — this is not a worker).
            for (key, ticket) in tickets {
                match provider.inner.collect_segmented_async(ticket) {
                    Ok(values) => {
                        let mut state = lock_prefetch(&provider.prefetch);
                        if matches!(state.map.get(&key), Some(CacheEntry::Pending)) {
                            state.map.insert(key, CacheEntry::Ready(values));
                        } else {
                            // Wasted completion (Phase 15 H2): entry was
                            // evicted, timed out, or consumed already.
                            provider.cache_wasted.fetch_add(1, Ordering::Relaxed);
                        }
                        drop(state);
                        provider.cache_condvar.notify_all();
                    }
                    Err(_) => {
                        let mut state = lock_prefetch(&provider.prefetch);
                        if matches!(state.map.get(&key), Some(CacheEntry::Pending)) {
                            state.bytes = state.bytes.saturating_sub(entry_bytes_of(&key));
                            state.map.remove(&key);
                        }
                        drop(state);
                        provider.cache_condvar.notify_all();
                    }
                }
            }
        }));
        if phase_result.is_err() {
            report_provider_panic("feeder");
            LANE_DISABLED.store(true, Ordering::SeqCst);
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        let _ = Ordering::Relaxed;
    }
}

impl DensityBatchProvider for GpuProvider {
    fn prefetch_volume(&self, root: &str, volume: DensityVolume) -> bool {
        if LANE_DISABLED.load(std::sync::atomic::Ordering::SeqCst) {
            return false;
        }
        run_guarded("prefetch_volume", false, || {
            self.prefetch_volume_inner(root, volume)
        })
    }

    fn provider_stats(&self) -> (u64, u64, u64, u64, u64, u64) {
        use std::sync::atomic::Ordering;
        let calls = self.collect_calls.load(Ordering::Relaxed);
        let avg_ms_x1000 = self
            .collect_ns
            .load(Ordering::Relaxed)
            .checked_div(calls)
            .and_then(|v| v.checked_div(1000))
            .unwrap_or(0);
        let extended = self.inner.stats_extended();
        (
            self.prefetched.load(Ordering::Relaxed),
            self.cache_hits.load(Ordering::Relaxed),
            self.evicted.load(Ordering::Relaxed),
            avg_ms_x1000,
            extended.ewma_batch_ns / 1000,
            u64::from(extended.fault_disabled),
        )
    }

    fn kernel_stats_snapshot(&self) -> Vec<(String, u64, u64, u128, u128)> {
        self.inner
            .stats_extended()
            .kernel_stats
            .into_iter()
            .map(|(label, stat)| {
                (
                    label,
                    stat.launches,
                    stat.points,
                    stat.enqueue_ns,
                    stat.device_ns,
                )
            })
            .collect()
    }

    fn set_enabled(&self, enabled: bool) -> bool {
        self.inner.set_enabled(enabled)
    }

    fn cache_misses_snapshot(&self) -> u64 {
        use std::sync::atomic::Ordering;
        self.cache_misses.load(Ordering::Relaxed)
    }

    fn shutdown_lane(&self) {
        let _ = self.inner.set_enabled(false);
        self.inner.stop_lane();
    }

    fn self_check_enabled(&self) -> bool {
        self.provider_mode == worldgen_ocl::ProviderMode::Auto
    }

    fn cache_counters_snapshot(&self) -> (u64, u64, u64) {
        let s = self.inner.stats_extended();
        (s.cache_load_hits, s.cache_builds, s.cache_corrupt)
    }

    fn wasted_snapshot(&self) -> u64 {
        use std::sync::atomic::Ordering;
        self.cache_wasted.load(Ordering::Relaxed)
    }

    fn runtime_stats_snapshot(&self) -> (u64, u64, u64, u64, u64, u64) {
        let e = self.inner.stats_extended();
        (
            e.batches,
            e.exec_ns_total,
            e.service_ewma_ns,
            e.shed_sync,
            e.declined_not_ready,
            e.declined_timeout,
        )
    }

    fn cache_bytes_snapshot(&self) -> u64 {
        let state = lock_prefetch(&self.prefetch);
        u64::try_from(state.bytes).unwrap_or(u64::MAX)
    }

    fn pending_snapshot(&self) -> (u64, u64, u64) {
        let extended = self.inner.stats_extended();
        (
            extended.pending_async,
            extended.transfer_ns,
            extended.transfer_bytes,
        )
    }

    fn fill_volume(&self, root: &str, volume: DensityVolume, out: &mut [f32]) -> FillOutcome {
        // Push the measured CPU density cost to the governor
        // (Phase 17 B1), throttled: every 256 fills.
        if self
            .cpu_push_calls
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            .is_multiple_of(256)
            && let Some(ms) = horizon_core::density::cpu_cost_ms_snapshot()
        {
            self.inner.set_cpu_cost_ms(ms);
        }
        if LANE_DISABLED.load(std::sync::atomic::Ordering::SeqCst) {
            return FillOutcome::Declined(DeclineReason::Fault);
        }
        // Lane off (guard/calibrator/user): decline without submitting
        // or walking classification — zero dispatcher overhead.
        if !self.inner.is_enabled() {
            let faulted = self.inner.stats_extended().fault_disabled;
            return FillOutcome::Declined(if faulted {
                DeclineReason::Fault
            } else {
                DeclineReason::ShedByGovernor
            });
        }
        run_guarded(
            "fill_volume",
            FillOutcome::Declined(DeclineReason::Fault),
            || self.fill_volume_inner(root, volume, out),
        )
    }
}

/// Per-thread CPU accounting (Phase 15 H1): delta of utime+stime
/// from `/proc/self/task/*/stat` since the previous call, top
/// threads by %. CLK_TCK assumed 100 (x86_64 Linux).
pub fn thread_cpu_table() -> String {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;
    static PREV: OnceLock<Mutex<HashMap<u32, (u64, Instant)>>> = OnceLock::new();
    let prev = PREV.get_or_init(|| Mutex::new(HashMap::new()));
    let now = Instant::now();
    let mut current: Vec<(u32, String, u64)> = Vec::new();
    if let Ok(entries) = std::fs::read_dir("/proc/self/task") {
        for entry in entries.flatten() {
            let Ok(stat) = std::fs::read_to_string(entry.path().join("stat")) else {
                continue;
            };
            let Some(close) = stat.rfind(')') else {
                continue;
            };
            let comm = stat
                .split('(')
                .nth(1)
                .and_then(|s| s.split(')').next())
                .unwrap_or("?")
                .to_string();
            let rest: Vec<&str> = stat[close + 1..].split_whitespace().collect();
            let utime: u64 = rest.get(11).and_then(|v| v.parse().ok()).unwrap_or(0);
            let stime: u64 = rest.get(12).and_then(|v| v.parse().ok()).unwrap_or(0);
            let tid: u32 = entry.file_name().to_string_lossy().parse().unwrap_or(0);
            current.push((tid, comm, utime.saturating_add(stime)));
        }
    }
    let mut rows: Vec<(f64, u32, String)> = Vec::new();
    let mut guard = prev.lock().unwrap_or_else(|e| e.into_inner());
    for (tid, comm, ticks) in &current {
        if let Some((prev_ticks, prev_at)) = guard.get(tid) {
            let dt = now.duration_since(*prev_at).as_secs_f64();
            if dt > 0.05 {
                let dcpu = ticks.saturating_sub(*prev_ticks) as f64 / 100.0;
                rows.push((dcpu / dt * 100.0, *tid, comm.clone()));
            }
        }
    }
    guard.clear();
    for (tid, _comm, ticks) in &current {
        guard.insert(*tid, (*ticks, now));
    }
    drop(guard);
    rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
    rows.truncate(8);
    if rows.is_empty() {
        return "warming up".to_string();
    }
    rows.iter()
        .map(|(pct, tid, comm)| format!("{comm}#{tid}={pct:.0}%"))
        .collect::<Vec<_>>()
        .join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use horizon_core::density::graph::{UpscaleAxis, UpscaleMode};

    #[test]
    fn grace_remaining_expired_is_none() {
        // Phase 14 Part A regression: elapsed far past the grace must
        // yield None, never an underflowing Duration subtraction.
        let started = std::time::Instant::now()
            .checked_sub(std::time::Duration::from_secs(3600))
            .expect("monotonic base supports 1h ago in tests");
        assert_eq!(
            grace_remaining(std::time::Duration::from_millis(3), started),
            None
        );
        assert_eq!(grace_remaining(std::time::Duration::ZERO, started), None);
    }

    #[test]
    fn grace_remaining_fresh_is_some() {
        let started = std::time::Instant::now();
        let remaining = grace_remaining(std::time::Duration::from_secs(30), started)
            .expect("fresh start must have remaining grace");
        assert!(remaining <= std::time::Duration::from_secs(30));
        assert!(remaining > std::time::Duration::from_secs(29));
    }

    #[test]
    fn guarded_panic_disables_lane() {
        // A panicking provider closure must degrade to the fallback
        // and latch the lane off (Phase 14 Part A hardening). This
        // test runs last-to-latch in its binary: other tests here do
        // not touch the lane.
        assert!(!LANE_DISABLED.load(std::sync::atomic::Ordering::SeqCst));
        let outcome: FillOutcome = run_guarded(
            "test_fill",
            FillOutcome::Declined(DeclineReason::Fault),
            || panic!("injected provider panic"),
        );
        assert_eq!(outcome, FillOutcome::Declined(DeclineReason::Fault));
        assert!(LANE_DISABLED.load(std::sync::atomic::Ordering::SeqCst));
        // While latched, the closure must not run again.
        let outcome2: FillOutcome = run_guarded(
            "test_fill_again",
            FillOutcome::Declined(DeclineReason::Fault),
            || -> FillOutcome { panic!("must not run while latched") },
        );
        assert_eq!(outcome2, FillOutcome::Declined(DeclineReason::Fault));
    }

    #[test]
    fn unsupported_graph_diagnostic_names_warp_and_upscale_nodes() {
        let mut graph = horizon_core::density::graph::DensityGraph::new();
        let value = graph
            .insert(GraphNode::Constant(0.0))
            .expect("constant graph node");
        let warp = graph
            .insert(GraphNode::DomainWarp {
                input: value,
                offsets: [value; 3],
            })
            .expect("domain warp graph node");
        let root = graph
            .insert(GraphNode::Upscale {
                input: warp,
                axes: [UpscaleAxis {
                    mode: UpscaleMode::NearestNeighbor,
                    cell_size: 4,
                }; 3],
            })
            .expect("upscale graph node");

        assert_eq!(
            unsupported_gpu_nodes(&graph, root),
            vec![(warp.index(), "DomainWarp"), (root.index(), "Upscale")]
        );
    }
}
