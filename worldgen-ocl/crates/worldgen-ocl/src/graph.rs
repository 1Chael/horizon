//! Tier 1 density-graph compiler (Phase 4): production graph dump ->
//! `OpenCL` C kernel + host evaluation.
//!
//! The graph kernel evaluates one root pointwise in f32 (production sampler
//! arithmetic), with f64 coordinate reduction in-kernel for noise leaves
//! (mirroring production `coordinates()`), which requires an FP64-capable
//! device for roots containing noise nodes. Roots reaching unsupported
//! nodes (`Interpolated`, `WorldField`, `EndIslands`, `Log`, `Power`,
//! `Round`, `Slice`, `Surface`, `DistanceToPoint`, `BlendedNoise` stacks
//! whose tables are not in the dump) are classified unsupported with
//! reasons and never approximated.

use crate::error::{Error, Result};
use crate::exec::{self, Buffer};
use crate::leaves::OctaveParams;
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::Arc;

const FLAGS_IN_GRAPH: u64 = crate::ffi::CL_MEM_READ_ONLY;

const JSEM_SOURCE: &str = include_str!("../../../kernels/jsem.cl");
const LEAVES_SOURCE: &str = include_str!("../../../kernels/leaves.cl");

/// One dumped noise (name + octave layers with tables).
#[derive(Debug, Clone)]
pub struct DumpNoise {
    /// Registry name.
    pub name: String,
    /// Octave layers (empty = tables unavailable, e.g. legacy nether biome).
    pub layers: Vec<OctaveParams>,
}

/// A dumped spline subtree value reference.
#[derive(Debug, Clone, Copy)]
pub enum SplineValue {
    /// Constant f32 bits.
    Const(u32),
    /// Function reference (graph temp).
    Func(usize),
    /// Nested subspline id.
    Sub(usize),
}

/// One multipoint spline subtree from the dump.
#[derive(Debug, Clone)]
pub struct SubSpline {
    /// Coordinate function id.
    pub coord: usize,
    /// (location bits, derivative bits, value) in definition order.
    pub points: Vec<(u32, u32, SplineValue)>,
}

/// One graph node from the dump.
#[derive(Debug, Clone)]
pub enum DumpNode {
    /// Constant f32 bits.
    Const(u32),
    /// Spline: `None` = constant spline (value in `spline_const`), else sub id.
    SplineConst(u32),
    /// Multipoint spline by subspline id.
    SplineSub(usize),
    /// Maths noise with shifts.
    Noise {
        /// Noise index into `noises`.
        noise: usize,
        /// xz scale f64 bits.
        xz_scale: u64,
        /// y scale f64 bits.
        y_scale: u64,
        /// Shift function ids (x, y, z).
        shifts: [usize; 3],
    },
    /// Offset noise kind: `"Shift"` | `"ShiftA"` | `"ShiftB"`.
    OffsetNoise {
        /// Noise index.
        noise: usize,
        /// Kind name as dumped.
        kind: String,
    },
    /// Blended noise node (five f64 params as bits, in dump order); stacks
    /// live in `blended_stacks`.
    BlendedNoise {
        /// `xz_scale` bits.
        xz_scale: u64,
        /// `y_scale` bits.
        y_scale: u64,
        /// `xz_factor` bits.
        xz_factor: u64,
        /// `y_factor` bits.
        y_factor: u64,
        /// `smear_mult` bits.
        smear_mult: u64,
    },
    /// End islands (unsupported in Tier 1a).
    EndIslands,
    /// World field name as dumped (unsupported in Tier 1a).
    WorldField(String),
    /// Blend-density wrapper (transparent only with no blender; host-declined otherwise).
    BlendDensity(usize),
    /// Reference (transparent).
    Reference(usize),
    /// Gradient.
    Gradient {
        /// Axis 0/1/2.
        axis: usize,
        /// Tiling mode name as dumped.
        tiling: String,
        /// From coordinate.
        from: i32,
        /// To coordinate.
        to: i32,
        /// From-value f32 bits.
        low: u32,
        /// To-value f32 bits.
        high: u32,
    },
    /// Unary op by dumped kind name.
    Unary {
        /// Kind name (Abs, Square, ...).
        kind: String,
        /// Input function id.
        input: usize,
    },
    /// Binary op by dumped kind name.
    Binary {
        /// Kind name (Add, Multiply, ...).
        kind: String,
        /// Left function id.
        left: usize,
        /// Right function id.
        right: usize,
    },
    /// Round (unsupported in Tier 1a).
    Round,
    /// Power (unsupported).
    Power,
    /// Clamp.
    Clamp {
        /// Input function id.
        input: usize,
        /// Min f32 bits.
        min: u32,
        /// Max f32 bits.
        max: u32,
    },
    /// Choice (range conditional).
    Choice {
        /// Input function id.
        input: usize,
        /// Min f32 bits.
        min: u32,
        /// Max f32 bits.
        max: u32,
        /// Inside function id.
        inside: usize,
        /// Outside function id.
        outside: usize,
    },
    /// Lerp.
    Lerp {
        /// Alpha function id.
        alpha: usize,
        /// First function id.
        first: usize,
        /// Second function id.
        second: usize,
    },
    /// Slice (unsupported in Tier 1a).
    Slice,
    /// Cache (transparent memo).
    Cache(usize),
    /// Interpolated (Tier 1b).
    Interpolated {
        /// Input function id.
        input: usize,
        /// XZ cell size.
        xz: i32,
        /// Y cell size.
        y: i32,
    },
    /// Surface (unsupported: sequential search).
    Surface,
    /// Interval select.
    IntervalSelect {
        /// Input function id.
        input: usize,
        /// Threshold f32 bits.
        thresholds: Vec<u32>,
        /// Branch function ids.
        branches: Vec<usize>,
    },
    /// Distance to point (unsupported in Tier 1a).
    DistanceToPoint,
    /// Bound/precompiled input (value unavailable to the dump).
    Bound,
}

/// One seed+settings section of a graph dump.
#[derive(Debug, Clone, Default)]
pub struct GraphDump {
    /// World seed.
    pub seed: i64,
    /// Settings name (`minecraft:overworld` etc).
    pub settings: String,
    /// Legacy random source flag.
    pub legacy: bool,
    /// (root name, function id) in dump order.
    pub roots: Vec<(String, usize)>,
    /// Nodes by function id.
    pub nodes: BTreeMap<usize, DumpNode>,
    /// Noises by index.
    pub noises: BTreeMap<usize, DumpNoise>,
    /// Subsplines by id.
    pub subsplines: BTreeMap<usize, SubSpline>,
    /// Oracle samples per root name: (position, expected f32 bits).
    pub samples: BTreeMap<String, Vec<([i32; 3], u32)>>,
    /// Blended-noise stacks per node id: [min, max, main] octave layers.
    pub blended_stacks: BTreeMap<usize, [Vec<OctaveParams>; 3]>,
    /// Dumped block volumes by header key (expected f32 bits in flat order).
    pub volumes: BTreeMap<String, Vec<u32>>,
}

impl GraphDump {
    fn children_of(node: &DumpNode) -> Vec<usize> {
        match node {
            DumpNode::Const(_)
            | DumpNode::SplineConst(_)
            | DumpNode::EndIslands
            | DumpNode::WorldField(_)
            | DumpNode::Bound
            | DumpNode::Round
            | DumpNode::Power
            | DumpNode::Slice
            | DumpNode::Surface
            | DumpNode::DistanceToPoint
            | DumpNode::SplineSub(_)
            | DumpNode::OffsetNoise { .. }
            | DumpNode::Gradient { .. }
            | DumpNode::BlendedNoise { .. } => Vec::new(),
            DumpNode::Noise { shifts, .. } => shifts.to_vec(),
            DumpNode::BlendDensity(i)
            | DumpNode::Reference(i)
            | DumpNode::Cache(i)
            | DumpNode::Interpolated { input: i, .. } => vec![*i],
            DumpNode::Unary { input, .. } | DumpNode::Clamp { input, .. } => vec![*input],
            DumpNode::Binary { left, right, .. } => vec![*left, *right],
            DumpNode::Choice {
                input,
                inside,
                outside,
                ..
            } => vec![*input, *inside, *outside],
            DumpNode::Lerp {
                alpha,
                first,
                second,
            } => vec![*alpha, *first, *second],
            DumpNode::IntervalSelect {
                input, branches, ..
            } => {
                let mut v = vec![*input];
                v.extend(branches.iter().copied());
                v
            }
        }
    }

    fn spline_children(&self, node: &DumpNode, out: &mut Vec<usize>) {
        // Collect function ids referenced by a spline subtree.
        fn collect(
            dump: &GraphDump,
            value: &SplineValue,
            out: &mut Vec<usize>,
            seen: &mut BTreeSet<usize>,
        ) {
            match value {
                SplineValue::Const(_) => {}
                SplineValue::Func(id) => out.push(*id),
                SplineValue::Sub(id) => {
                    if seen.insert(*id) {
                        if let Some(sub) = dump.subsplines.get(id) {
                            out.push(sub.coord);
                            for (_, _, v) in &sub.points {
                                collect(dump, v, out, seen);
                            }
                        }
                    }
                }
            }
        }
        let mut seen = BTreeSet::new();
        if let DumpNode::SplineSub(id) = node {
            if let Some(sub) = self.subsplines.get(id) {
                out.push(sub.coord);
                for (_, _, v) in &sub.points {
                    collect(self, v, out, &mut seen);
                }
            }
        }
    }

    /// Reachable function ids from a root (including spline references).
    #[must_use]
    pub fn reachable(&self, root: usize) -> BTreeSet<usize> {
        let mut seen = BTreeSet::new();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if let Some(node) = self.nodes.get(&id) {
                stack.extend(Self::children_of(node));
                let mut extra = Vec::new();
                self.spline_children(node, &mut extra);
                stack.extend(extra);
            }
        }
        seen
    }

    /// Unsupported reasons for a root (empty = supported pointwise Tier 1a).
    #[must_use]
    pub fn unsupported_reasons(&self, root: usize) -> Vec<String> {
        let mut reasons = Vec::new();
        for id in self.reachable(root) {
            let Some(node) = self.nodes.get(&id) else {
                reasons.push(format!("node {id} bound/missing"));
                continue;
            };
            match node {
                DumpNode::Interpolated { .. } => {
                    reasons.push(format!("node {id} interpolated (Tier 1b)"));
                }
                DumpNode::WorldField(name) => reasons.push(format!("node {id} worldfield {name}")),
                DumpNode::EndIslands => reasons.push(format!("node {id} endislands")),
                DumpNode::BlendedNoise { .. } => {
                    let ok = self
                        .blended_stacks
                        .get(&id)
                        .is_some_and(|stacks| stacks.iter().all(|s| !s.is_empty()));
                    if !ok {
                        reasons.push(format!("node {id} blendednoise (tables not in dump)"));
                    }
                }
                DumpNode::Round => reasons.push(format!("node {id} round")),
                DumpNode::Power => reasons.push(format!("node {id} power")),
                DumpNode::Slice => reasons.push(format!("node {id} slice")),
                DumpNode::Surface => reasons.push(format!("node {id} surface")),
                DumpNode::DistanceToPoint => reasons.push(format!("node {id} distancetopoint")),
                DumpNode::Bound => reasons.push(format!("node {id} bound")),
                DumpNode::Unary { kind, .. } if kind == "Log" => {
                    reasons.push(format!("node {id} unary Log"));
                }
                DumpNode::Noise { noise, .. } | DumpNode::OffsetNoise { noise, .. } => {
                    match self.noises.get(noise) {
                        Some(dump_noise) if dump_noise.layers.is_empty() => {
                            reasons.push(format!("node {id} noise {noise} tables unavailable"));
                        }
                        Some(_) => {}
                        None => reasons.push(format!("node {id} noise {noise} missing")),
                    }
                }
                _ => {}
            }
        }
        reasons.sort();
        reasons.dedup();
        reasons
    }
}

fn hex_parse<T>(token: &str) -> std::result::Result<T, String>
where
    T: HexParse,
{
    T::parse_hex(token)
}

trait HexParse: Sized {
    fn parse_hex(token: &str) -> std::result::Result<Self, String>;
}

impl HexParse for u64 {
    fn parse_hex(token: &str) -> std::result::Result<Self, String> {
        u64::from_str_radix(token, 16).map_err(|e| e.to_string())
    }
}
impl HexParse for u32 {
    fn parse_hex(token: &str) -> std::result::Result<Self, String> {
        u32::from_str_radix(token, 16).map_err(|e| e.to_string())
    }
}
impl HexParse for i64 {
    fn parse_hex(token: &str) -> std::result::Result<Self, String> {
        token.parse::<i64>().map_err(|e| e.to_string())
    }
}

fn tok_or<'a>(parts: &[&'a str], index: usize, fallback: &'a str) -> &'a str {
    parts.get(index).copied().unwrap_or(fallback)
}

/// Parse a whole graph-dump file (multiple seed/settings sections).
///
/// # Errors
/// Malformed line or unknown record kind.
#[expect(
    clippy::too_many_lines,
    reason = "single-pass dump parser; splitting would scatter section state"
)]
pub fn parse_dump(text: &str) -> std::result::Result<Vec<GraphDump>, String> {
    let mut dumps: Vec<GraphDump> = Vec::new();
    let mut current: Option<GraphDump> = None;
    let mut spline_consts: std::collections::BTreeMap<usize, u32> =
        std::collections::BTreeMap::new();
    let mut current_volume_key: Option<String> = None;
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        let Some(first) = parts.first().copied() else {
            continue;
        };
        match first {
            "seed" => {
                if let Some(done) = current.take() {
                    dumps.push(done);
                }
                let seed: i64 = tok_or(&parts, 1, "0").parse().map_err(|_| "bad seed")?;
                current = Some(GraphDump {
                    seed,
                    settings: tok_or(&parts, 3, "").to_string(),
                    legacy: tok_or(&parts, 5, "0") == "1",
                    ..GraphDump::default()
                });
            }
            "root" => {
                let dump = current.as_mut().ok_or("root before seed")?;
                let id: usize = tok_or(&parts, 2, "0").parse().map_err(|_| "bad root id")?;
                dump.roots.push((tok_or(&parts, 1, "").to_string(), id));
            }
            "noise" => {
                let dump = current.as_mut().ok_or("noise before seed")?;
                let idx: usize = tok_or(&parts, 1, "0").parse().map_err(|_| "bad noise id")?;
                dump.noises.entry(idx).or_insert_with(|| DumpNoise {
                    name: tok_or(&parts, 2, "").to_string(),
                    layers: Vec::new(),
                });
            }
            "layer" => {
                let dump = current.as_mut().ok_or("layer before seed")?;
                let nidx: usize = tok_or(&parts, 1, "0")
                    .parse()
                    .map_err(|_| "bad layer noise")?;
                let mut perm = [0u8; 256];
                let hex = tok_or(&parts, 8, "");
                for (i, pair) in hex.as_bytes().chunks(2).enumerate() {
                    let byte = u8::from_str_radix(
                        std::str::from_utf8(pair).map_err(|e| e.to_string())?,
                        16,
                    )
                    .map_err(|e| e.to_string())?;
                    if let Some(slot) = perm.get_mut(i) {
                        *slot = byte;
                    }
                }
                let layer = OctaveParams {
                    offsets: [
                        f64::from_bits(hex_parse::<u64>(tok_or(&parts, 5, "0"))?),
                        f64::from_bits(hex_parse::<u64>(tok_or(&parts, 6, "0"))?),
                        f64::from_bits(hex_parse::<u64>(tok_or(&parts, 7, "0"))?),
                    ],
                    perm,
                    freq: f64::from_bits(hex_parse::<u64>(tok_or(&parts, 3, "0"))?),
                    amp: f32::from_bits(hex_parse::<u32>(tok_or(&parts, 4, "0"))?),
                    smear: None,
                };
                if let Some(noise) = dump.noises.get_mut(&nidx) {
                    noise.layers.push(layer);
                }
            }
            "subspline" => {
                let dump = current.as_mut().ok_or("subspline before seed")?;
                let id: usize = tok_or(&parts, 1, "0")
                    .parse()
                    .map_err(|_| "bad subspline")?;
                let coord: usize = tok_or(&parts, 3, "0").parse().map_err(|_| "bad coord")?;
                dump.subsplines.insert(
                    id,
                    SubSpline {
                        coord,
                        points: Vec::new(),
                    },
                );
            }
            "spoint" => {
                let dump = current.as_mut().ok_or("spoint before seed")?;
                let sub_id: usize = tok_or(&parts, 1, "0").parse().map_err(|_| "bad spoint")?;
                let loc: u32 = hex_parse(tok_or(&parts, 3, "0"))?;
                let deriv: u32 = hex_parse(tok_or(&parts, 4, "0"))?;
                let value = match tok_or(&parts, 5, "") {
                    "const" => SplineValue::Const(hex_parse(tok_or(&parts, 6, "0"))?),
                    "func" => {
                        SplineValue::Func(tok_or(&parts, 6, "0").parse().map_err(|_| "bad func")?)
                    }
                    "sub" => {
                        SplineValue::Sub(tok_or(&parts, 6, "0").parse().map_err(|_| "bad sub")?)
                    }
                    other => return Err(format!("bad spoint kind {other}")),
                };
                if let Some(sub) = dump.subsplines.get_mut(&sub_id) {
                    sub.points.push((loc, deriv, value));
                }
            }
            "blendedstack" => {
                let dump = current.as_mut().ok_or("blendedstack before seed")?;
                let node_id: usize = tok_or(&parts, 1, "0")
                    .parse()
                    .map_err(|_| "bad blendedstack fid")?;
                let entry = dump
                    .blended_stacks
                    .entry(node_id)
                    .or_insert_with(|| [Vec::new(), Vec::new(), Vec::new()]);
                let _ = entry;
            }
            "blayer" => {
                let dump = current.as_mut().ok_or("blayer before seed")?;
                let node_id: usize = tok_or(&parts, 1, "0")
                    .parse()
                    .map_err(|_| "bad blayer fid")?;
                let stack_idx = match tok_or(&parts, 2, "") {
                    "min" => 0usize,
                    "max" => 1usize,
                    "main" => 2usize,
                    _ => return Err("bad blended stack name".to_string()),
                };
                let mut perm = [0u8; 256];
                let hex = tok_or(&parts, 10, "");
                for (i, pair) in hex.as_bytes().chunks(2).enumerate() {
                    let byte = u8::from_str_radix(
                        std::str::from_utf8(pair).map_err(|e| e.to_string())?,
                        16,
                    )
                    .map_err(|e| e.to_string())?;
                    if let Some(slot) = perm.get_mut(i) {
                        *slot = byte;
                    }
                }
                let layer = OctaveParams {
                    offsets: [
                        f64::from_bits(hex_parse::<u64>(tok_or(&parts, 7, "0"))?),
                        f64::from_bits(hex_parse::<u64>(tok_or(&parts, 8, "0"))?),
                        f64::from_bits(hex_parse::<u64>(tok_or(&parts, 9, "0"))?),
                    ],
                    perm,
                    freq: f64::from_bits(hex_parse::<u64>(tok_or(&parts, 4, "0"))?),
                    amp: f32::from_bits(hex_parse::<u32>(tok_or(&parts, 5, "0"))?),
                    smear: Some(f64::from_bits(hex_parse::<u64>(tok_or(&parts, 6, "0"))?)),
                };
                let entry = dump
                    .blended_stacks
                    .entry(node_id)
                    .or_insert_with(|| [Vec::new(), Vec::new(), Vec::new()]);
                if let Some(stack) = entry.get_mut(stack_idx) {
                    stack.push(layer);
                }
            }
            "volume" => {
                let dump = current.as_mut().ok_or("volume before seed")?;
                let key = tok_or(&parts, 1, "").to_string();
                dump.volumes.insert(key, Vec::new());
                current_volume_key = Some(tok_or(&parts, 1, "").to_string());
            }
            "vol" | "latvol" => {
                let bits: u32 = hex_parse(tok_or(&parts, 2, "0"))?;
                if let (Some(dump), Some(key)) = (current.as_mut(), current_volume_key.as_ref()) {
                    if let Some(values) = dump.volumes.get_mut(key) {
                        values.push(bits);
                    }
                }
            }
            "N" => {
                let dump = current.as_mut().ok_or("node before seed")?;
                let id: usize = tok_or(&parts, 1, "0").parse().map_err(|_| "bad node id")?;
                let node = parse_node(&parts, &spline_consts)?;
                dump.nodes.insert(id, node);
            }
            "sample" => {
                let dump = current.as_mut().ok_or("sample before seed")?;
                let pos = [
                    tok_or(&parts, 2, "0")
                        .parse::<i32>()
                        .map_err(|_| "bad sample x")?,
                    tok_or(&parts, 3, "0")
                        .parse::<i32>()
                        .map_err(|_| "bad sample y")?,
                    tok_or(&parts, 4, "0")
                        .parse::<i32>()
                        .map_err(|_| "bad sample z")?,
                ];
                let bits: u32 = hex_parse(tok_or(&parts, 5, "0"))?;
                dump.samples
                    .entry(tok_or(&parts, 1, "").to_string())
                    .or_default()
                    .push((pos, bits));
            }
            "spline" if tok_or(&parts, 2, "") == "const" => {
                if let (Ok(id), Ok(bits)) = (
                    tok_or(&parts, 1, "0").parse::<usize>(),
                    hex_parse::<u32>(tok_or(&parts, 3, "0")),
                ) {
                    spline_consts.insert(id, bits);
                }
            }
            _ => {}
        }
    }
    if let Some(done) = current.take() {
        dumps.push(done);
    }
    Ok(dumps)
}
#[expect(
    clippy::too_many_lines,
    reason = "one arm per node kind; splitting would scatter the encoding"
)]
fn parse_node(
    parts: &[&str],
    spline_consts: &std::collections::BTreeMap<usize, u32>,
) -> std::result::Result<DumpNode, String> {
    let kind = tok_or(parts, 2, "");
    let num = |i: usize| -> std::result::Result<usize, String> {
        tok_or(parts, i, "0")
            .parse()
            .map_err(|_| "bad node ref".to_string())
    };
    let i32v = |i: usize| -> std::result::Result<i32, String> {
        tok_or(parts, i, "0")
            .parse()
            .map_err(|_| "bad i32".to_string())
    };
    Ok(match kind {
        "const" => DumpNode::Const(hex_parse(tok_or(parts, 3, "0"))?),
        "spline" => {
            if tok_or(parts, 3, "") == "const" {
                let id: usize = tok_or(parts, 1, "0").parse().map_err(|_| "bad spline id")?;
                DumpNode::SplineConst(spline_consts.get(&id).copied().unwrap_or(0))
            } else if tok_or(parts, 3, "") == "sub" {
                DumpNode::SplineSub(num(4)?)
            } else {
                DumpNode::SplineConst(0)
            }
        }
        "noise" => DumpNode::Noise {
            noise: num(3)?,
            xz_scale: hex_parse(tok_or(parts, 4, "0"))?,
            y_scale: hex_parse(tok_or(parts, 5, "0"))?,
            shifts: [num(6)?, num(7)?, num(8)?],
        },
        "offsetnoise" => DumpNode::OffsetNoise {
            noise: num(3)?,
            kind: tok_or(parts, 4, "").to_string(),
        },
        "blendednoise" => DumpNode::BlendedNoise {
            xz_scale: hex_parse(tok_or(parts, 3, "0"))?,
            y_scale: hex_parse(tok_or(parts, 4, "0"))?,
            xz_factor: hex_parse(tok_or(parts, 5, "0"))?,
            y_factor: hex_parse(tok_or(parts, 6, "0"))?,
            smear_mult: hex_parse(tok_or(parts, 7, "0"))?,
        },
        "endislands" => DumpNode::EndIslands,
        "worldfield" => DumpNode::WorldField(tok_or(parts, 3, "").to_string()),
        "blenddensity" => DumpNode::BlendDensity(num(3)?),
        "reference" => DumpNode::Reference(num(3)?),
        "gradient" => DumpNode::Gradient {
            axis: match tok_or(parts, 3, "x") {
                "y" => 1,
                "z" => 2,
                _ => 0,
            },
            tiling: tok_or(parts, 4, "").to_string(),
            from: i32v(5)?,
            to: i32v(6)?,
            low: hex_parse(tok_or(parts, 7, "0"))?,
            high: hex_parse(tok_or(parts, 8, "0"))?,
        },
        "unary" => DumpNode::Unary {
            kind: tok_or(parts, 3, "").to_string(),
            input: num(4)?,
        },
        "binary" => DumpNode::Binary {
            kind: tok_or(parts, 3, "").to_string(),
            left: num(4)?,
            right: num(5)?,
        },
        "round" => DumpNode::Round,
        "power" => DumpNode::Power,
        "clamp" => DumpNode::Clamp {
            input: num(3)?,
            min: hex_parse(tok_or(parts, 4, "0"))?,
            max: hex_parse(tok_or(parts, 5, "0"))?,
        },
        "choice" => DumpNode::Choice {
            input: num(3)?,
            min: hex_parse(tok_or(parts, 4, "0"))?,
            max: hex_parse(tok_or(parts, 5, "0"))?,
            inside: num(6)?,
            outside: num(7)?,
        },
        "lerp" => DumpNode::Lerp {
            alpha: num(3)?,
            first: num(4)?,
            second: num(5)?,
        },
        "slice" => DumpNode::Slice,
        "cache" => DumpNode::Cache(num(3)?),
        "interpolated" => DumpNode::Interpolated {
            input: num(3)?,
            xz: i32v(4)?,
            y: i32v(5)?,
        },
        "surface" => DumpNode::Surface,
        "intervalselect" => {
            let nbranch: usize = num(4)?;
            let nin = parts.len();
            let mut thresholds = Vec::new();
            let mut branches = Vec::new();
            // layout: N id intervalselect <input> <nbranches> <thresholds...> <branches...>
            let nthresh = nbranch.saturating_sub(1);
            for i in 0..nthresh {
                let idx = 5usize
                    .checked_add(i)
                    .ok_or("intervalselect index overflow".to_string())?;
                thresholds.push(hex_parse::<u32>(tok_or(parts, idx, "0"))?);
            }
            for j in 0..nbranch {
                let idx = 5usize
                    .checked_add(nthresh)
                    .and_then(|start| start.checked_add(j))
                    .ok_or("intervalselect index overflow".to_string())?;
                if idx < nin {
                    branches.push(num(idx)?);
                }
            }
            DumpNode::IntervalSelect {
                input: num(3)?,
                thresholds,
                branches,
            }
        }
        "distancetopoint" => DumpNode::DistanceToPoint,
        "bound" => DumpNode::Bound,
        other => return Err(format!("unknown node kind {other}")),
    })
}
/// Host-supplied per-point world-field values for segmented evaluation.
pub type WorldFieldFn = Arc<dyn Fn(&str, &VolumeSpec) -> Vec<f32> + Send + Sync>;

/// A prepared Tier 1a kernel for one root.
#[derive(Debug, Clone)]
pub struct PreparedGraph {
    /// `OpenCL` C source.
    pub source: String,
    /// Concatenated permutation tables (256 bytes per octave slot).
    pub perms: Vec<u8>,
    /// Monolithic segmented variant (per-leaf buffer args, Phase 11.3).
    pub mono: bool,
    /// Number of leaf buffer args (mono only).
    pub mono_nslots: usize,
    /// Batched variant (Phase 14.1): coords from a descriptor buffer,
    /// one launch covers many same-shaped chunks.
    pub batched: bool,
}

fn f32_lit(bits: u32) -> String {
    format!("as_float(0x{bits:08x}u)")
}

fn f64_lit(bits: u64) -> String {
    format!("as_double(0x{bits:016x}UL)")
}

fn is_const_zero(dump: &GraphDump, fid: usize) -> bool {
    matches!(dump.nodes.get(&fid), Some(DumpNode::Const(0)))
}

/// Emit the Tier 1a kernel for `root`.
///
/// # Errors
/// Unsupported reasons joined, or malformed dump references.
pub fn prepare(dump: &GraphDump, root: usize) -> std::result::Result<PreparedGraph, String> {
    prepare_with_leaves_mode(dump, root, &std::collections::BTreeMap::new(), false)
}

/// Segmented preparation: `Interpolated`/`WorldField` subtrees become leaf
/// slots (evaluated by `eval_segmented`), so they are not reasons here.
///
/// # Errors
/// Remaining unsupported reasons joined, or malformed dump references.
pub fn prepare_segmented(
    dump: &GraphDump,
    root: usize,
    leaf_map: &std::collections::BTreeMap<usize, usize>,
) -> std::result::Result<PreparedGraph, String> {
    prepare_with_leaves_mode(dump, root, leaf_map, true)
}

/// Reasons a root cannot be segmented-evaluated (Tier 1b): interpolated
/// and world-field nodes are allowed (they become segment leaves).
#[must_use]
pub fn segmented_unsupported_reasons(dump: &GraphDump, root: usize) -> Vec<String> {
    let mut reasons = dump.unsupported_reasons(root);
    reasons.retain(|r| !r.contains("interpolated") && !r.contains("worldfield"));
    reasons
}

fn prepare_with_leaves_mode(
    dump: &GraphDump,
    root: usize,
    leaf_map: &std::collections::BTreeMap<usize, usize>,
    segmented: bool,
) -> std::result::Result<PreparedGraph, String> {
    prepare_with_leaves_mode_mono(dump, root, leaf_map, segmented, false)
}

fn prepare_with_leaves_mode_mono(
    dump: &GraphDump,
    root: usize,
    leaf_map: &std::collections::BTreeMap<usize, usize>,
    segmented: bool,
    mono: bool,
) -> std::result::Result<PreparedGraph, String> {
    prepare_with_leaves_mode_batched(dump, root, leaf_map, segmented, mono, false)
}

fn prepare_with_leaves_mode_batched(
    dump: &GraphDump,
    root: usize,
    leaf_map: &std::collections::BTreeMap<usize, usize>,
    segmented: bool,
    mono: bool,
    batched: bool,
) -> std::result::Result<PreparedGraph, String> {
    let bulk = segmented;
    let reasons = segmented_unsupported_reasons(dump, root);
    if !reasons.is_empty() {
        return Err(reasons.join("; "));
    }
    let reachable = if segmented {
        let mut seen = std::collections::BTreeSet::new();
        let mut stack = vec![root];
        while let Some(id) = stack.pop() {
            if !seen.insert(id) {
                continue;
            }
            if leaf_map.contains_key(&id) {
                continue;
            }
            if let Some(node) = dump.nodes.get(&id) {
                stack.extend(GraphDump::children_of(node));
                let mut extra = Vec::new();
                dump.spline_children(node, &mut extra);
                stack.extend(extra);
            }
        }
        seen
    } else {
        dump.reachable(root)
    };
    let mut perms: Vec<u8> = Vec::new();
    let mut octave_slot: usize = 0;
    let mut body = String::new();
    let mut temp_counter: usize = 0;
    for fid in &reachable {
        let node = dump
            .nodes
            .get(fid)
            .ok_or_else(|| format!("missing node {fid}"))?;
        emit_node(
            dump,
            *fid,
            node,
            &mut perms,
            &mut octave_slot,
            &mut body,
            &mut temp_counter,
            leaf_map,
            bulk,
            mono,
        )?;
    }
    let source = if mono {
        let leaf_args: Vec<String> = (0..leaf_map.len())
            .map(|slot| format!("__global const float *leaf{slot}"))
            .collect();
        // Mono kernels generate sample coordinates on-device from the
        // volume spec (Phase 11.3): no per-segment coordinate upload.
        // Layout is Y-innermost: i = y + (x + z * sx) * sy.
        let geom_args = if batched {
            "uint count, uint vol_size, __global const int *desc"
        } else {
            "uint count, int vol_min_x, int vol_min_y, int vol_min_z, int vol_sx, int vol_sy, int step_x, int step_y, int step_z"
        };
        let signature = if leaf_args.is_empty() {
            format!("__global const uchar *perms, __global float *out, {geom_args}")
        } else {
            format!(
                "__global const uchar *perms, {}, __global float *out, {geom_args}",
                leaf_args.join(", ")
            )
        };
        let header = if batched {
            "    uint chunk = (uint)(i / (size_t)vol_size);\n    uint loc_idx = (uint)(i % (size_t)vol_size);\n    const __global int *d = desc + chunk * 20u;\n    uint sy_ = (uint)d[4];\n    uint loc_y = loc_idx % sy_;\n    uint loc_x = (loc_idx / sy_) % (uint)d[3];\n    uint loc_z = loc_idx / (sy_ * (uint)d[3]);\n    int raw_x = as_int((uint)d[0] + loc_x * (uint)d[6]);\n    int raw_y = as_int((uint)d[1] + loc_y * (uint)d[7]);\n    int raw_z = as_int((uint)d[2] + loc_z * (uint)d[8]);\n"
        } else {
            "    uint loc_y = (uint)(i % (size_t)vol_sy);\n    uint loc_x = (uint)((i / (size_t)vol_sy) % (size_t)vol_sx);\n    uint loc_z = (uint)(i / ((size_t)vol_sy * (size_t)vol_sx));\n    int raw_x = as_int((uint)vol_min_x + loc_x * (uint)step_x);\n    int raw_y = as_int((uint)vol_min_y + loc_y * (uint)step_y);\n    int raw_z = as_int((uint)vol_min_z + loc_z * (uint)step_z);\n"
        };
        format!(
            "#pragma OPENCL FP_CONTRACT OFF\n{JSEM_SOURCE}\n{LEAVES_SOURCE}\n{GRAPH_HELPERS}\n__kernel void eval_root({signature}) {{\n    size_t i = get_global_id(0);\n    if (i >= (size_t)count) {{ return; }}\n{header}{body}\n    out[i] = v{root};\n}}\n"
        )
    } else {
        format!(
            "#pragma OPENCL FP_CONTRACT OFF\n{JSEM_SOURCE}\n{LEAVES_SOURCE}\n{GRAPH_HELPERS}\n__kernel void eval_root(__global const int *pts, __global const uchar *perms, __global const float *leafvals, __global float *out, uint count, uint nslots) {{\n    size_t i = get_global_id(0);\n    if (i >= (size_t)count) {{ return; }}\n    int raw_x = pts[i * 3u];\n    int raw_y = pts[i * 3u + 1u];\n    int raw_z = pts[i * 3u + 2u];\n{body}\n    out[i] = v{root};\n}}\n"
        )
    };
    Ok(PreparedGraph {
        source,
        perms,
        mono,
        mono_nslots: leaf_map.len(),
        batched,
    })
}

const GRAPH_HELPERS: &str = "
static double js_wrap_d(double v) {
    double half_bound = as_double(0x416fffffffffffffUL);
    if (v >= -half_bound && v < half_bound) {
        return v;
    }
    return v - floor(v / 33554432.0 + 0.5) * 33554432.0;
}
static int js_floor_i32_d(double v) {
    return (int)floor(v);
}
static float js_clamp_f32(float v, float lo, float hi) {
    if (v < lo) {
        return lo;
    }
    return js_min_f32(v, hi);
}
static float js_sign_f32(float v) {
    if (v == 0.0f || isnan(v)) {
        return v;
    }
    return v > 0.0f ? 1.0f : -1.0f;
}
static float js_leaky_f32(float v, float factor) {
    return v > 0.0f ? v : v * factor;
}
static double js_fudge_d(double input_y, double relative_y, double scale) {
    double limited = (input_y >= 0.0 && input_y < relative_y) ? input_y : relative_y;
    return (double)js_floor_i32_d(limited / scale + (double)as_float(0x33d6bf95u)) * scale;
}
";

#[expect(
    clippy::format_push_string,
    clippy::too_many_arguments,
    reason = "kernel source generation; per-statement allocation is explicit and off hot paths"
)]
#[expect(
    clippy::too_many_lines,
    reason = "one arm per node kind; splitting would scatter the emitter"
)]
fn emit_node(
    dump: &GraphDump,
    fid: usize,
    node: &DumpNode,
    perms: &mut Vec<u8>,
    octave_slot: &mut usize,
    body: &mut String,
    temp_counter: &mut usize,
    leaf_map: &std::collections::BTreeMap<usize, usize>,
    bulk: bool,
    mono: bool,
) -> std::result::Result<(), String> {
    let v = |id: usize| format!("v{id}");
    if let Some(slot) = leaf_map.get(&fid) {
        if mono {
            body.push_str(&format!("    float v{fid} = leaf{slot}[i];\n"));
        } else {
            body.push_str(&format!(
                "    float v{fid} = leafvals[i * (size_t)nslots + {slot}];\n"
            ));
        }
        return Ok(());
    }
    match node {
        DumpNode::Const(bits) | DumpNode::SplineConst(bits) => {
            body.push_str(&format!("    float v{fid} = {};\n", f32_lit(*bits)));
        }
        DumpNode::SplineSub(sub) => {
            let result = format!("v{fid}");
            emit_spline_value(dump, SplineValue::Sub(*sub), &result, body)?;
        }
        DumpNode::Noise {
            noise,
            xz_scale,
            y_scale,
            shifts,
        } => {
            let layers = dump
                .noises
                .get(noise)
                .map(|n| n.layers.as_slice())
                .ok_or_else(|| format!("missing noise {noise}"))?;
            let all_zero = shifts.iter().all(|s| is_const_zero(dump, *s));
            let y_zero = is_const_zero(dump, shifts[1]);
            let base_x = format!("(double)raw_x * {}", f64_lit(*xz_scale));
            let base_y = format!("(double)raw_y * {}", f64_lit(*y_scale));
            let base_z = format!("(double)raw_z * {}", f64_lit(*xz_scale));
            let exprs = if all_zero {
                (base_x, base_y, base_z)
            } else {
                let cy_expr = if y_zero {
                    base_y
                } else {
                    format!("{base_y} + (double){}", v(shifts[1]))
                };
                (
                    format!("{base_x} + (double){}", v(shifts[0])),
                    cy_expr,
                    format!("{base_z} + (double){}", v(shifts[2])),
                )
            };
            let acc_id =
                emit_octave_stack(layers, &exprs, perms, octave_slot, body, temp_counter, bulk);
            body.push_str(&format!("    float v{fid} = acc{acc_id};\n"));
        }
        DumpNode::OffsetNoise { noise, kind } => {
            let layers = dump
                .noises
                .get(noise)
                .map(|n| n.layers.as_slice())
                .ok_or_else(|| format!("missing noise {noise}"))?;
            let (cx, cy, cz) = match kind.as_str() {
                "Shift" => (
                    "(double)raw_x * 0.25",
                    "(double)raw_y * 0.25",
                    "(double)raw_z * 0.25",
                ),
                "ShiftA" => (
                    "(double)raw_x * 0.25",
                    "(double)raw_y * 0.0",
                    "(double)raw_z * 0.25",
                ),
                "ShiftB" => ("(double)raw_z * 0.25", "(double)raw_x * 0.25", "0.0"),
                other => return Err(format!("unknown offsetnoise kind {other}")),
            };
            let exprs = (cx.to_string(), cy.to_string(), cz.to_string());
            let acc_id =
                emit_octave_stack(layers, &exprs, perms, octave_slot, body, temp_counter, bulk);
            body.push_str(&format!("    float v{fid} = acc{acc_id} * 4.0f;\n"));
        }
        DumpNode::Unary { kind, input } => {
            let x = v(*input);
            let expr = match kind.as_str() {
                "Abs" => format!("js_abs_f32({x})"),
                "Square" => format!("{x} * {x}"),
                "Cube" => format!("{x} * {x} * {x}"),
                "HalfNegative" => format!("js_leaky_f32({x}, 0.5f)"),
                "QuarterNegative" => format!("js_leaky_f32({x}, 0.25f)"),
                "Reciprocal" => format!("1.0f / {x}"),
                "Negate" => format!("-{x}"),
                "Sign" => format!("js_sign_f32({x})"),
                "Sqrt" => format!("(float)sqrt((double){x})"),
                "Squeeze" => {
                    let sv = format!("sv{temp_counter}");
                    *temp_counter = temp_counter.saturating_add(1);
                    body.push_str(&format!(
                        "    float {sv} = js_clamp_f32({x}, -1.0f, 1.0f);\n"
                    ));
                    format!("{sv} / 2.0f - {sv} * {sv} * {sv} / 24.0f")
                }
                other => {
                    return Err(format!(
                        "unsupported unary {other} (classifier should have caught)"
                    ))
                }
            };
            body.push_str(&format!("    float v{fid} = {expr};\n"));
        }
        DumpNode::Binary { kind, left, right } => {
            let (a, b) = (v(*left), v(*right));
            let expr = match kind.as_str() {
                "Add" => format!("{a} + {b}"),
                "Subtract" => format!("{a} - {b}"),
                "Multiply" => format!("{a} * {b}"),
                "Divide" => format!("{a} / {b}"),
                "Minimum" => format!("js_min_f32({a}, {b})"),
                "Maximum" => format!("js_max_f32({a}, {b})"),
                other => return Err(format!("unknown binary {other}")),
            };
            body.push_str(&format!("    float v{fid} = {expr};\n"));
        }
        DumpNode::Clamp { input, min, max } => {
            body.push_str(&format!(
                "    float v{fid} = js_clamp_f32({}, {}, {});\n",
                v(*input),
                f32_lit(*min),
                f32_lit(*max)
            ));
        }
        DumpNode::Choice {
            input,
            min,
            max,
            inside,
            outside,
        } => {
            body.push_str(&format!(
                "    float v{fid} = ({} >= {} && {} < {}) ? {} : {};\n",
                v(*input),
                f32_lit(*min),
                v(*input),
                f32_lit(*max),
                v(*inside),
                v(*outside)
            ));
        }
        DumpNode::Lerp {
            alpha,
            first,
            second,
        } => {
            body.push_str(&format!(
                "    float v{fid} = {} == 0.0f ? {} : {} == 1.0f ? {} : {} + {} * ({} - {});\n",
                v(*alpha),
                v(*first),
                v(*alpha),
                v(*second),
                v(*first),
                v(*alpha),
                v(*second),
                v(*first)
            ));
        }
        DumpNode::BlendedNoise {
            xz_scale,
            y_scale,
            xz_factor,
            y_factor,
            smear_mult: _,
        } => {
            let stacks = dump
                .blended_stacks
                .get(&fid)
                .ok_or_else(|| format!("missing blended stacks for node {fid}"))?
                .clone();
            let xz_minmax = 684.412 * f64::from_bits(*xz_scale);
            let y_minmax = 684.412 * f64::from_bits(*y_scale);
            let xz_main = xz_minmax / f64::from_bits(*xz_factor);
            let y_main = y_minmax / f64::from_bits(*y_factor);
            let stack_scales = [
                (xz_minmax, y_minmax),
                (xz_minmax, y_minmax),
                (xz_main, y_main),
            ];
            let mut accs = [0usize; 3];
            for (slot, (stack, (sx, sy))) in stacks.iter().zip(stack_scales.iter()).enumerate() {
                let exprs = (
                    format!("(double)raw_x * {}", f64_lit(sx.to_bits())),
                    format!("(double)raw_y * {}", f64_lit(sy.to_bits())),
                    format!("(double)raw_z * {}", f64_lit(sx.to_bits())),
                );
                let acc_id =
                    emit_octave_stack(stack, &exprs, perms, octave_slot, body, temp_counter, bulk);
                if let Some(slot_ref) = accs.get_mut(slot) {
                    *slot_ref = acc_id;
                }
            }
            let [acc_lo, acc_hi, acc_mid] = accs;
            body.push_str(&format!(
                "    float alpha{fid} = js_clamp_f32(acc{acc_mid} + 0.5f, 0.0f, 1.0f);\n    float v{fid} = alpha{fid} == 0.0f ? acc{acc_lo} : alpha{fid} == 1.0f ? acc{acc_hi} : acc{acc_lo} + alpha{fid} * (acc{acc_hi} - acc{acc_lo});\n"
            ));
        }
        DumpNode::Gradient {
            axis,
            tiling,
            from,
            to,
            low,
            high,
        } => {
            emit_gradient(fid, *axis, tiling, *from, *to, *low, *high, body)?;
        }
        DumpNode::IntervalSelect {
            input,
            thresholds,
            branches,
        } => {
            let last = branches.last().copied().ok_or("empty intervalselect")?;
            let mut expr = v(last);
            // Fold in reverse so the FIRST matching threshold wins
            // (production `select()` semantics).
            for (i, thr) in thresholds.iter().enumerate().rev() {
                let branch = branches
                    .get(i)
                    .copied()
                    .ok_or("intervalselect branch missing")?;
                expr = format!(
                    "{} < {} ? {} : {}",
                    v(*input),
                    f32_lit(*thr),
                    v(branch),
                    expr
                );
            }
            body.push_str(&format!("    float v{fid} = {expr};\n"));
        }
        DumpNode::BlendDensity(input) | DumpNode::Reference(input) | DumpNode::Cache(input) => {
            body.push_str(&format!("    float v{fid} = {};\n", v(*input)));
        }
        other => {
            return Err(format!(
                "node {fid} kind not emittable in Tier 1a: {other:?}"
            ));
        }
    }
    Ok(())
}
#[expect(
    clippy::format_push_string,
    reason = "kernel source generation; per-statement allocation is explicit and off hot paths"
)]
fn emit_octave_stack(
    layers: &[OctaveParams],
    coord_exprs: &(String, String, String),
    perms: &mut Vec<u8>,
    octave_slot: &mut usize,
    body: &mut String,
    temp_counter: &mut usize,
    bulk: bool,
) -> usize {
    let acc_id = *temp_counter;
    *temp_counter = temp_counter.saturating_add(1);
    body.push_str(&format!(
        "    double cxd{acc_id} = {};\n    double cyd{acc_id} = {};\n    double czd{acc_id} = {};\n",
        coord_exprs.0, coord_exprs.1, coord_exprs.2
    ));
    body.push_str(&format!("    float acc{acc_id} = 0.0f;\n"));
    for layer in layers {
        let slot = *octave_slot;
        *octave_slot = octave_slot.saturating_add(1);
        perms.extend_from_slice(&layer.perm);
        let smear_code = match layer.smear {
            Some(smear) => format!(
                "        double fudge = js_fudge_d(qy, rely, {});\n        float py = (float)(rely - fudge);\n",
                f64_lit(smear.to_bits())
            ),
            None => "        float py = (float)rely;\n".to_string(),
        };
        body.push_str(&format!(
            "    {{\n        double qx = cxd{acc_id} * {};\n        double qy = cyd{acc_id} * {};\n        double qz = czd{acc_id} * {};\n        double shx = js_wrap_d(qx) + {};\n        double shy = js_wrap_d(qy) + {};\n        double shz = js_wrap_d(qz) + {};\n        int cellx = js_floor_i32_d(shx);\n        int celly = js_floor_i32_d(shy);\n        int cellz = js_floor_i32_d(shz);\n        double relx = shx - (double)cellx;\n        double rely = shy - (double)celly;\n        double relz = shz - (double)cellz;\n{}        float lv = {}(perms, {}, cellx, celly, cellz, (float)relx, py, (float)relz, (float)rely);\n        acc{acc_id} += {} * lv;\n    }}\n",
            f64_lit(layer.freq.to_bits()),
            f64_lit(layer.freq.to_bits()),
            f64_lit(layer.freq.to_bits()),
            f64_lit(layer.offsets[0].to_bits()),
            f64_lit(layer.offsets[1].to_bits()),
            f64_lit(layer.offsets[2].to_bits()),
            smear_code,
            if bulk {
                "js_perlin_sample_bulk"
            } else {
                "js_perlin_sample"
            },
            slot,
            f32_lit(layer.amp.to_bits()),
        ));
    }
    acc_id
}
#[expect(
    clippy::too_many_arguments,
    clippy::format_push_string,
    reason = "gradient emitter state bundle; source generation off hot paths"
)]
fn emit_gradient(
    fid: usize,
    axis: usize,
    tiling: &str,
    from: i32,
    to: i32,
    low_bits: u32,
    high_bits: u32,
    body: &mut String,
) -> std::result::Result<(), String> {
    let period = i64::from(to)
        .checked_sub(i64::from(from))
        .ok_or("gradient period overflow")?;
    let low = f32::from_bits(low_bits);
    let high = f32::from_bits(high_bits);
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "production constructor computes factor as (to-from) f32 division"
    )]
    let factor = (high - low) / (period as f32);
    let coord_var = ["raw_x", "raw_y", "raw_z"]
        .get(axis)
        .copied()
        .ok_or("bad gradient axis")?;
    let dist_code = match tiling {
        "ClampToEdge" => format!(
            "        long dc = (long){coord_var};\n        long lo = {}L;\n        long hi = {}L;\n        if (dc < lo) dc = lo;\n        if (dc > hi) dc = hi;\n        long dist = dc - {}L;\n",
            i64::from(from.min(to)), i64::from(from.max(to)), i64::from(from)
        ),
        "Repeat" | "MirroredRepeat" => format!(
            "        long delta = (long){coord_var} - {}L;\n        long period = {}L;\n        long cycle = delta / period;\n        long rem = delta % period;\n        if (rem != 0 && ((delta ^ period) < 0)) {{ cycle -= 1; rem += period; }}\n        long dist = {};\n",
            i64::from(from), period,
            if tiling == "MirroredRepeat" { "(cycle & 1L) != 0 ? period - rem : rem" } else { "rem" }
        ),
        other => return Err(format!("unknown tiling {other}")),
    };
    body.push_str(&format!(
        "    float v{fid};\n    {{\n{dist_code}        v{fid} = {} + (float)dist * {};\n    }}\n",
        f32_lit(low_bits),
        f32_lit(factor.to_bits())
    ));
    Ok(())
}
#[expect(
    clippy::format_push_string,
    reason = "kernel source generation; per-statement allocation is explicit and off hot paths"
)]
fn emit_spline_value(
    dump: &GraphDump,
    value: SplineValue,
    result: &str,
    body: &mut String,
) -> std::result::Result<(), String> {
    match value {
        SplineValue::Const(bits) => {
            body.push_str(&format!("    float {result} = {};\n", f32_lit(bits)));
            Ok(())
        }
        SplineValue::Func(id) => {
            body.push_str(&format!("    float {result} = v{id};\n"));
            Ok(())
        }
        SplineValue::Sub(sub_id) => {
            let sub = dump
                .subsplines
                .get(&sub_id)
                .ok_or_else(|| format!("missing subspline {sub_id}"))?
                .clone();
            // Point values first (temps), then search.
            let mut value_vars: Vec<String> = Vec::new();
            for (i, (_, _, point_value)) in sub.points.iter().enumerate() {
                let var = format!("sv{sub_id}_{i}");
                emit_spline_value(dump, *point_value, &var, body)?;
                value_vars.push(var);
            }
            let locs: Vec<String> = sub.points.iter().map(|p| f32_lit(p.0)).collect();
            let ders: Vec<String> = sub.points.iter().map(|p| f32_lit(p.1)).collect();
            let n = sub.points.len();
            let search = format!("search{sub_id}");
            let midv = format!("midv{sub_id}");
            body.push_str(&format!("    float {result};\n"));
            body.push_str(&format!(
                "    {{\n        float in_v = v{};\n        float locs[] = {{{}}};\n        float ders[] = {{{}}};\n        int first_{search} = 0;\n        int rem_{search} = {};\n        while (rem_{search} != 0) {{\n            int half_span = rem_{search} / 2;\n            int middle = first_{search} + half_span;\n            if (in_v < locs[middle]) {{ rem_{search} = half_span; }} else {{ first_{search} = middle + 1; rem_{search} -= half_span + 1; }}\n        }}\n",
                sub.coord,
                locs.join(", "),
                ders.join(", "),
                n,
                search = search,
            ));
            // Endpoint / interior selection via if-else chain on first index.
            let mut chain = String::new();
            for first_idx in 0..=n {
                let kw = if first_idx == 0 { "if" } else { "else if" };
                if first_idx == 0 || first_idx == n {
                    let ep = if first_idx == 0 {
                        0
                    } else {
                        n.checked_sub(1).ok_or("spline endpoint")?
                    };
                    chain.push_str(&format!(
                        " {kw} (first_{search} == {first_idx}) {{ float epv = {}; {result} = ders[{ep}] == 0.0f ? epv : epv + ders[{ep}] * (in_v - locs[{ep}]); }}\n",
                        value_vars.get(ep).ok_or("spline endpoint missing")?
                    ));
                } else {
                    let li = first_idx.checked_sub(1).ok_or("spline interior")?;
                    chain.push_str(&format!(
                        " {kw} (first_{search} == {first_idx}) {{ float lv = {}; float rv = {}; float w = locs[{first_idx}] - locs[{li}]; float alpha = (in_v - locs[{li}]) / w; float lc = ders[{li}] * w - (rv - lv); float rc = -ders[{first_idx}] * w + (rv - lv); float lin = lv + alpha * (rv - lv); float cor = lc + alpha * (rc - lc); {result} = lin + (alpha * (1.0f - alpha)) * cor; }}\n",
                        value_vars.get(li).ok_or("spline left missing")?,
                        value_vars.get(first_idx).ok_or("spline right missing")?,
                    ));
                }
            }
            body.push_str(&chain);
            body.push_str("    }\n");
            let _ = midv;
            Ok(())
        }
    }
}
/// Evaluate a prepared graph kernel on one device.
///
/// # Errors
/// Driver build/launch failure or size mismatches.
fn eval_prepared_session(
    session: &mut exec::Session,
    prepared: &PreparedGraph,
    points: &[[i32; 3]],
    leafvals: &[f32],
    nslots: usize,
    options: &str,
) -> Result<Vec<f32>> {
    if points.is_empty() {
        return Ok(Vec::new());
    }
    let program_index = session.program_index(&prepared.source, options, "eval_root")?;
    let device_raw = session.device_raw();
    let mut pts = Vec::with_capacity(
        points
            .len()
            .checked_mul(3)
            .ok_or(Error::SizeMismatch("pts"))?,
    );
    for point in points {
        pts.extend_from_slice(point);
    }
    let mut pts_bytes = Vec::with_capacity(
        pts.len()
            .checked_mul(4)
            .ok_or(Error::SizeMismatch("pts bytes"))?,
    );
    for value in &pts {
        pts_bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut buf_pts = session.acquire_buffer(FLAGS_IN_GRAPH, pts_bytes.len(), None)?;
    session.enqueue_write_pooled(&mut buf_pts, &pts_bytes)?;
    // A root with no noise nodes has an empty perm table; the driver rejects
    // zero-size buffers, so upload one dummy byte (never read by the kernel).
    let perms_host: &[u8] = if prepared.perms.is_empty() {
        &[0u8]
    } else {
        &prepared.perms
    };
    let mut buf_perms = session.acquire_buffer(FLAGS_IN_GRAPH, perms_host.len(), None)?;
    session.enqueue_write_pooled(&mut buf_perms, perms_host)?;
    let out_len = points
        .len()
        .checked_mul(4)
        .ok_or(Error::SizeMismatch("out"))?;
    let mut leaf_bytes = Vec::with_capacity(leafvals.len().checked_mul(4).unwrap_or(0));
    for value in leafvals {
        leaf_bytes.extend_from_slice(&value.to_le_bytes());
    }
    let leaf_host: &[u8] = if leaf_bytes.is_empty() {
        &[0u8]
    } else {
        &leaf_bytes
    };
    let mut buf_leaf = session.acquire_buffer(FLAGS_IN_GRAPH, leaf_host.len(), None)?;
    session.enqueue_write_pooled(&mut buf_leaf, leaf_host)?;
    let buf_out = session.acquire_buffer(crate::ffi::CL_MEM_READ_WRITE, out_len, None)?;
    let symbols = *session.symbols();
    let kernel = session
        .program_at(program_index)
        .ok_or(Error::MalformedInfo("session program missing"))?
        .1;
    exec::set_kernel_arg_buffer(&symbols, kernel, 0, &buf_pts)?;
    exec::set_kernel_arg_buffer(&symbols, kernel, 1, &buf_perms)?;
    exec::set_kernel_arg_buffer(&symbols, kernel, 2, &buf_leaf)?;
    exec::set_kernel_arg_buffer(&symbols, kernel, 3, &buf_out)?;
    let count = u32::try_from(points.len()).map_err(|_| Error::SizeMismatch("count"))?;
    exec::set_kernel_arg_bytes(&symbols, kernel, 4, &count.to_le_bytes())?;
    let nslots_u32 = u32::try_from(nslots).map_err(|_| Error::SizeMismatch("nslots"))?;
    exec::set_kernel_arg_bytes(&symbols, kernel, 5, &nslots_u32.to_le_bytes())?;
    let multiple = usize::try_from(kernel.preferred_multiple(&symbols, device_raw))
        .map_err(|_| Error::SizeMismatch("multiple"))?;
    let global = padded(points.len(), multiple)?;
    let kernel_started = std::time::Instant::now();
    exec::enqueue_range_1d(&symbols, session.queue(), kernel, global)?;
    if let Some(sleep) = session.take_fault_sleep() {
        std::thread::sleep(sleep);
    }
    session.finish()?;
    session.kernel_ns = session
        .kernel_ns
        .saturating_add(kernel_started.elapsed().as_nanos());
    let mut out_bytes = vec![0u8; out_len];
    exec::enqueue_read(&symbols, session.queue(), &buf_out, &mut out_bytes)?;
    let mut values = Vec::with_capacity(points.len());
    for chunk in out_bytes.chunks_exact(4) {
        let arr: [u8; 4] = chunk
            .try_into()
            .map_err(|_| Error::MalformedInfo("graph output"))?;
        values.push(f32::from_le_bytes(arr));
    }
    session.release_buffer(FLAGS_IN_GRAPH, buf_pts);
    session.release_buffer(FLAGS_IN_GRAPH, buf_perms);
    session.release_buffer(FLAGS_IN_GRAPH, buf_leaf);
    session.release_buffer(crate::ffi::CL_MEM_READ_WRITE, buf_out);
    Ok(values)
}

/// One-shot wrapper around [`eval_prepared_session`].
pub(crate) fn eval_prepared(
    symbols: exec::ExecSymbols,
    device_raw: *mut c_void,
    prepared: &PreparedGraph,
    points: &[[i32; 3]],
    leafvals: &[f32],
    nslots: usize,
    options: &str,
) -> Result<Vec<f32>> {
    let mut session = exec::Session::open_with_symbols(symbols, device_raw, false)?;
    eval_prepared_session(&mut session, prepared, points, leafvals, nslots, options)
}

fn padded(count: usize, multiple: usize) -> Result<usize> {
    if multiple <= 1 {
        return Ok(count);
    }
    let rem = count
        .checked_rem(multiple)
        .ok_or(Error::SizeMismatch("pad"))?;
    if rem == 0 {
        return Ok(count);
    }
    let pad = multiple
        .checked_sub(rem)
        .ok_or(Error::SizeMismatch("pad"))?;
    count.checked_add(pad).ok_or(Error::SizeMismatch("pad"))
}

/// A strided density volume spec mirroring production `DensityVolume`
/// (flat layout Z, X, Y with Y innermost).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VolumeSpec {
    /// Extents per axis.
    pub sizes: [usize; 3],
    /// Minimum block coordinate per axis.
    pub minimum: [i32; 3],
    /// Block step per axis.
    pub steps: [i32; 3],
}

impl VolumeSpec {
    /// Total sample count.
    #[must_use]
    pub fn size(&self) -> usize {
        // Production volumes are validated to fit i32::MAX total; checked
        // arithmetic keeps this helper total on arbitrary specs.
        self.sizes
            .iter()
            .try_fold(1usize, |acc, s| acc.checked_mul(*s))
            .unwrap_or(0)
    }

    /// Flat index (Y innermost): `y + (x + z * sx) * sy`.
    #[must_use]
    pub fn index(&self, position: [usize; 3]) -> Option<usize> {
        if position[0] >= self.sizes[0]
            || position[1] >= self.sizes[1]
            || position[2] >= self.sizes[2]
        {
            return None;
        }
        let inner = position[0].checked_add(position[2].checked_mul(self.sizes[0])?)?;
        position[1].checked_add(inner.checked_mul(self.sizes[1])?)
    }

    /// Block coordinate of a sample index along an axis.
    #[must_use]
    pub fn coordinate(&self, axis: usize, index: usize) -> i32 {
        let minimum = self.minimum.get(axis).copied().unwrap_or(0);
        let step = self.steps.get(axis).copied().unwrap_or(1);
        #[expect(
            clippy::as_conversions,
            clippy::cast_possible_truncation,
            clippy::cast_possible_wrap,
            reason = "production coordinate() casts the sample index to i32 (wrapping)"
        )]
        let idx = index as i32;
        minimum.wrapping_add(idx.wrapping_mul(step))
    }

    /// Maximum block coordinate per axis (production `maximum()`).
    #[must_use]
    pub fn maximum(&self) -> [i32; 3] {
        core::array::from_fn(|axis| {
            let last = self.sizes.get(axis).copied().unwrap_or(1);
            self.coordinate(axis, last).wrapping_sub(1)
        })
    }

    /// Positions in flat-index order.
    #[must_use]
    pub fn positions(&self) -> Vec<[i32; 3]> {
        let mut out = Vec::with_capacity(self.size());
        for z in 0..self.sizes[2] {
            for x in 0..self.sizes[0] {
                for y in 0..self.sizes[1] {
                    out.push([
                        self.coordinate(0, x),
                        self.coordinate(1, y),
                        self.coordinate(2, z),
                    ]);
                }
            }
        }
        out
    }
}

/// Host `f32` slice to little-endian bytes (device buffers are LE).
/// Fast path reinterprets the slice on LE targets (all supported
/// platforms); BE targets take the scalar loop.
#[expect(
    unsafe_code,
    reason = "native-endian slice reinterpretation under cfg guard, lengths checked"
)]
fn values_to_le_bytes(values: &[f32]) -> Vec<u8> {
    #[cfg(target_endian = "little")]
    {
        // SAFETY: f32 has no padding; the byte view covers exactly
        // `values` and outlives the copy into the owned Vec.
        let view = unsafe {
            std::slice::from_raw_parts(
                values.as_ptr().cast::<u8>(),
                values.len().checked_mul(4).unwrap_or(0),
            )
        };
        let mut out = Vec::with_capacity(view.len());
        out.extend_from_slice(view);
        out
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut out = Vec::with_capacity(values.len().checked_mul(4).unwrap_or(0));
        for value in values {
            out.extend_from_slice(&value.to_le_bytes());
        }
        out
    }
}

/// Little-endian bytes to host `f32` values (length must be a multiple
/// of 4; callers pass buffer-length reads).
#[expect(
    unsafe_code,
    reason = "native-endian copy under cfg guard, lengths matched by construction"
)]
pub(crate) fn bytes_to_values(bytes: &[u8]) -> Vec<f32> {
    #[cfg(target_endian = "little")]
    {
        let mut values = vec![0.0f32; bytes.len() / 4];
        // SAFETY: lengths match by construction; both allocations are
        // live for the copy; f32 has no padding.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                values.as_mut_ptr().cast::<u8>(),
                bytes.len(),
            );
        }
        values
    }
    #[cfg(not(target_endian = "little"))]
    {
        let mut values = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            let arr: [u8; 4] = chunk.try_into().unwrap_or([0; 4]);
            values.push(f32::from_le_bytes(arr));
        }
        values
    }
}

/// Coarse-lattice volume for an `Interpolated` node over `volume`
/// (production `sample_block_volume` geometry).
#[must_use]
pub fn coarse_volume(volume: &VolumeSpec, cell_size: [i32; 3]) -> VolumeSpec {
    let maximum = volume.maximum();
    let first: [i32; 3] = core::array::from_fn(|i| {
        volume
            .minimum
            .get(i)
            .copied()
            .unwrap_or(0)
            .div_euclid(cell_size.get(i).copied().unwrap_or(1))
    });
    let counts: [i32; 3] = core::array::from_fn(|i| {
        let cell = cell_size.get(i).copied().unwrap_or(1);
        maximum
            .get(i)
            .copied()
            .unwrap_or(0)
            .div_euclid(cell)
            .wrapping_sub(first.get(i).copied().unwrap_or(0))
            .wrapping_add(1)
    });
    let sizes: [usize; 3] = core::array::from_fn(|i| {
        let count = counts.get(i).copied().unwrap_or(1);
        let rem = maximum
            .get(i)
            .copied()
            .unwrap_or(0)
            .rem_euclid(cell_size.get(i).copied().unwrap_or(1));
        let extra = i32::from(rem != 0);
        usize::try_from(count.wrapping_add(extra)).unwrap_or(1)
    });
    VolumeSpec {
        sizes,
        minimum: core::array::from_fn(|i| {
            first
                .get(i)
                .copied()
                .unwrap_or(0)
                .wrapping_mul(cell_size.get(i).copied().unwrap_or(1))
        }),
        steps: cell_size,
    }
}

fn collect_segment_leaves(dump: &GraphDump, fid: usize, out: &mut Vec<usize>, fission: bool) {
    let Some(node) = dump.nodes.get(&fid) else {
        return;
    };
    match node {
        DumpNode::Interpolated { .. } | DumpNode::WorldField(_) => out.push(fid),
        DumpNode::Cache(_) if fission => out.push(fid),
        _ => {
            let mut children = GraphDump::children_of(node);
            let mut extra = Vec::new();
            dump.spline_children(node, &mut extra);
            children.extend(extra);
            for child in children {
                collect_segment_leaves(dump, child, out, fission);
            }
        }
    }
}

const FILL_SOURCE: &str = include_str!("../../../kernels/fill.cl");

/// Prepare a monolithic segmented kernel (Phase 11.3): leaf slots are
/// separate device-buffer arguments instead of one concatenated buffer.
///
/// # Errors
/// Unsupported reasons joined, or malformed dump references.
pub fn prepare_segmented_mono(
    dump: &GraphDump,
    root: usize,
    leaf_map: &std::collections::BTreeMap<usize, usize>,
) -> std::result::Result<PreparedGraph, String> {
    prepare_with_leaves_mode_mono(dump, root, leaf_map, true, true)
}

/// Device fill: lattice buffer -> block volume buffer (Phase 11.4).
/// Returns the output buffer (caller releases it to the pool).
/// Host interpolation fill mirroring `kernels/fill.cl` arithmetic
/// exactly (Phase 15 `WGOCL_FILL_MODE=host` experiment).
#[expect(
    clippy::similar_names,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    clippy::needless_range_loop,
    reason = "index decomposition mirrors the device kernel with checked-positive divisors"
)]
fn host_fill(
    lattice: &[f32],
    coarse: &VolumeSpec,
    volume: &VolumeSpec,
    cell_size: [i32; 3],
) -> Vec<f32> {
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "production inverse computation"
    )]
    let inv: [f32; 3] =
        core::array::from_fn(|axis| 1.0 / cell_size.get(axis).copied().unwrap_or(1) as f32);
    let lerp = |alpha: f32, first: f32, second: f32| first + alpha * (second - first);
    let coarse_sx: i64 = i64::try_from(coarse.sizes.first().copied().unwrap_or(0)).unwrap_or(0);
    let coarse_sy: i64 = i64::try_from(coarse.sizes.get(1).copied().unwrap_or(0)).unwrap_or(0);
    let vol_sx: i64 = i64::try_from(volume.sizes.first().copied().unwrap_or(1).max(1)).unwrap_or(1);
    let vol_sy: i64 = i64::try_from(volume.sizes.get(1).copied().unwrap_or(1).max(1)).unwrap_or(1);
    #[expect(
        clippy::as_conversions,
        clippy::cast_precision_loss,
        reason = "production alpha computation"
    )]
    let to_f32 = |value: i32| value as f32;
    let mut out = vec![0.0f32; volume.size()];
    for idx in 0..volume.size() {
        let idx_i = i64::try_from(idx).unwrap_or(0);
        let loc_y = idx_i % vol_sy;
        let loc_x = (idx_i / vol_sy) % vol_sx;
        let loc_z = idx_i / (vol_sy * vol_sx);
        let coord: [i32; 3] = [
            volume.minimum[0].saturating_add(i32::try_from(loc_x).unwrap_or(0)),
            volume.minimum[1].saturating_add(i32::try_from(loc_y).unwrap_or(0)),
            volume.minimum[2].saturating_add(i32::try_from(loc_z).unwrap_or(0)),
        ];
        let mut loc = [0i32; 3];
        let mut cell = [0i32; 3];
        for axis in 0..3 {
            let min_a = coarse.minimum.get(axis).copied().unwrap_or(0);
            let cell_a = cell_size.get(axis).copied().unwrap_or(1).max(1);
            let cell_idx = coord
                .get(axis)
                .copied()
                .unwrap_or(0)
                .saturating_sub(min_a)
                .div_euclid(cell_a);
            cell[axis] = cell_idx;
            loc[axis] = coord
                .get(axis)
                .copied()
                .unwrap_or(0)
                .saturating_sub(min_a.saturating_add(cell_idx.saturating_mul(cell_a)));
        }
        let mut corners = [0.0f32; 8];
        for corner in 0..8usize {
            let mut pos = [0i64; 3];
            for axis in 0..3 {
                let max_i =
                    i64::try_from(coarse.sizes.get(axis).copied().unwrap_or(1)).unwrap_or(1) - 1;
                let bit = i64::try_from((corner >> axis) & 1).unwrap_or(0);
                let p = i64::from(cell.get(axis).copied().unwrap_or(0)) + bit;
                pos[axis] = p.min(max_i);
            }
            let lattice_idx = (pos[1] + (pos[0] + pos[2] * coarse_sx) * coarse_sy).max(0);
            corners[corner] = lattice
                .get(usize::try_from(lattice_idx).unwrap_or(usize::MAX))
                .copied()
                .unwrap_or(0.0);
        }
        let alpha_z = to_f32(loc[2]) * inv[2];
        let z00 = lerp(alpha_z, corners[0], corners[4]);
        let z01 = lerp(alpha_z, corners[2], corners[6]);
        let z10 = lerp(alpha_z, corners[1], corners[5]);
        let z11 = lerp(alpha_z, corners[3], corners[7]);
        let alpha_x = to_f32(loc[0]) * inv[0];
        let low = lerp(alpha_x, z00, z10);
        let high = lerp(alpha_x, z01, z11);
        let increment = (high - low) * inv[1];
        let mut start_y = volume.minimum[1]
            - coarse.minimum[1].saturating_add(cell[1].saturating_mul(cell_size[1]));
        if start_y < 0 {
            start_y = 0;
        }
        let mut value = low + increment * to_f32(start_y);
        let mut step = start_y;
        while step < loc[1] {
            value += increment;
            step = step.saturating_add(1);
        }
        if let Some(slot) = out.get_mut(idx) {
            *slot = value;
        }
    }
    out
}

pub(crate) fn fill_device(
    session: &mut exec::Session,
    lattice: &Buffer,
    coarse: &VolumeSpec,
    volume: &VolumeSpec,
    cell_size: [i32; 3],
    options: &str,
) -> Result<Buffer> {
    let fill_src = exec::kernel_file_source("fill.cl", FILL_SOURCE);
    let source = format!("#pragma OPENCL FP_CONTRACT OFF\n{fill_src}");
    let program_index = session.program_index(&source, options, "fill_interpolated")?;
    let out_len = volume
        .size()
        .checked_mul(4)
        .ok_or(Error::SizeMismatch("fill out bytes"))?;
    let buf_out = session.acquire_buffer(crate::ffi::CL_MEM_READ_WRITE, out_len, None)?;
    let symbols = *session.symbols();
    let kernel = session
        .program_at(program_index)
        .ok_or(Error::MalformedInfo("session program missing"))?
        .1;
    let inv: [f32; 3] = core::array::from_fn(|i| {
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "production inverse computation"
        )]
        let size_f = cell_size.get(i).copied().unwrap_or(1) as f32;
        1.0 / size_f
    });
    exec::set_kernel_arg_buffer(&symbols, kernel, 0, lattice)?;
    exec::set_kernel_arg_buffer(&symbols, kernel, 1, &buf_out)?;
    let mut arg = 2u32;
    let mut set_i32 = |value: i32| -> Result<()> {
        exec::set_kernel_arg_bytes(&symbols, kernel, arg, &value.to_le_bytes())?;
        arg = arg.saturating_add(1);
        Ok(())
    };
    for value in volume.minimum {
        set_i32(value)?;
    }
    let vol_sizes_i32: [i32; 3] = [
        i32::try_from(volume.sizes[0]).unwrap_or(0),
        i32::try_from(volume.sizes[1]).unwrap_or(0),
        i32::try_from(volume.sizes[2]).unwrap_or(0),
    ];
    for value in vol_sizes_i32 {
        set_i32(value)?;
    }
    for value in coarse.minimum {
        set_i32(value)?;
    }
    let coarse_sizes_i32: [i32; 3] = [
        i32::try_from(coarse.sizes[0]).unwrap_or(0),
        i32::try_from(coarse.sizes[1]).unwrap_or(0),
        i32::try_from(coarse.sizes[2]).unwrap_or(0),
    ];
    for value in coarse_sizes_i32 {
        set_i32(value)?;
    }
    for value in cell_size {
        set_i32(value)?;
    }
    for value in inv {
        exec::set_kernel_arg_bytes(&symbols, kernel, arg, &value.to_le_bytes())?;
        arg = arg.saturating_add(1);
    }
    let count = u32::try_from(volume.size()).map_err(|_| Error::SizeMismatch("fill count"))?;
    exec::set_kernel_arg_bytes(&symbols, kernel, arg, &count.to_le_bytes())?;
    let multiple = usize::try_from(kernel.preferred_multiple(&symbols, session.device_raw()))
        .map_err(|_| Error::SizeMismatch("multiple"))?;
    let global = padded(volume.size(), multiple)?;
    exec::launch_recorded(
        session,
        program_index,
        global,
        "fill_interpolated",
        volume.size(),
    )?;
    Ok(buf_out)
}

/// Evaluate a prepared mono kernel over `volume`; returns the output
/// buffer (caller releases it to the pool after the blocking readback
/// that terminates the segment chain).
///
/// No queue finish is issued here (Phase 11.3): the in-order queue
/// serializes segments, pooled buffers released by callers are only
/// reused by later queued commands, and the chain terminates in
/// `eval_segmented_mono`'s blocking read. Coordinates are generated
/// on-device from `volume`; permutation tables come from the session
/// cache (uploaded once per prepared graph).
pub(crate) fn eval_prepared_mono_session(
    session: &mut exec::Session,
    prepared: &PreparedGraph,
    volume: &VolumeSpec,
    leaf_buffers: &[Buffer],
    options: &str,
    cache_key: &exec::PreparedMonoKey,
) -> Result<Buffer> {
    const FLAGS_IN: u64 = crate::ffi::CL_MEM_READ_ONLY;
    let cached_index = session
        .program_mono
        .get(cache_key)
        .filter(|(_, cached_options)| cached_options == options)
        .map(|(index, _)| *index);
    let program_index = if let Some(index) = cached_index {
        index
    } else {
        let index = session.program_index(&prepared.source, options, "eval_root")?;
        session
            .program_mono
            .insert(cache_key.clone(), (index, options.to_string()));
        index
    };
    let device_raw = session.device_raw();
    if !session.perms_mono.contains_key(cache_key) {
        let perms_host: &[u8] = if prepared.perms.is_empty() {
            &[0u8]
        } else {
            &prepared.perms
        };
        let mut buf_perms = session.acquire_buffer(FLAGS_IN, perms_host.len(), None)?;
        session.enqueue_write_pooled(&mut buf_perms, perms_host)?;
        session.perms_mono.insert(cache_key.clone(), buf_perms);
    }
    let out_len = volume
        .size()
        .checked_mul(4)
        .ok_or(Error::SizeMismatch("out"))?;
    let buf_out = session.acquire_buffer(crate::ffi::CL_MEM_READ_WRITE, out_len, None)?;
    let symbols = *session.symbols();
    let kernel = session
        .program_at(program_index)
        .ok_or(Error::MalformedInfo("session program missing"))?
        .1;
    let buf_perms = session
        .perms_mono
        .get(cache_key)
        .ok_or(Error::MalformedInfo("perms cache missing"))?;
    exec::set_kernel_arg_buffer(&symbols, kernel, 0, buf_perms)?;
    for (slot, buffer) in leaf_buffers.iter().enumerate() {
        let arg = u32::try_from(slot)
            .ok()
            .and_then(|s| s.checked_add(1))
            .ok_or(Error::SizeMismatch("leaf arg"))?;
        exec::set_kernel_arg_buffer(&symbols, kernel, arg, buffer)?;
    }
    let out_arg = u32::try_from(leaf_buffers.len())
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or(Error::SizeMismatch("out arg"))?;
    exec::set_kernel_arg_buffer(&symbols, kernel, out_arg, &buf_out)?;
    let count = u32::try_from(volume.size()).map_err(|_| Error::SizeMismatch("count"))?;
    let mut arg = out_arg.saturating_add(1);
    let mut set_arg = |bytes: &[u8]| -> Result<()> {
        exec::set_kernel_arg_bytes(&symbols, kernel, arg, bytes)?;
        arg = arg.saturating_add(1);
        Ok(())
    };
    set_arg(&count.to_le_bytes())?;
    for value in volume.minimum {
        set_arg(&value.to_le_bytes())?;
    }
    let sx = i32::try_from(volume.sizes.first().copied().unwrap_or(0))
        .map_err(|_| Error::SizeMismatch("vol sx"))?;
    let sy = i32::try_from(volume.sizes.get(1).copied().unwrap_or(0))
        .map_err(|_| Error::SizeMismatch("vol sy"))?;
    set_arg(&sx.to_le_bytes())?;
    set_arg(&sy.to_le_bytes())?;
    for value in volume.steps {
        set_arg(&value.to_le_bytes())?;
    }
    let multiple = usize::try_from(kernel.preferred_multiple(&symbols, device_raw))
        .map_err(|_| Error::SizeMismatch("multiple"))?;
    let global = padded(volume.size(), multiple)?;
    exec::launch_recorded(
        session,
        program_index,
        global,
        "mono_segment",
        volume.size(),
    )?;
    Ok(buf_out)
}

#[expect(
    clippy::too_many_lines,
    reason = "segment dispatch: aligned/step1/dense paths plus pointwise segment assembly"
)]
fn eval_seg_mono(
    session: &mut exec::Session,
    dump: &GraphDump,
    fid: usize,
    volume: &VolumeSpec,
    options: &str,
    world_field: &dyn Fn(&str, &VolumeSpec) -> Vec<f32>,
) -> std::result::Result<Buffer, String> {
    let node = dump
        .nodes
        .get(&fid)
        .ok_or_else(|| format!("missing node {fid}"))?
        .clone();
    if session.fission_cache {
        if let DumpNode::Cache(input) = node {
            return eval_seg_mono(session, dump, input, volume, options, world_field);
        }
    }
    if let DumpNode::Interpolated { input, xz, y } = node {
        let cell_size = [xz, y, xz];
        // Production dispatch (interpolation.rs sample_volume, non-sparse):
        // lattice-aligned strided volumes read the input directly; step-1
        // volumes go through coarse+device-fill; other strides evaluate dense.
        let aligned = (0..3).all(|i| {
            volume.steps.get(i).copied().unwrap_or(1) == cell_size.get(i).copied().unwrap_or(1)
                && volume
                    .minimum
                    .get(i)
                    .copied()
                    .unwrap_or(0)
                    .rem_euclid(cell_size.get(i).copied().unwrap_or(1))
                    == 0
        });
        if aligned {
            return eval_seg_mono(session, dump, input, volume, options, world_field);
        }
        if volume.steps == [1; 3] {
            let coarse = coarse_volume(volume, cell_size);
            let inner = eval_seg_mono(session, dump, input, &coarse, options, world_field)?;
            if session.fill_host {
                // Host fill experiment (WGOCL_FILL_MODE=host, Phase 15
                // H4): read the coarse lattice back and interpolate on
                // host with bit-identical arithmetic to fill.cl.
                let lattice =
                    readback_mono_buffer(session, inner, &coarse).map_err(|e| e.to_string())?;
                let values = host_fill(&lattice, &coarse, volume, cell_size);
                let bytes = values_to_le_bytes(&values);
                let mut buf = session
                    .acquire_buffer(crate::ffi::CL_MEM_READ_WRITE, bytes.len(), None)
                    .map_err(|e| e.to_string())?;
                session
                    .enqueue_write_pooled(&mut buf, &bytes)
                    .map_err(|e| e.to_string())?;
                return Ok(buf);
            }
            let filled = fill_device(session, &inner, &coarse, volume, cell_size, options)
                .map_err(|e| e.to_string())?;
            session.release_buffer(crate::ffi::CL_MEM_READ_WRITE, inner);
            return Ok(filled);
        }
        let dense = VolumeSpec {
            sizes: core::array::from_fn(|i| {
                volume
                    .sizes
                    .get(i)
                    .copied()
                    .unwrap_or(1)
                    .checked_mul(
                        usize::try_from(volume.steps.get(i).copied().unwrap_or(1)).unwrap_or(0),
                    )
                    .unwrap_or(0)
            }),
            minimum: volume.minimum,
            steps: [1; 3],
        };
        let dense_buf = eval_seg_mono(session, dump, fid, &dense, options, world_field)?;
        // Read back, stride-select on host, upload as the result buffer.
        let symbols = *session.symbols();
        let mut dense_bytes = vec![0u8; dense.size().checked_mul(4).unwrap_or(0)];
        exec::enqueue_read(&symbols, session.queue(), &dense_buf, &mut dense_bytes)
            .map_err(|e| e.to_string())?;
        session.release_buffer(crate::ffi::CL_MEM_READ_WRITE, dense_buf);
        let dense_values = bytes_to_values(&dense_bytes);
        let mut out_values = vec![0.0f32; volume.size()];
        for index in 0..volume.size() {
            let sy = volume.sizes.get(1).copied().unwrap_or(1);
            let sx = volume.sizes.first().copied().unwrap_or(1);
            let y = index.checked_rem(sy).unwrap_or(0);
            let x = index
                .checked_div(sy)
                .unwrap_or(0)
                .checked_rem(sx)
                .unwrap_or(0);
            let z = index
                .checked_div(sy.checked_mul(sx).unwrap_or(1))
                .unwrap_or(0);
            let step = |axis: usize| -> Option<usize> {
                usize::try_from(volume.steps.get(axis).copied().unwrap_or(1)).ok()
            };
            let source = (|| {
                dense.index([
                    x.checked_mul(step(0)?)?,
                    y.checked_mul(step(1)?)?,
                    z.checked_mul(step(2)?)?,
                ])
            })();
            if let Some(slot) = out_values.get_mut(index) {
                *slot = source
                    .and_then(|s| dense_values.get(s))
                    .copied()
                    .unwrap_or(0.0);
            }
        }
        let mut out_buf = session
            .acquire_buffer(
                crate::ffi::CL_MEM_READ_WRITE,
                out_values.len().checked_mul(4).unwrap_or(0),
                None,
            )
            .map_err(|e| e.to_string())?;
        let out_bytes = values_to_le_bytes(&out_values);
        session
            .enqueue_write_pooled(&mut out_buf, &out_bytes)
            .map_err(|e| e.to_string())?;
        return Ok(out_buf);
    }
    // Pointwise segment with device-resident leaf buffers.
    let mut leaves: Vec<usize> = Vec::new();
    collect_segment_leaves(dump, fid, &mut leaves, session.fission_cache);
    leaves.sort_unstable();
    leaves.dedup();
    let leaf_map: std::collections::BTreeMap<usize, usize> = leaves
        .iter()
        .enumerate()
        .map(|(slot, leaf)| (*leaf, slot))
        .collect();
    let mut leaf_buffers: Vec<Buffer> = Vec::with_capacity(leaves.len());
    for leaf in &leaves {
        let buffer = match dump.nodes.get(leaf) {
            Some(DumpNode::Interpolated { .. } | DumpNode::Cache(_)) => {
                eval_seg_mono(session, dump, *leaf, volume, options, world_field)?
            }
            Some(DumpNode::WorldField(name)) => {
                let values = world_field(name, volume);
                let bytes = values_to_le_bytes(&values);
                let buf = session
                    .acquire_buffer(crate::ffi::CL_MEM_READ_ONLY, bytes.len(), None)
                    .map_err(|e| e.to_string())?;
                // Non-blocking write (Phase 11.3): the in-order queue
                // orders it after previously enqueued segment kernels;
                // staging bytes stay alive in the session until the
                // chain's blocking readback completes.
                session
                    .enqueue_write_pooled_nb(&buf, &bytes)
                    .map_err(|e| e.to_string())?;
                session.staging.push(bytes);
                buf
            }
            _ => {
                return Err(format!(
                    "segment leaf {leaf} is not interpolated/worldfield"
                ))
            }
        };
        leaf_buffers.push(buffer);
    }
    let key = (
        std::ptr::from_ref(dump).addr(),
        fid,
        leaf_map.iter().map(|(k, v)| (*k, *v)).collect::<Vec<_>>(),
    );
    let prepared = if let Some(cached) = session.prepared_mono.get(&key) {
        std::sync::Arc::clone(cached)
    } else {
        let prepared = std::sync::Arc::new(prepare_segmented_mono(dump, fid, &leaf_map)?);
        session
            .prepared_mono
            .insert(key.clone(), std::sync::Arc::clone(&prepared));
        prepared
    };
    let out_buffer =
        eval_prepared_mono_session(session, &prepared, volume, &leaf_buffers, options, &key)
            .map_err(|e| e.to_string())?;
    for buffer in leaf_buffers {
        session.release_buffer(crate::ffi::CL_MEM_READ_ONLY, buffer);
    }
    Ok(out_buffer)
}

/// Enqueue a monolithic segmented evaluation without reading back
/// (Phase 11.3): the caller owns the output buffer and must finish the
/// chain with [`readback_mono_buffer`] (or [`abort_mono_buffers`] on
/// error). Enqueueing several items before reading any of them keeps
/// the device fed across chunk boundaries.
///
/// # Errors
/// Unsupported node kinds inside segments, or driver failures.
pub(crate) fn eval_segmented_mono_enqueue(
    session: &mut exec::Session,
    dump: &GraphDump,
    root: usize,
    volume: &VolumeSpec,
    options: &str,
    world_field: &dyn Fn(&str, &VolumeSpec) -> Vec<f32>,
) -> Result<Buffer> {
    session.check_panic_fault();
    eval_seg_mono(session, dump, root, volume, options, world_field)
        .map_err(Error::UnsupportedGraph)
}

/// Blocking readback of a mono chain output. The read is queued after
/// every previously enqueued command, so its completion also proves
/// all non-blocking writes feeding the chain have finished; session
/// staging bytes are then dropped.
///
/// # Errors
/// Driver read failure or malformed chunking.
pub(crate) fn readback_mono_buffer(
    session: &mut exec::Session,
    buffer: Buffer,
    volume: &VolumeSpec,
) -> Result<Vec<f32>> {
    let symbols = *session.symbols();
    let mut bytes = vec![0u8; volume.size().checked_mul(4).unwrap_or(0)];
    let transfer_started = std::time::Instant::now();
    exec::enqueue_read(&symbols, session.queue(), &buffer, &mut bytes)?;
    session.transfer_ns = session
        .transfer_ns
        .saturating_add(transfer_started.elapsed().as_nanos());
    session.transfer_bytes = session
        .transfer_bytes
        .saturating_add(u128::try_from(bytes.len()).unwrap_or(u128::MAX));
    session.release_buffer(crate::ffi::CL_MEM_READ_WRITE, buffer);
    // The blocking read completed every prior command, so profiling
    // events are done and can be folded into kernel statistics.
    session.drain_profiling_events();
    session.staging.clear();
    Ok(bytes_to_values(&bytes))
}

/// Abandon enqueued mono output buffers after an enqueue/readback
/// failure: best-effort queue finish (so non-blocking-write staging
/// bytes are no longer read by the driver), then pool the buffers and
/// drop staging. The session is faulted by the caller afterwards.
///
/// # Errors
/// Never; best-effort cleanup reports nothing.
pub(crate) fn abort_mono_buffers(session: &mut exec::Session, buffers: Vec<Buffer>) {
    drop(session.finish());
    for buffer in buffers {
        session.release_buffer(crate::ffi::CL_MEM_READ_WRITE, buffer);
    }
    session.staging.clear();
}

const FILL_BATCHED_SOURCE: &str = include_str!("../../../kernels/fill_batched.cl");

/// Descriptor stride (int32 per chunk) shared by the batched mono and
/// batched fill kernels (Phase 14.1): `vol_min`, `vol_sizes`,
/// `vol_steps`, `coarse_min`, `coarse_sizes`, `cell`,
/// `lattice_off`, `vol_size` fields.
const DESC_STRIDE: usize = 20;

/// Prepare a batched segmented kernel (Phase 14.1): one launch per
/// kernel per batch of same-shaped chunks, coordinates from a
/// descriptor buffer.
///
/// # Errors
/// Unsupported reasons joined, or malformed dump references.
pub fn prepare_segmented_batched(
    dump: &GraphDump,
    root: usize,
    leaf_map: &std::collections::BTreeMap<usize, usize>,
) -> std::result::Result<PreparedGraph, String> {
    prepare_with_leaves_mode_batched(dump, root, leaf_map, true, true, true)
}

fn build_descriptors(
    volumes: &[VolumeSpec],
    coarses: Option<&[VolumeSpec]>,
    cell: [i32; 3],
) -> Vec<i32> {
    let mut desc = vec![0i32; volumes.len().saturating_mul(DESC_STRIDE)];
    let mut lattice_off: i32 = 0;
    for (index, volume) in volumes.iter().enumerate() {
        let base = index.saturating_mul(DESC_STRIDE);
        let put = |desc: &mut Vec<i32>, at: usize, values: [i32; 3]| {
            for (slot, value) in values.iter().enumerate() {
                let pos = at.saturating_add(slot);
                if let Some(cell) = desc.get_mut(pos) {
                    *cell = *value;
                }
            }
        };
        put(&mut desc, base, volume.minimum);
        put(
            &mut desc,
            base.saturating_add(3),
            [
                i32::try_from(volume.sizes[0]).unwrap_or(0),
                i32::try_from(volume.sizes[1]).unwrap_or(0),
                i32::try_from(volume.sizes[2]).unwrap_or(0),
            ],
        );
        put(&mut desc, base.saturating_add(6), volume.steps);
        if let Some(coarse) = coarses.and_then(|cs| cs.get(index)) {
            put(&mut desc, base.saturating_add(9), coarse.minimum);
            put(
                &mut desc,
                base.saturating_add(12),
                [
                    i32::try_from(coarse.sizes[0]).unwrap_or(0),
                    i32::try_from(coarse.sizes[1]).unwrap_or(0),
                    i32::try_from(coarse.sizes[2]).unwrap_or(0),
                ],
            );
            if let Some(slot) = desc.get_mut(base.saturating_add(18)) {
                *slot = lattice_off;
            }
            lattice_off =
                lattice_off.saturating_add(i32::try_from(coarse.size()).unwrap_or(i32::MAX));
        }
        put(&mut desc, base.saturating_add(15), cell);
        if let Some(slot) = desc.get_mut(base.saturating_add(19)) {
            *slot = i32::try_from(volume.size()).unwrap_or(0);
        }
    }
    desc
}

fn upload_descriptors(session: &mut exec::Session, desc: &[i32]) -> Result<Buffer> {
    let mut bytes = Vec::with_capacity(desc.len().checked_mul(4).unwrap_or(0));
    for value in desc {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    let mut buf = session.acquire_buffer(crate::ffi::CL_MEM_READ_ONLY, bytes.len(), None)?;
    session.enqueue_write_pooled(&mut buf, &bytes)?;
    Ok(buf)
}

/// Batched device fill (Phase 14.1): one launch for the whole batch.
/// `coarses` are the per-chunk coarse volumes matching `volumes`.
pub(crate) fn fill_device_batched(
    session: &mut exec::Session,
    lattice: &Buffer,
    volumes: &[VolumeSpec],
    coarses: &[VolumeSpec],
    cell_size: [i32; 3],
    options: &str,
) -> Result<Buffer> {
    let fill_src = exec::kernel_file_source("fill_batched.cl", FILL_BATCHED_SOURCE);
    let source = format!("#pragma OPENCL FP_CONTRACT OFF\n{fill_src}");
    let program_index = session.program_index(&source, options, "fill_interpolated_batched")?;
    let vol_size = volumes.first().map_or(0, VolumeSpec::size);
    let total = vol_size
        .checked_mul(volumes.len())
        .ok_or(Error::SizeMismatch("batched fill total"))?;
    let out_len = total
        .checked_mul(4)
        .ok_or(Error::SizeMismatch("batched fill bytes"))?;
    let buf_out = session.acquire_buffer(crate::ffi::CL_MEM_READ_WRITE, out_len, None)?;
    let desc = build_descriptors(volumes, Some(coarses), cell_size);
    let buf_desc = upload_descriptors(session, &desc)?;
    let symbols = *session.symbols();
    let kernel = session
        .program_at(program_index)
        .ok_or(Error::MalformedInfo("session program missing"))?
        .1;
    let inv: [f32; 3] = core::array::from_fn(|i| {
        #[expect(
            clippy::as_conversions,
            clippy::cast_precision_loss,
            reason = "production inverse computation"
        )]
        let size_f = cell_size.get(i).copied().unwrap_or(1) as f32;
        1.0 / size_f
    });
    exec::set_kernel_arg_buffer(&symbols, kernel, 0, lattice)?;
    exec::set_kernel_arg_buffer(&symbols, kernel, 1, &buf_out)?;
    exec::set_kernel_arg_buffer(&symbols, kernel, 2, &buf_desc)?;
    let vol_size_i32 = i32::try_from(vol_size).map_err(|_| Error::SizeMismatch("vol size"))?;
    exec::set_kernel_arg_bytes(&symbols, kernel, 3, &vol_size_i32.to_le_bytes())?;
    let mut arg = 4u32;
    for value in inv {
        exec::set_kernel_arg_bytes(&symbols, kernel, arg, &value.to_le_bytes())?;
        arg = arg.saturating_add(1);
    }
    let count = i32::try_from(total).map_err(|_| Error::SizeMismatch("fill count"))?;
    exec::set_kernel_arg_bytes(&symbols, kernel, arg, &count.to_le_bytes())?;
    let multiple = usize::try_from(kernel.preferred_multiple(&symbols, session.device_raw()))
        .map_err(|_| Error::SizeMismatch("multiple"))?;
    let global = padded(total, multiple)?;
    exec::launch_recorded(session, program_index, global, "fill_batched", total)?;
    session.release_buffer(crate::ffi::CL_MEM_READ_ONLY, buf_desc);
    Ok(buf_out)
}

/// Evaluate a prepared batched kernel over a concatenated batch.
/// Returns the concatenated output buffer.
#[expect(clippy::too_many_arguments, reason = "batched launch bundle")]
pub(crate) fn eval_prepared_batched_session(
    session: &mut exec::Session,
    prepared: &PreparedGraph,
    vol_size: usize,
    total: usize,
    leaf_buffers: &[Buffer],
    desc_buffer: &Buffer,
    options: &str,
    cache_key: &exec::PreparedMonoKey,
) -> Result<Buffer> {
    const FLAGS_IN: u64 = crate::ffi::CL_MEM_READ_ONLY;
    let cached_index = session
        .program_batched
        .get(cache_key)
        .filter(|(_, cached_options)| cached_options == options)
        .map(|(index, _)| *index);
    let program_index = if let Some(index) = cached_index {
        index
    } else {
        let index = session.program_index(&prepared.source, options, "eval_root")?;
        session
            .program_batched
            .insert(cache_key.clone(), (index, options.to_string()));
        index
    };
    let device_raw = session.device_raw();
    if !session.perms_mono.contains_key(cache_key) {
        let perms_host: &[u8] = if prepared.perms.is_empty() {
            &[0u8]
        } else {
            &prepared.perms
        };
        let mut buf_perms = session.acquire_buffer(FLAGS_IN, perms_host.len(), None)?;
        session.enqueue_write_pooled(&mut buf_perms, perms_host)?;
        session.perms_mono.insert(cache_key.clone(), buf_perms);
    }
    let out_len = total
        .checked_mul(4)
        .ok_or(Error::SizeMismatch("batched out"))?;
    let buf_out = session.acquire_buffer(crate::ffi::CL_MEM_READ_WRITE, out_len, None)?;
    let symbols = *session.symbols();
    let kernel = session
        .program_at(program_index)
        .ok_or(Error::MalformedInfo("session program missing"))?
        .1;
    let buf_perms = session
        .perms_mono
        .get(cache_key)
        .ok_or(Error::MalformedInfo("perms cache missing"))?;
    exec::set_kernel_arg_buffer(&symbols, kernel, 0, buf_perms)?;
    for (slot, buffer) in leaf_buffers.iter().enumerate() {
        let arg = u32::try_from(slot)
            .ok()
            .and_then(|s| s.checked_add(1))
            .ok_or(Error::SizeMismatch("leaf arg"))?;
        exec::set_kernel_arg_buffer(&symbols, kernel, arg, buffer)?;
    }
    let out_arg = u32::try_from(leaf_buffers.len())
        .ok()
        .and_then(|n| n.checked_add(1))
        .ok_or(Error::SizeMismatch("out arg"))?;
    exec::set_kernel_arg_buffer(&symbols, kernel, out_arg, &buf_out)?;
    let mut arg = out_arg.saturating_add(1);
    let count = u32::try_from(total).map_err(|_| Error::SizeMismatch("count"))?;
    exec::set_kernel_arg_bytes(&symbols, kernel, arg, &count.to_le_bytes())?;
    arg = arg.saturating_add(1);
    let vol_size_u32 = u32::try_from(vol_size).map_err(|_| Error::SizeMismatch("vol_size"))?;
    exec::set_kernel_arg_bytes(&symbols, kernel, arg, &vol_size_u32.to_le_bytes())?;
    arg = arg.saturating_add(1);
    exec::set_kernel_arg_buffer(&symbols, kernel, arg, desc_buffer)?;
    let multiple = usize::try_from(kernel.preferred_multiple(&symbols, device_raw))
        .map_err(|_| Error::SizeMismatch("multiple"))?;
    let global = padded(total, multiple)?;
    exec::launch_recorded(session, program_index, global, "mono_batched", total)?;
    Ok(buf_out)
}

fn aligned_with_cell(volume: &VolumeSpec, cell_size: [i32; 3]) -> bool {
    (0..3).all(|i| {
        volume.steps.get(i).copied().unwrap_or(1) == cell_size.get(i).copied().unwrap_or(1)
            && volume
                .minimum
                .get(i)
                .copied()
                .unwrap_or(0)
                .rem_euclid(cell_size.get(i).copied().unwrap_or(1))
                == 0
    })
}

#[expect(
    clippy::too_many_lines,
    reason = "batched segment dispatch: aligned/step1/fallback paths plus pointwise assembly"
)]
fn eval_batch_mono(
    session: &mut exec::Session,
    dump: &GraphDump,
    fid: usize,
    volumes: &[VolumeSpec],
    options: &str,
    world_field: &dyn Fn(&str, &VolumeSpec) -> Vec<f32>,
) -> std::result::Result<(Buffer, usize), String> {
    let total: usize = volumes.iter().map(VolumeSpec::size).sum();
    let node = dump
        .nodes
        .get(&fid)
        .ok_or_else(|| format!("missing node {fid}"))?
        .clone();
    if session.fission_cache {
        if let DumpNode::Cache(input) = node {
            return eval_batch_mono(session, dump, input, volumes, options, world_field);
        }
    }
    if let DumpNode::Interpolated { input, xz, y } = node {
        let cell_size = [xz, y, xz];
        if volumes.iter().all(|v| aligned_with_cell(v, cell_size)) {
            return eval_batch_mono(session, dump, input, volumes, options, world_field);
        }
        let uniform_step1 = volumes.iter().all(|v| v.steps == [1; 3]);
        if uniform_step1 {
            let coarses: Vec<VolumeSpec> = volumes
                .iter()
                .map(|v| coarse_volume(v, cell_size))
                .collect();
            let uniform_coarse = coarses
                .first()
                .is_some_and(|first| coarses.iter().all(|c| c.sizes == first.sizes));
            if uniform_coarse && !session.fill_host {
                let (inner, _coarse_total) =
                    eval_batch_mono(session, dump, input, &coarses, options, world_field)?;
                let filled =
                    fill_device_batched(session, &inner, volumes, &coarses, cell_size, options)
                        .map_err(|e| e.to_string())?;
                session.release_buffer(crate::ffi::CL_MEM_READ_WRITE, inner);
                return Ok((filled, total));
            }
        }
        // Fallback: per-chunk mono evals concatenated on host.
        let mut all_values: Vec<f32> = Vec::with_capacity(total);
        for volume in volumes {
            let values = eval_segmented_mono(session, dump, fid, volume, options, world_field)
                .map_err(|e| e.to_string())?;
            all_values.extend_from_slice(&values);
        }
        let bytes = values_to_le_bytes(&all_values);
        let mut buf = session
            .acquire_buffer(crate::ffi::CL_MEM_READ_WRITE, bytes.len(), None)
            .map_err(|e| e.to_string())?;
        session
            .enqueue_write_pooled(&mut buf, &bytes)
            .map_err(|e| e.to_string())?;
        return Ok((buf, total));
    }
    // Pointwise segment over the concatenated batch.
    let mut leaves: Vec<usize> = Vec::new();
    collect_segment_leaves(dump, fid, &mut leaves, session.fission_cache);
    leaves.sort_unstable();
    leaves.dedup();
    let leaf_map: std::collections::BTreeMap<usize, usize> = leaves
        .iter()
        .enumerate()
        .map(|(slot, leaf)| (*leaf, slot))
        .collect();
    let mut leaf_buffers: Vec<Buffer> = Vec::with_capacity(leaves.len());
    for leaf in &leaves {
        let buffer = match dump.nodes.get(leaf) {
            Some(DumpNode::Interpolated { .. } | DumpNode::Cache(_)) => {
                let (buf, _points) =
                    eval_batch_mono(session, dump, *leaf, volumes, options, world_field)?;
                buf
            }
            Some(DumpNode::WorldField(name)) => {
                let mut values: Vec<f32> = Vec::with_capacity(total);
                for volume in volumes {
                    values.extend_from_slice(&world_field(name, volume));
                }
                let bytes = values_to_le_bytes(&values);
                let mut buf = session
                    .acquire_buffer(crate::ffi::CL_MEM_READ_ONLY, bytes.len(), None)
                    .map_err(|e| e.to_string())?;
                session
                    .enqueue_write_pooled(&mut buf, &bytes)
                    .map_err(|e| e.to_string())?;
                buf
            }
            _ => {
                return Err(format!(
                    "segment leaf {leaf} is not interpolated/worldfield"
                ))
            }
        };
        leaf_buffers.push(buffer);
    }
    let key = (
        std::ptr::from_ref(dump).addr(),
        fid,
        leaf_map.iter().map(|(k, v)| (*k, *v)).collect::<Vec<_>>(),
    );
    let prepared = if let Some(cached) = session.prepared_batched.get(&key) {
        std::sync::Arc::clone(cached)
    } else {
        let prepared = std::sync::Arc::new(prepare_segmented_batched(dump, fid, &leaf_map)?);
        session
            .prepared_batched
            .insert(key.clone(), std::sync::Arc::clone(&prepared));
        prepared
    };
    let desc = build_descriptors(volumes, None, [0; 3]);
    let buf_desc = upload_descriptors(session, &desc).map_err(|e| e.to_string())?;
    let vol_size = volumes.first().map_or(0, VolumeSpec::size);
    let out_buffer = eval_prepared_batched_session(
        session,
        &prepared,
        vol_size,
        total,
        &leaf_buffers,
        &buf_desc,
        options,
        &key,
    )
    .map_err(|e| e.to_string())?;
    session.release_buffer(crate::ffi::CL_MEM_READ_ONLY, buf_desc);
    for buffer in leaf_buffers {
        session.release_buffer(crate::ffi::CL_MEM_READ_ONLY, buffer);
    }
    Ok((out_buffer, total))
}

/// Batched segmented evaluation (Phase 14.1): one launch per kernel
/// per batch of same-shaped chunks. Bit-identical to per-chunk
/// [`eval_segmented_mono`].
///
/// # Errors
/// Non-uniform batch shapes, unsupported nodes, or driver failures.
pub(crate) fn eval_segmented_batched_mono(
    session: &mut exec::Session,
    dump: &GraphDump,
    root: usize,
    volumes: &[VolumeSpec],
    options: &str,
    world_field: &dyn Fn(&str, &VolumeSpec) -> Vec<f32>,
) -> Result<Vec<Vec<f32>>> {
    session.check_panic_fault();
    if volumes.is_empty() {
        return Ok(Vec::new());
    }
    let Some(first) = volumes.first().copied() else {
        return Ok(Vec::new());
    };
    if !volumes
        .iter()
        .all(|v| v.sizes == first.sizes && v.steps == first.steps)
    {
        return Err(Error::UnsupportedGraph(
            "batched eval requires uniform sizes/steps".to_string(),
        ));
    }
    let (buffer, total) = eval_batch_mono(session, dump, root, volumes, options, world_field)
        .map_err(Error::UnsupportedGraph)?;
    let synthetic = VolumeSpec {
        sizes: [total, 1, 1],
        minimum: [0, 0, 0],
        steps: [1, 1, 1],
    };
    let values = readback_mono_buffer(session, buffer, &synthetic)?;
    let vol_size = first.size();
    if vol_size == 0 {
        return Ok(volumes.iter().map(|_| Vec::new()).collect());
    }
    let mut out = Vec::with_capacity(volumes.len());
    for chunk in values.chunks(vol_size) {
        out.push(chunk.to_vec());
    }
    Ok(out)
}

/// Monolithic segmented evaluation (Phase 11.3/11.4): returns host values
/// bit-identical to the segmented reference with device-resident chaining.
///
/// # Errors
/// Unsupported node kinds inside segments, or driver failures.
pub(crate) fn eval_segmented_mono(
    session: &mut exec::Session,
    dump: &GraphDump,
    root: usize,
    volume: &VolumeSpec,
    options: &str,
    world_field: &dyn Fn(&str, &VolumeSpec) -> Vec<f32>,
) -> Result<Vec<f32>> {
    let buffer = eval_segmented_mono_enqueue(session, dump, root, volume, options, world_field)?;
    readback_mono_buffer(session, buffer, volume)
}
