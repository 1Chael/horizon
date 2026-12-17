//! Phase 3 (OpenCL plan) oracle dump: production Perlin/Smeared/Stack leaf
//! outputs for fixed domain points, for the standalone worldgen-ocl L1 gate.
//! Read-only: prints nothing to production paths; writes one text file.

use horizon_core::density::BlendedNoise;
use horizon_core::density::DensitySampler;
use horizon_core::noise::{Noise, NoiseStack, PerlinNoise, SmearedPerlinNoise};
use horizon_core::random::LegacyRandom;
use std::io::Write;
use std::sync::Arc;

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn domain_points(count: usize) -> Vec<[f64; 3]> {
    let mut state = 42u64;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let cat = i % 10;
        let r = |state: &mut u64| (splitmix(state) % 2_000_001) as i64 - 1_000_000;
        let (cx, cy, cz) = match cat {
            0 => (16_777_216.0 + (r(&mut state) % 3) as f64 - 1.0, 0.0, -16_777_216.0),
            1 => (33_554_432.0, -64.0, -33_554_431.0),
            2 => (-30_000_000.0 + r(&mut state) as f64 * 30.0, 320.0, 29_999_999.0),
            3 => (0.0, 0.0, 0.0),
            4 => (-64.0, -2032.0, 64.0),
            5 => (12345.678, 2031.0, -9876.543),
            _ => (
                r(&mut state) as f64 * 30.0 + (splitmix(&mut state) % 1000) as f64 / 1000.0,
                (splitmix(&mut state) % 385) as f64 - 64.0,
                r(&mut state) as f64 * 30.0,
            ),
        };
        out.push([cx, cy, cz]);
    }
    out
}

fn table_lines(out: &mut impl Write, prefix: &str, table: &horizon_core::noise::GradientTable) {
    let offsets = table.offsets();
    let mut perm_hex = String::with_capacity(512);
    for b in table.permutations() {
        perm_hex.push_str(&format!("{b:02x}"));
    }
    writeln!(
        out,
        "{prefix} offsets {:016x} {:016x} {:016x}",
        offsets[0].to_bits(),
        offsets[1].to_bits(),
        offsets[2].to_bits()
    )
    .unwrap();
    writeln!(out, "{prefix} permutations {perm_hex}").unwrap();
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: opencl_leaf_dump <out.txt>");
    let count: usize = std::env::args()
        .nth(2)
        .and_then(|s| s.parse().ok())
        .unwrap_or(1_048_576);
    let points = domain_points(count);
    let mut file = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
    let mut rng = LegacyRandom::new(1234);

    // Section: single Perlin (unscaled + 0.25-scaled expectations).
    let perlin = PerlinNoise::new(&mut rng);
    table_lines(&mut file, "perlin_single", perlin.table());
    writeln!(file, "section perlin_single").unwrap();
    for p in &points {
        let v = perlin.get3(p[0], p[1], p[2]);
        let vs = perlin.get3(p[0] * 0.25, p[1] * 0.25, p[2] * 0.25);
        writeln!(
            file,
            "{:016x} {:016x} {:016x} {:08x} {:08x}",
            p[0].to_bits(),
            p[1].to_bits(),
            p[2].to_bits(),
            v.to_bits(),
            vs.to_bits()
        )
        .unwrap();
    }

    // Section: 4-layer Perlin stack.
    let mut builder = NoiseStack::builder();
    let freqs = [1.0f64, 0.5, 0.25, 0.125];
    let amps = [0.5f32, 0.25, 0.125, 0.0625];
    for i in 0..4 {
        let layer = PerlinNoise::new(&mut rng);
        table_lines(&mut file, &format!("stack_layer{i}"), layer.table());
        writeln!(
            file,
            "stack_layer{i} freq {:016x} amp {:08x}",
            freqs[i].to_bits(),
            amps[i].to_bits()
        )
        .unwrap();
        builder.add(Arc::new(layer), freqs[i], amps[i]);
    }
    let stack = builder.build().unwrap();
    writeln!(file, "section perlin_stack4").unwrap();
    for p in &points {
        let v = stack.get3(p[0], p[1], p[2]);
        writeln!(
            file,
            "{:016x} {:016x} {:016x} {:08x} {:08x}",
            p[0].to_bits(),
            p[1].to_bits(),
            p[2].to_bits(),
            v.to_bits(),
            v.to_bits()
        )
        .unwrap();
    }

    // Section: smeared single (fudge scale 3.0).
    let smeared = SmearedPerlinNoise::new(&mut rng, 3.0);
    table_lines(&mut file, "smeared_single", smeared.table());
    writeln!(file, "section smeared_single").unwrap();
    for p in &points {
        let v = smeared.get3(p[0], p[1], p[2]);
        writeln!(
            file,
            "{:016x} {:016x} {:016x} {:08x} {:08x}",
            p[0].to_bits(),
            p[1].to_bits(),
            p[2].to_bits(),
            v.to_bits(),
            v.to_bits()
        )
        .unwrap();
    }
    {
        let mut file2 = std::io::BufWriter::new(std::fs::File::create(format!("{path}.blended")).unwrap());
        dump_blended_section(&mut file2, &points);
    }
    eprintln!("wrote {path}");
}


struct LayerDump {
    offsets: [f64; 3],
    perm: [u8; 256],
    freq: f64,
    amp: f32,
    smear: f64,
}

/// Replicates production `create_blended_fbm` while retaining concrete tables.
fn manual_blended_fbm(
    random: &mut LegacyRandom,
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
            smear: smear * frequency,
        });
        builder.add(Arc::new(layer), frequency, amplitude as f32);
        frequency /= 2.0;
        amplitude *= 2.0;
    }
    (builder.build().unwrap(), layers)
}

fn dump_blended_section(file: &mut impl Write, points: &[[f64; 3]]) {
    let definition = BlendedNoise {
        xz_scale: 1.0,
        y_scale: 1.0,
        xz_factor: 80.0,
        y_factor: 160.0,
        smear_scale_multiplier: 8.0,
    };
    // Manual stacks (tables retained) with the same seeded stream as compile().
    let mut rng = LegacyRandom::new(4242);
    let smear = (684.412 * definition.y_scale) * definition.smear_scale_multiplier;
    let main_smear = smear / definition.y_factor;
    let (min_stack, min_layers) =
        manual_blended_fbm(&mut rng, -15, smear, 0.9999847412109375);
    let (max_stack, max_layers) =
        manual_blended_fbm(&mut rng, -15, smear, 0.9999847412109375);
    let (main_stack, main_layers) = manual_blended_fbm(&mut rng, -7, main_smear, 12.75);
    // Cross-check manual stacks against production create_fbm_set stacks.
    let mut rng2 = LegacyRandom::new(4242);
    let prod = definition.create_fbm_set(&mut rng2).unwrap();
    for probe in points.iter().take(64) {
        assert_eq!(min_stack.get3(probe[0], probe[1], probe[2]).to_bits(), prod.min_limit.get3(probe[0], probe[1], probe[2]).to_bits());
        assert_eq!(max_stack.get3(probe[0], probe[1], probe[2]).to_bits(), prod.max_limit.get3(probe[0], probe[1], probe[2]).to_bits());
        assert_eq!(main_stack.get3(probe[0], probe[1], probe[2]).to_bits(), prod.main.get3(probe[0], probe[1], probe[2]).to_bits());
    }
    eprintln!("MANUAL_MATCH min/max/main OK");

    let xz = 684.412 * definition.xz_scale;
    let ys = 684.412 * definition.y_scale;
    writeln!(file, "blended_scales {:016x} {:016x} {:016x} {:016x}", xz.to_bits(), ys.to_bits(), (xz / definition.xz_factor).to_bits(), (ys / definition.y_factor).to_bits()).unwrap();
    for (stack_name, layers) in [
        ("blended_min", &min_layers),
        ("blended_max", &max_layers),
        ("blended_main", &main_layers),
    ] {
        for (i, layer) in layers.iter().enumerate() {
            writeln!(file, "{stack_name}_{i} offsets {:016x} {:016x} {:016x}", layer.offsets[0].to_bits(), layer.offsets[1].to_bits(), layer.offsets[2].to_bits()).unwrap();
            let mut hex = String::new();
            for b in layer.perm {
                hex.push_str(&format!("{b:02x}"));
            }
            writeln!(file, "{stack_name}_{i} permutations {hex}").unwrap();
            writeln!(file, "{stack_name}_{i} freq {:016x} amp {:08x} smear {:016x}", layer.freq.to_bits(), layer.amp.to_bits(), layer.smear.to_bits()).unwrap();
        }
    }
    writeln!(file, "section old_blended").unwrap();
    let sampler = definition.compile(&mut LegacyRandom::new(4242)).unwrap();
    let mut ctx = horizon_core::density::SamplerContext::default();
    let mut state = 777u64;
    for i in 0..points.len() {
        let cat = i % 8;
        let r = |state: &mut u64| (splitmix(state) % 80_001) as i64 - 40_000;
        let pos = match cat {
            0 => [24_512i64, 0, -24_512],
            1 => [-24_511, -64, 24_513],
            2 => [0, 0, 0],
            _ => [r(&mut state), (splitmix(&mut state) % 385) as i64 - 64, r(&mut state)],
        };
        let v = sampler.sample_value(&mut ctx, [pos[0] as i32, pos[1] as i32, pos[2] as i32]).unwrap();
        writeln!(file, "{:x} {:x} {:x} {:08x}", pos[0] as i64 as u64, pos[1] as i64 as u64, pos[2] as i64 as u64, v.to_bits()).unwrap();
    }
}
