//! Phase 64: execute the **emitter's** SPIR-V on a real Vulkan device through
//! wgpu's `SPIRV_SHADER_PASSTHROUGH` and compare to the **production sampler**
//! (`horizon_core::density` `DensitySampler`s), not to `DensityProgram::evaluate`.
//!
//! ## Which SPIR-V this executes
//!
//! The module assembled and dispatched here is `DensityProgram::spirv(label)`
//! output (`crates/horizon-core/src/density/spirv.rs`): text SPIR-V emitted
//! case-by-case from `DensityProgram`, `spirv-as --target-env vulkan1.3`, then
//! `wgpu::create_shader_module_passthrough`, `Backend::Vulkan`,
//! `Features::PASSTHROUGH_SHADERS`, `LocalSize 64 1 1`, output `amp *
//! program(sample)`. `--float-controls` additionally asks for
//! `SPV_KHR_float_controls2` `DenormPreserve` + `SignedZeroInfNanPreserve 32`.
//!
//! This is NOT `perlin_spirv_probe`, which executes the hand-written
//! `examples/spv/perlin_ladder.spvasm` (a separate stride-48 module, vs. the
//! emitter's stride-64 `Point`, `block` member, explicit non-FMA amp multiply)
//! against the `DensityProgram::evaluate` mirror. Phase 64 measures emitter
//! output vs. production.
//!
//! Needs `spirv-as` + `spirv-val` on PATH and a Vulkan adapter.
//!
//! Run: `cargo run --profile fast -p horizon-client --example density_spirv_emitter_probe [-- --float-controls]`

use horizon_core::density::program::{BinaryKind, DensityProgram, PerlinProgram, UnaryKind};
use horizon_core::density::{
    BinaryOp, BinarySampler, ConstantSampler, CubicSpline, DensitySampler, DensityValue,
    LerpSampler, SamplerContext, SplinePoint, SplineSampler, UnaryOp, UnarySampler,
};
use horizon_core::noise::{PerlinNoise, wrap};
use horizon_core::random::LegacyRandom;
use std::process::Command;
use std::sync::Arc;
use wgpu::util::DeviceExt;

const N: usize = 60_000;
/// Edge values as raw bits (same list as `density_compare_audit`): subnormals,
/// signed zeros, NaN payloads, infinities.
const EDGES: [u32; 24] = [
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x8000_0001,
    0x0000_0002,
    0x007f_ffff,
    0x807f_ffff,
    0x0080_0000,
    0x8080_0000,
    0x3f80_0000,
    0xbf80_0000,
    0x3f7f_ffff,
    0x3f80_0001,
    0x3f00_0000,
    0xbf00_0000,
    0x3f00_0001,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0x7fa0_0001,
    0xffc0_1234,
    0x484f_5249,
];

const GRADIENTS: [[f32; 4]; 16] = [
    [1., 1., 0., 0.],
    [-1., 1., 0., 0.],
    [1., -1., 0., 0.],
    [-1., -1., 0., 0.],
    [1., 0., 1., 0.],
    [-1., 0., 1., 0.],
    [1., 0., -1., 0.],
    [-1., 0., -1., 0.],
    [0., 1., 1., 0.],
    [0., -1., 1., 0.],
    [0., 1., -1., 0.],
    [0., -1., -1., 0.],
    [1., 1., 0., 0.],
    [0., -1., 1., 0.],
    [-1., 1., 0., 0.],
    [0., -1., -1., 0.],
];

/// Emitter `Point`: `v4i cell @0`, `v4f off @16`, `v3i block @32`,
/// `f32 fade_y @44`, `f32 amp @48`, member5 `@52`, **stride 64**.
#[repr(C, align(4))]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct EmitterPoint {
    cell: [i32; 4],
    off: [f32; 4],
    block: [i32; 3],
    fade_y: f32,
    amp: f32,
    member5: f32,
    pad: [u32; 2],
}
impl EmitterPoint {
    fn blank(amp: f32) -> Self {
        Self {
            cell: [0; 4],
            off: [0.0; 4],
            block: [0; 3],
            fade_y: 0.0,
            amp,
            member5: 0.0,
            pad: [0; 2],
        }
    }
}

fn assemble(label: &str, text: &str) -> Vec<u32> {
    let dir = std::env::temp_dir().join(format!("density-spirv-emit-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let asm = dir.join(format!("{label}.spvasm"));
    let spv = dir.join(format!("{label}.spv"));
    std::fs::write(&asm, text).expect("write asm");
    let assembled = Command::new("spirv-as")
        .args(["--target-env", "vulkan1.3", "-o"])
        .arg(&spv)
        .arg(&asm)
        .status()
        .expect("spirv-as not found on PATH (install spirv-tools)");
    assert!(assembled.success(), "spirv-as failed on {label}");
    let validated = Command::new("spirv-val")
        .args(["--target-env", "vulkan1.3"])
        .arg(&spv)
        .status()
        .expect("spirv-val not found on PATH");
    assert!(validated.success(), "spirv-val rejected {label}");
    let bytes = std::fs::read(&spv).expect("read spv");
    assert_eq!(bytes.len() % 4, 0, "{label}: not word aligned");
    bytes
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect()
}

/// Add SPV_KHR_float_controls2 preservation to emitted text (works on
/// `DensityProgram::spirv` output; the emitter uses numeric ids, not `%main`).
fn with_float_controls(asm: &str) -> String {
    // find the GLSL.std.450 import id
    let glsl_id = asm
        .lines()
        .find(|l| l.contains("OpExtInstImport \"GLSL.std.450\""))
        .and_then(|l| l.strip_prefix('%'))
        .and_then(|l| l.split_whitespace().next())
        .map(|id| format!("%{id}"))
        .unwrap_or_else(|| "%glsl".to_owned());
    // find the `OpExecutionMode %N LocalSize` target id
    let main_id = asm
        .lines()
        .find(|l| l.contains("OpExecutionMode") && l.contains("LocalSize"))
        .and_then(|l| {
            l.strip_prefix("OpExecutionMode %")
                .or_else(|| l.strip_prefix("OpExecutionMode "))
        })
        .and_then(|l| l.split_whitespace().next())
        .map(|id| format!("%{}", id.trim_start_matches('%')))
        .unwrap_or_else(|| "%main".to_owned());
    let asm = asm.replacen(
        "OpCapability Shader\n",
        "OpCapability Shader\nOpCapability FloatControls2\nOpCapability DenormPreserve\nOpCapability SignedZeroInfNanPreserve\n",
        1,
    );
    let asm = asm.replacen(
        &format!("{glsl_id} = OpExtInstImport"),
        &format!("OpExtension \"SPV_KHR_float_controls2\"\n{glsl_id} = OpExtInstImport"),
        1,
    );
    // insert preservation execution modes after the LocalSize line for `main`
    let mut out = String::new();
    for line in asm.lines() {
        out.push_str(line);
        out.push('\n');
        if line.contains("OpExecutionMode") && line.contains("LocalSize") {
            out.push_str(&format!("OpExecutionMode {main_id} DenormPreserve 32\n"));
            out.push_str(&format!(
                "OpExecutionMode {main_id} SignedZeroInfNanPreserve 32\n"
            ));
        }
    }
    out
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    perm_buf: wgpu::Buffer,
    grad_buf: wgpu::Buffer,
}

fn run_gpu(gpu: &Gpu, label: &str, spv: Vec<u32>, points: &[EmitterPoint]) -> Vec<f32> {
    let device = &gpu.device;
    let queue = &gpu.queue;
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let module = unsafe {
        device.create_shader_module_passthrough(wgpu::ShaderModuleDescriptorPassthrough {
            label: Some(label),
            entry_points: std::borrow::Cow::Owned(vec![wgpu::PassthroughShaderEntryPoint {
                name: std::borrow::Cow::Borrowed("main"),
                workgroup_size: (64, 1, 1),
            }]),
            spirv: Some(std::borrow::Cow::Owned(spv)),
            ..Default::default()
        })
    };
    if let Some(error) = pollster::block_on(scope.pop()) {
        panic!("shader module {label}: {error}");
    }
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let entry = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    };
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries: &[
            entry(0, true),
            entry(1, false),
            entry(2, true),
            entry(3, true),
        ],
    });
    let real = points.len();
    // LocalSize 64: pad to a whole workgroup; emitter only guards ix < 60000.
    let count = real.div_ceil(64).max(1) * 64;
    let mut padded: Vec<EmitterPoint> = points.to_vec();
    padded.resize(count, EmitterPoint::blank(1.0));
    let point_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(&padded),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let out_bytes = (count * 4) as u64;
    let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: out_bytes,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let read_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: out_bytes,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: point_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: out_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: gpu.perm_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: gpu.grad_buf.as_entire_binding(),
            },
        ],
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(&layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    if let Some(error) = pollster::block_on(scope.pop()) {
        panic!("resources {label}: {error}");
    }
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let mut encoder =
        device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((count / 64) as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out_buf, 0, &read_buf, 0, out_bytes);
    queue.submit([encoder.finish()]);
    if let Some(error) = pollster::block_on(scope.pop()) {
        panic!("submit {label}: {error}");
    }
    read_buf.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    let _ = device.poll(wgpu::PollType::wait_indefinitely());
    let data = read_buf.slice(..).get_mapped_range().expect("map");
    let mut out: Vec<f32> = bytemuck::cast_slice(&data).to_vec();
    drop(data);
    read_buf.unmap();
    out.truncate(real);
    out
}

fn production(sampler: &Arc<dyn DensitySampler>, position: [i32; 3]) -> f32 {
    let mut context = SamplerContext::default();
    sampler
        .sample_value(&mut context, position)
        .unwrap_or(f32::NAN)
}

/// Production **bulk** path on a 1x1x1 volume; used to report scalar-vs-bulk.
fn production_bulk(sampler: &Arc<dyn DensitySampler>, position: [i32; 3]) -> f32 {
    let mut context = SamplerContext::default();
    let volume = horizon_core::noise::DensityVolume::new([1, 1, 1], position, [1, 1, 1]).unwrap();
    let mut buffer = vec![0.0f32; 1];
    sampler
        .sample_volume(&mut context, &mut buffer, volume)
        .unwrap_or(());
    buffer[0]
}

struct Report {
    name: String,
    tested: usize,
    scalar_mismatch: usize,
    bulk_mismatch: usize,
    /// mismatches where BOTH production and GPU are NaN but payloads differ
    /// (SPIR-V `OpFMul`/arithmetic NaN result is implementation-defined;
    /// `amp * value` with amp=1 still canonicalizes; Java JLS leaves NaN
    /// payload unspecified; counted separately, not as a failure).
    nan_payload: usize,
    first: Option<String>,
}

fn main() {
    let float_controls = std::env::args().any(|a| a == "--float-controls");
    let commit = Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .unwrap_or_else(|| "unknown".to_owned());
    let dirty = Command::new("git")
        .args(["status", "--porcelain"])
        .output()
        .ok()
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(true);
    let tree = if dirty { "dirty" } else { "clean" };

    let mut descriptor = wgpu::InstanceDescriptor::new_without_display_handle();
    descriptor.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::VULKAN);
    let instance = wgpu::Instance::new(descriptor);
    let adapter = pollster::block_on(wgpu::util::initialize_adapter_from_env_or_default(
        &instance, None,
    ))
    .expect("no adapter: needs Vulkan + SPIR-V passthrough");
    let info = adapter.get_info();
    let features = adapter.features();
    println!("commit {commit} tree {tree}");
    println!(
        "adapter: {} ({:?}, {:?}); driver {} {}; backend {:?}",
        info.name, info.device_type, info.driver, info.driver_info, info.backend, info.backend
    );
    println!(
        "wgpu passthrough_shaders={} float_controls_requested={float_controls}",
        features.contains(wgpu::Features::PASSTHROUGH_SHADERS)
    );
    assert_eq!(
        info.backend,
        wgpu::Backend::Vulkan,
        "SPIR-V passthrough needs Vulkan; WGPU_BACKEND=vulkan"
    );
    assert!(
        features.contains(wgpu::Features::PASSTHROUGH_SHADERS),
        "no PASSTHROUGH_SHADERS"
    );
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::PASSTHROUGH_SHADERS,
        ..Default::default()
    }))
    .expect("device");
    device.on_uncaptured_error(Arc::new(|e| panic!("wgpu error: {e}")));

    let mut random = LegacyRandom::new(0x5eed_1234);
    let noise = PerlinNoise::new(&mut random);
    let perlin = PerlinProgram::from_permutation(noise.table().permutations());
    let offsets = noise.table().offsets();
    let permutation: Vec<u32> = noise
        .table()
        .permutations()
        .iter()
        .map(|&v| u32::from(v))
        .collect();
    let perm_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("perm"),
        contents: bytemuck::cast_slice(&permutation),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let grad_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("grads"),
        contents: bytemuck::cast_slice(&GRADIENTS),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let gpu = Gpu {
        device,
        queue,
        perm_buf,
        grad_buf,
    };

    let mut reports = Vec::<Report>::new();
    let mut case_id = 0usize;

    // ---- emit one module, dispatch, compare to production -----------------
    let run_case = |name: &str,
                    program: &DensityProgram,
                    production_sampler: &Arc<dyn DensitySampler>,
                    points: &[EmitterPoint],
                    positions: &[[i32; 3]],
                    gpu_ref: &Gpu,
                    case_id: &mut usize,
                    reports: &mut Vec<Report>| {
        let text = program.spirv(name);
        let text = if float_controls {
            with_float_controls(&text)
        } else {
            text
        };
        let spv = assemble(&format!("case{}", *case_id), &text);
        *case_id += 1;
        let got = run_gpu(gpu_ref, name, spv, points);
        let mut scalar_mismatch = 0;
        let mut bulk_mismatch = 0;
        let mut nan_payload = 0;
        let mut first = None;
        let is_nan = |b: u32| f32::from_bits(b).is_nan();
        for (i, (g, pos)) in got.iter().zip(positions).enumerate() {
            let want_scalar = production(production_sampler, *pos);
            let want_bulk = production_bulk(production_sampler, *pos);
            let gb = g.to_bits();
            if gb != want_scalar.to_bits() {
                scalar_mismatch += 1;
                first.get_or_insert_with(|| {
                    format!(
                        "{name}[{i}] scalar want {:08x} got {gb:08x}",
                        want_scalar.to_bits()
                    )
                });
            }
            if gb != want_bulk.to_bits() {
                let payload_only = is_nan(gb) && is_nan(want_bulk.to_bits());
                if payload_only {
                    nan_payload += 1;
                } else {
                    bulk_mismatch += 1;
                }
            }
        }
        reports.push(Report {
            name: name.to_owned(),
            tested: got.len(),
            scalar_mismatch,
            bulk_mismatch,
            nan_payload,
            first,
        });
    };

    // ---- Perlin leaf vs production PerlinNoise::get3 ----------------------
    {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let mut points = Vec::with_capacity(N);
        let mut positions = Vec::with_capacity(N);
        let mut prod_points = Vec::with_capacity(N);
        for i in 0..N {
            let scale = [30_000_000.0, 1_000_000.0, 4096.0, 1.0, 16.0][i % 5];
            let jitter = |v: u64| (v as f64 / u64::MAX as f64 * 2.0 - 1.0) * scale;
            let mut point = [jitter(next()), jitter(next()), jitter(next())];
            if i % 7 == 0 {
                point = point.map(f64::round);
            }
            if i % 11 == 0 {
                point[0] = 16_777_215.0;
            }
            if i % 13 == 0 {
                point[2] = -16_777_216.0;
            }
            if i % 17 == 0 {
                point[1] = -64.0;
            }
            let mut shifted = [0.0f64; 3];
            let mut cell = [0i32; 3];
            let mut off = [0.0f32; 3];
            for a in 0..3 {
                shifted[a] = wrap(point[a]) + offsets[a];
                cell[a] = shifted[a].floor() as i32;
                off[a] = (shifted[a] - cell[a] as f64) as f32;
            }
            points.push(EmitterPoint {
                cell: [cell[0], cell[1], cell[2], 0],
                off: [off[0], off[1], off[2], 0.0],
                block: cell,
                fade_y: off[1],
                amp: 1.0,
                member5: 0.0,
                pad: [0; 2],
            });
            // production called at an integer position reconstructed so that
            // production's own f64 narrowing lands on the same cell/off.
            let pos = [
                point[0].round() as i32,
                point[1].round() as i32,
                point[2].round() as i32,
            ];
            positions.push(pos);
            prod_points.push(point);
        }
        // Compare against production `PerlinNoise::get3` at the SAME raw
        // coordinate, not the reconstructed integer `pos`. Use a custom check.
        let program = DensityProgram::Perlin(perlin.clone());
        let text = {
            let t = program.spirv("perlin");
            if float_controls {
                with_float_controls(&t)
            } else {
                t
            }
        };
        let spv = assemble(&format!("case{}", case_id), &text);
        case_id += 1;
        let got = run_gpu(&gpu, "perlin", spv, &points);
        let mut scalar_mismatch = 0;
        let mut first = None;
        for (i, g) in got.iter().enumerate() {
            let want = noise.get3(prod_points[i][0], prod_points[i][1], prod_points[i][2]);
            if g.to_bits() != want.to_bits() {
                scalar_mismatch += 1;
                first.get_or_insert_with(|| {
                    format!(
                        "perlin[{i}] scalar want {:08x} got {:08x}",
                        want.to_bits(),
                        g.to_bits()
                    )
                });
            }
        }
        reports.push(Report {
            name: "Perlin vs PerlinNoise::get3".to_owned(),
            tested: N,
            scalar_mismatch,
            bulk_mismatch: scalar_mismatch,
            nan_payload: 0,
            first,
        });
    }

    // ---- Constant ---------------------------------------------------------
    for &bits in &EDGES {
        let v = f32::from_bits(bits);
        let s: Arc<dyn DensitySampler> = Arc::new(ConstantSampler(v));
        run_case(
            "Constant",
            &DensityProgram::Constant(v),
            &s,
            &[EmitterPoint::blank(1.0)],
            &[[0, 0, 0]],
            &gpu,
            &mut case_id,
            &mut reports,
        );
    }

    // ---- Unary kinds vs production UnarySampler ---------------------------
    let unary_kinds = [
        ("Abs", UnaryKind::Abs, UnaryOp::Abs),
        ("Negate", UnaryKind::Negate, UnaryOp::Negate),
        ("Square", UnaryKind::Square, UnaryOp::Square),
        ("Cube", UnaryKind::Cube, UnaryOp::Cube),
        (
            "HalfNegative",
            UnaryKind::HalfNegative,
            UnaryOp::LeakyRelu(0.5),
        ),
        (
            "QuarterNegative",
            UnaryKind::QuarterNegative,
            UnaryOp::LeakyRelu(0.25),
        ),
        ("Reciprocal", UnaryKind::Reciprocal, UnaryOp::Reciprocal),
        ("Sign", UnaryKind::Sign, UnaryOp::Sign),
        ("Squeeze", UnaryKind::Squeeze, UnaryOp::Squeeze),
    ];
    for (label, kind, op) in unary_kinds {
        // constant child over EDGES
        for &bits in &EDGES {
            let v = f32::from_bits(bits);
            let child = DensityProgram::Constant(v);
            let prod_child: Arc<dyn DensitySampler> = Arc::new(ConstantSampler(v));
            let program = DensityProgram::Unary {
                kind,
                input: Box::new(child),
            };
            let sampler: Arc<dyn DensitySampler> = Arc::new(UnarySampler {
                input: prod_child,
                operation: op,
            });
            run_case(
                label,
                &program,
                &sampler,
                &[EmitterPoint::blank(1.0)],
                &[[0, 0, 0]],
                &gpu,
                &mut case_id,
                &mut reports,
            );
        }
    }

    // ---- production-scalar vs production-bulk note for UnaryOp ------------
    // (reported via bulk_mismatch column above)

    // ---- Clamp vs production UnaryOp::Clamp / DensityProgram::Clamp -------
    for (label, min, max) in [
        ("clamp(-1,1)", -1.0f32, 1.0f32),
        ("clamp(0,1)", 0.0f32, 1.0f32),
    ] {
        for &bits in &EDGES {
            let v = f32::from_bits(bits);
            let program = DensityProgram::Clamp {
                input: Box::new(DensityProgram::Constant(v)),
                min,
                max,
            };
            let sampler: Arc<dyn DensitySampler> = Arc::new(UnarySampler {
                input: Arc::new(ConstantSampler(v)),
                operation: UnaryOp::Clamp { min, max },
            });
            run_case(
                label,
                &program,
                &sampler,
                &[EmitterPoint::blank(1.0)],
                &[[0, 0, 0]],
                &gpu,
                &mut case_id,
                &mut reports,
            );
        }
    }

    // ---- Lerp vs production LerpSampler ----------------------------------
    let alphas = [
        0x0000_0000u32,
        0x8000_0000,
        0x0000_0001,
        0x3f00_0000,
        0x3e80_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x7f80_0000,
        0x7fc0_0000,
    ];
    for &a_bits in &alphas {
        let alpha = f32::from_bits(a_bits);
        let first = 1.0f32;
        let second = -1.0f32;
        let program = DensityProgram::Lerp {
            alpha: Box::new(DensityProgram::Constant(alpha)),
            first: Box::new(DensityProgram::Constant(first)),
            second: Box::new(DensityProgram::Constant(second)),
        };
        let sampler: Arc<dyn DensitySampler> = Arc::new(LerpSampler {
            alpha: Arc::new(ConstantSampler(alpha)),
            first: DensityValue::Constant(first),
            second: DensityValue::Constant(second),
        });
        run_case(
            "Lerp",
            &program,
            &sampler,
            &[EmitterPoint::blank(1.0)],
            &[[0, 0, 0]],
            &gpu,
            &mut case_id,
            &mut reports,
        );
    }

    // ---- Blend vs production LerpSampler::interpolate (same `blend`) ------
    for &a_bits in &alphas {
        let alpha = f32::from_bits(a_bits);
        let first = 0.25f32;
        let second = 0.75f32;
        let program = DensityProgram::Blend {
            alpha: Box::new(DensityProgram::Constant(alpha)),
            first: Box::new(DensityProgram::Constant(first)),
            second: Box::new(DensityProgram::Constant(second)),
        };
        let sampler: Arc<dyn DensitySampler> = Arc::new(LerpSampler {
            alpha: Arc::new(ConstantSampler(alpha)),
            first: DensityValue::Constant(first),
            second: DensityValue::Constant(second),
        });
        run_case(
            "Blend",
            &program,
            &sampler,
            &[EmitterPoint::blank(1.0)],
            &[[0, 0, 0]],
            &gpu,
            &mut case_id,
            &mut reports,
        );
    }

    // ---- Spline vs production SplineSampler (interior single segment) ----
    let (x0, x1, y0, y1, d0, d1) = (-2.0f32, 2.0f32, -0.75f32, 0.875f32, 0.125f32, -0.25f32);
    let spline = CubicSpline::multipoint(
        0usize,
        vec![
            SplinePoint {
                location: x0,
                value: CubicSpline::Constant(y0),
                derivative: d0,
            },
            SplinePoint {
                location: x1,
                value: CubicSpline::Constant(y1),
                derivative: d1,
            },
        ],
    )
    .unwrap();
    // input child = a perlin leaf; restrict comparison to interior inputs by
    // comparing emitter `Spline` against production `SplineSampler` where both
    // see the same child value. Use constant child sweep over interior values.
    let spline_child_values = [
        -1.5f32, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 0.25, -0.25, 1.75, -1.75,
    ];
    // `SplineSampler` needs a coordinate child. Rebuild per child.
    for v in spline_child_values {
        let prod_child: Arc<dyn DensitySampler> = Arc::new(ConstantSampler(v));
        let sampler = SplineSampler::new(&spline, std::slice::from_ref(&prod_child)).unwrap();
        let program = DensityProgram::Spline {
            input: Box::new(DensityProgram::Constant(v)),
            x0,
            x1,
            y0,
            y1,
            d0,
            d1,
        };
        let sampler: Arc<dyn DensitySampler> = Arc::new(sampler);
        run_case(
            "Spline",
            &program,
            &sampler,
            &[EmitterPoint::blank(1.0)],
            &[[0, 0, 0]],
            &gpu,
            &mut case_id,
            &mut reports,
        );
    }

    // ---- Binary kinds vs production BinarySampler ------------------------
    let binary_kinds = [
        ("Add", BinaryKind::Add, BinaryOp::Add),
        ("Subtract", BinaryKind::Subtract, BinaryOp::Subtract),
        ("Multiply", BinaryKind::Multiply, BinaryOp::Multiply),
        ("Divide", BinaryKind::Divide, BinaryOp::Divide),
        (
            "Minimum",
            BinaryKind::Minimum,
            BinaryOp::Minimum {
                right_min: f32::NEG_INFINITY,
            },
        ),
        (
            "Maximum",
            BinaryKind::Maximum,
            BinaryOp::Maximum {
                right_max: f32::INFINITY,
            },
        ),
    ];
    for (label, kind, op) in binary_kinds {
        // constant LEFT over edges, constant right = 1.5 (non-foldable-ish)
        for &bits in &EDGES {
            let v = f32::from_bits(bits);
            let right = 1.5f32;
            let program = DensityProgram::Binary {
                kind,
                left: Box::new(DensityProgram::Constant(v)),
                right: Box::new(DensityProgram::Constant(right)),
            };
            let sampler: Arc<dyn DensitySampler> = Arc::new(BinarySampler {
                left: Arc::new(ConstantSampler(v)),
                right: Arc::new(ConstantSampler(right)),
                operation: op,
            });
            run_case(
                label,
                &program,
                &sampler,
                &[EmitterPoint::blank(1.0)],
                &[[0, 0, 0]],
                &gpu,
                &mut case_id,
                &mut reports,
            );
        }
    }
    // raw divide with NON-constant right vs production BinaryOp::Divide
    for &bits in &EDGES {
        let v = f32::from_bits(bits);
        let right = 0.375f32;
        let program = DensityProgram::Binary {
            kind: BinaryKind::Divide,
            left: Box::new(DensityProgram::Constant(v)),
            right: Box::new(DensityProgram::Constant(right)),
        };
        let sampler: Arc<dyn DensitySampler> = Arc::new(BinarySampler {
            left: Arc::new(ConstantSampler(v)),
            right: Arc::new(ConstantSampler(right)),
            operation: BinaryOp::Divide,
        });
        run_case(
            "Divide-raw(nonconst-right-form)",
            &program,
            &sampler,
            &[EmitterPoint::blank(1.0)],
            &[[0, 0, 0]],
            &gpu,
            &mut case_id,
            &mut reports,
        );
    }

    // ---- Folded divide: x / c  ==  production UnaryOp::Multiply(1.0/c) ---
    // production `DensityCompiler::compile_binary` + `try_export_to_program`
    // fold a constant right into multiply-by-reciprocal; emitter receives
    // `BinaryKind::Multiply` with `Constant(1.0/c)`. NOT raw OpFDiv.
    for &c_bits in &EDGES {
        let c = f32::from_bits(c_bits);
        if !c.is_finite() || c == 0.0 {
            continue;
        }
        let inv = 1.0f32 / c;
        let v = 0.375f32;
        let folded_prog = DensityProgram::Binary {
            kind: BinaryKind::Multiply,
            left: Box::new(DensityProgram::Constant(v)),
            right: Box::new(DensityProgram::Constant(inv)),
        };
        let folded_prod: Arc<dyn DensitySampler> = Arc::new(UnarySampler {
            input: Arc::new(ConstantSampler(v)),
            operation: UnaryOp::Multiply(inv),
        });
        run_case(
            "folded-divide x/c -> x*(1/c)",
            &folded_prog,
            &folded_prod,
            &[EmitterPoint::blank(1.0)],
            &[[0, 0, 0]],
            &gpu,
            &mut case_id,
            &mut reports,
        );
    }

    // ---- print ------------------------------------------------------------
    println!("\nfloat_controls={float_controls}");
    println!(
        "reference = production sampler; 'bulk'=sample_volume (emitter is a bulk path), 'scalar'=sample_value"
    );
    println!(
        "{:<44} {:>8} {:>9} {:>9} {:>9}",
        "case", "tested", "bulk miss", "nan-pay", "scalar miss"
    );
    let mut total_scalar = 0usize;
    let mut total_bulk = 0usize;
    let mut total_nan = 0usize;
    let mut total_tested = 0usize;
    // aggregate by name
    let mut agg: Vec<(String, usize, usize, usize, usize, Option<String>)> = Vec::new();
    for r in &reports {
        total_scalar += r.scalar_mismatch;
        total_bulk += r.bulk_mismatch;
        total_nan += r.nan_payload;
        total_tested += r.tested;
        if let Some(slot) = agg.iter_mut().find(|(n, _, _, _, _, _)| *n == r.name) {
            slot.1 += r.tested;
            slot.2 += r.bulk_mismatch;
            slot.3 += r.nan_payload;
            slot.4 += r.scalar_mismatch;
            if slot.5.is_none() {
                slot.5 = r.first.clone();
            }
        } else {
            agg.push((
                r.name.clone(),
                r.tested,
                r.bulk_mismatch,
                r.nan_payload,
                r.scalar_mismatch,
                r.first.clone(),
            ));
        }
    }
    for (name, tested, bulk, nan, scalar, first) in &agg {
        println!(
            "{name:<44} {tested:>8} {bulk:>9} {nan:>9} {scalar:>9}{}",
            first.clone().map(|f| format!("  {f}")).unwrap_or_default()
        );
    }
    println!(
        "TOTAL tested {total_tested}; bulk mismatches {total_bulk}; NaN-payload notes {total_nan}; scalar mismatches {total_scalar}"
    );
    // exit nonzero only on non-NaN-payload divergence vs production BULK.
    let failed = total_bulk > 0;
    if failed {
        std::process::exit(1);
    }
}
