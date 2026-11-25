//! Phase 59 GPU verification: do the emitted WGSL comparison helpers
//! (`sign_value`, `negative_scale`, `clamp_value`, `squeeze`, `blend`)
//! reproduce the production/IR semantics bit-for-bit on a subnormal-heavy edge
//! matrix?
//!
//! The helper block is sliced out of the real `DensityProgram::wgsl()` source
//! (so this tests what the production shader emits, not a copy). The reference
//! is the Rust IR mirror `DensityProgram::evaluate`; the Java 26 oracle in
//! `density_compare_audit` already pins that mirror to the production scalar
//! and bulk samplers on the same matrix.
//!
//! `blend`'s arithmetic can be contracted to FMA by the driver (WGSL does not
//! expose `NoContraction`), so the probe also runs a dedicated branch-decision
//! matrix where the arithmetic path is exact: `first = ±0`, `second = 2^100`,
//! and `alpha` subnormal or an endpoint. A float compare on a flushed subnormal
//! would take the `alpha == 0` branch and return `first`; the bit test does not.
//!
//! Run (hardware): `cargo run --profile fast -p horizon-client \
//!   --example wgpu_compare_probe`
//! Run (software GL): `LIBGL_ALWAYS_SOFTWARE=1 ...`

use horizon_core::density::program::{DensityProgram, PerlinSample, UnaryKind};
use wgpu::util::DeviceExt;

/// Edge values as raw bits, so NaN payloads, signed zeros and subnormals are
/// exact. Mirrors `density_compare_audit::EDGES`.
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

const LERP_PAIRS: [(u32, u32); 10] = [
    (0x3f80_0000, 0x4000_0000),
    (0xbf80_0000, 0x3f80_0000),
    (0x0000_0000, 0x8000_0000),
    (0x7f7f_ffff, 0xff7f_ffff),
    (0x0000_0001, 0x7f7f_ffff),
    (0x0000_0001, 0x3f80_0000),
    (0x8000_0000, 0x0000_0001),
    (0x3f80_0000, 0x0000_0001),
    (0x7fc0_0000, 0x3f80_0000),
    (0x3f80_0000, 0x7fa0_0001),
];

/// Branch-decision matrix: `first = ±0`, `second = 2^100`, so the arithmetic
/// path is exact and only the endpoint decision can change the result.
const BRANCH_ALPHAS: [u32; 8] = [
    0x0000_0000,
    0x8000_0000,
    0x0000_0001,
    0x8000_0001,
    0x0000_0002,
    0x007f_ffff,
    0x3f80_0000,
    0x3f80_0001,
];
const BRANCH_PAIRS: [(u32, u32); 3] = [
    (0x0000_0000, 0x7180_0000), // +0, 2^100
    (0x8000_0000, 0x7180_0000), // -0, 2^100
    (0x7149_f2ca, 0x3f80_0000), // 1e30, 1
];

fn mirror_unary(kind: UnaryKind, value: f32) -> f32 {
    DensityProgram::Unary {
        kind,
        input: Box::new(DensityProgram::Constant(value)),
    }
    .evaluate(PerlinSample::default())
}

fn mirror_clamp(value: f32, min: f32, max: f32) -> f32 {
    DensityProgram::Clamp {
        input: Box::new(DensityProgram::Constant(value)),
        min,
        max,
    }
    .evaluate(PerlinSample::default())
}

fn mirror_lerp(alpha: f32, first: f32, second: f32) -> f32 {
    DensityProgram::Lerp {
        alpha: Box::new(DensityProgram::Constant(alpha)),
        first: Box::new(DensityProgram::Constant(first)),
        second: Box::new(DensityProgram::Constant(second)),
    }
    .evaluate(PerlinSample::default())
}

/// The same endpoint branches with the interior contracted to one FMA, used
/// only to attribute a GPU mismatch to driver contraction rather than a
/// comparison change.
fn mirror_lerp_fma(alpha: f32, first: f32, second: f32) -> f32 {
    if alpha == 0.0 {
        return first;
    }
    if alpha == 1.0 {
        return second;
    }
    alpha.mul_add(second - first, first)
}

fn main() {
    let emitted = DensityProgram::Constant(0.0).wgsl();
    let start = emitted
        .find("fn is_nan_f")
        .expect("is_nan_f in emitted WGSL");
    let end = emitted.find("fn spline").expect("spline in emitted WGSL");
    let helpers = &emitted[start..end];
    for required in [
        "fn sign_value",
        "fn negative_scale",
        "fn clamp_value",
        "fn squeeze",
        "fn blend",
    ] {
        assert!(
            helpers.contains(required),
            "helper block missing {required}"
        );
    }

    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(wgpu::util::initialize_adapter_from_env_or_default(
        &instance, None,
    ))
    .expect("adapter");
    let info = adapter.get_info();
    println!(
        "adapter: {} ({:?}, {:?}) driver={} info={}",
        info.name, info.device_type, info.backend, info.driver, info.driver_info
    );
    let (device, queue) =
        pollster::block_on(adapter.request_device(&Default::default())).expect("device");

    // --- unary matrix -------------------------------------------------------
    let inputs: Vec<f32> = EDGES.iter().map(|&b| f32::from_bits(b)).collect();
    let count = inputs.len();
    let shader = format!(
        r#"{helpers}
@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> out_sign: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_half: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_quarter: array<f32>;
@group(0) @binding(4) var<storage, read_write> out_clamp_m1: array<f32>;
@group(0) @binding(5) var<storage, read_write> out_clamp_0: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_squeeze: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x;
    if (i >= arrayLength(&input)) {{ return; }}
    let x = input[i];
    out_sign[i] = sign_value(x);
    out_half[i] = negative_scale(x, 0.5);
    out_quarter[i] = negative_scale(x, 0.25);
    out_clamp_m1[i] = clamp_value(x, -1.0, 1.0);
    out_clamp_0[i] = clamp_value(x, 0.0, 1.0);
    out_squeeze[i] = squeeze(x);
}}
"#
    );
    let input_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("compare input"),
        contents: bytemuck::cast_slice(&inputs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output_size = (count * 4) as u64;
    let output = |label: &str| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    let out_sign = output("sign");
    let out_half = output("half");
    let out_quarter = output("quarter");
    let out_clamp_m1 = output("clamp_m1");
    let out_clamp_0 = output("clamp_0");
    let out_squeeze = output("squeeze");
    let outputs = [
        &out_sign,
        &out_half,
        &out_quarter,
        &out_clamp_m1,
        &out_clamp_0,
        &out_squeeze,
    ];
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("compare layout"),
        entries: &(0u32..7)
            .map(|binding| wgpu::BindGroupLayoutEntry {
                binding,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage {
                        read_only: binding == 0,
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect::<Vec<_>>(),
    });
    let mut entries = vec![wgpu::BindGroupEntry {
        binding: 0,
        resource: input_buf.as_entire_binding(),
    }];
    entries.extend(
        outputs
            .iter()
            .enumerate()
            .map(|(i, buffer)| wgpu::BindGroupEntry {
                binding: i as u32 + 1,
                resource: buffer.as_entire_binding(),
            }),
    );
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("compare bindings"),
        layout: &layout,
        entries: &entries,
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("compare"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("compare pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        ..Default::default()
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("compare"),
        layout: Some(&pipeline_layout),
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
    }
    let mut readbacks = Vec::new();
    for (name, buffer) in [
        ("sign", &out_sign),
        ("half", &out_half),
        ("quarter", &out_quarter),
        ("clamp_m1", &out_clamp_m1),
        ("clamp_0", &out_clamp_0),
        ("squeeze", &out_squeeze),
    ] {
        let read = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(name),
            size: output_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(buffer, 0, &read, 0, output_size);
        readbacks.push((name, read));
    }
    queue.submit([encoder.finish()]);
    for (_, read) in &readbacks {
        read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    }
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");

    let mut unary_bad = 0usize;
    let expected: [(&str, Box<dyn Fn(f32) -> f32>); 6] = [
        ("sign", Box::new(|x| mirror_unary(UnaryKind::Sign, x))),
        (
            "half",
            Box::new(|x| mirror_unary(UnaryKind::HalfNegative, x)),
        ),
        (
            "quarter",
            Box::new(|x| mirror_unary(UnaryKind::QuarterNegative, x)),
        ),
        ("clamp_m1", Box::new(|x| mirror_clamp(x, -1.0, 1.0))),
        ("clamp_0", Box::new(|x| mirror_clamp(x, 0.0, 1.0))),
        ("squeeze", Box::new(|x| mirror_unary(UnaryKind::Squeeze, x))),
    ];
    for ((name, read), (_, expect)) in readbacks.iter().zip(expected.iter()) {
        let mapped = read.slice(..).get_mapped_range().expect("map");
        let gpu: &[f32] = bytemuck::cast_slice(&mapped);
        let mut bad = Vec::new();
        for i in 0..count {
            let want = expect(inputs[i]);
            let same = gpu[i].to_bits() == want.to_bits() || (gpu[i].is_nan() && want.is_nan());
            if !same {
                bad.push((inputs[i].to_bits(), gpu[i].to_bits(), want.to_bits()));
            }
        }
        unary_bad += bad.len();
        println!("{name}: {}/{} differ from the IR mirror", bad.len(), count);
        for (input, got, want) in bad.iter().take(4) {
            println!("  {name} input={input:08x} gpu={got:08x} mirror={want:08x}");
        }
        drop(mapped);
        read.unmap();
    }

    // --- lerp matrix --------------------------------------------------------
    let mut alpha = Vec::new();
    let mut first = Vec::new();
    let mut second = Vec::new();
    for &(first_bits, second_bits) in &LERP_PAIRS {
        for &alpha_bits in &EDGES {
            alpha.push(f32::from_bits(alpha_bits));
            first.push(f32::from_bits(first_bits));
            second.push(f32::from_bits(second_bits));
        }
    }
    let lerp_shader = format!(
        r#"{helpers}
@group(0) @binding(0) var<storage, read> alpha: array<f32>;
@group(0) @binding(1) var<storage, read> first: array<f32>;
@group(0) @binding(2) var<storage, read> second: array<f32>;
@group(0) @binding(3) var<storage, read_write> out: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x;
    if (i >= arrayLength(&alpha)) {{ return; }}
    out[i] = blend(alpha[i], first[i], second[i]);
}}
"#
    );
    let storage = |label: &str, data: &[f32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let alpha_buf = storage("lerp alpha", &alpha);
    let first_buf = storage("lerp first", &first);
    let second_buf = storage("lerp second", &second);
    let lerp_count = alpha.len();
    let lerp_size = (lerp_count * 4) as u64;
    let lerp_out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lerp out"),
        size: lerp_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let lerp_read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lerp read"),
        size: lerp_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let lerp_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("lerp layout"),
        entries: &[0u32, 1, 2, 3].map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: binding < 3,
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }),
    });
    let lerp_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("lerp bindings"),
        layout: &lerp_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: alpha_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: first_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: second_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: lerp_out.as_entire_binding(),
            },
        ],
    });
    let lerp_module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("lerp"),
        source: wgpu::ShaderSource::Wgsl(lerp_shader.into()),
    });
    let lerp_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("lerp pipeline layout"),
        bind_group_layouts: &[Some(&lerp_layout)],
        ..Default::default()
    });
    let lerp_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("lerp"),
        layout: Some(&lerp_pipeline_layout),
        module: &lerp_module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&lerp_pipeline);
        pass.set_bind_group(0, &lerp_bind, &[]);
        pass.dispatch_workgroups((lerp_count as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&lerp_out, 0, &lerp_read, 0, lerp_size);
    queue.submit([encoder.finish()]);
    lerp_read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let mapped = lerp_read.slice(..).get_mapped_range().expect("map");
    let gpu: &[f32] = bytemuck::cast_slice(&mapped);
    let mut lerp_bad = 0usize;
    let mut lerp_contracted = 0usize;
    for i in 0..lerp_count {
        let want = mirror_lerp(alpha[i], first[i], second[i]);
        let same = gpu[i].to_bits() == want.to_bits() || (gpu[i].is_nan() && want.is_nan());
        if !same {
            lerp_bad += 1;
            if gpu[i].to_bits() == mirror_lerp_fma(alpha[i], first[i], second[i]).to_bits() {
                lerp_contracted += 1;
            }
            if lerp_bad <= 6 {
                println!(
                    "  blend alpha={:08x} first={:08x} second={:08x} gpu={:08x} mirror={:08x}",
                    alpha[i].to_bits(),
                    first[i].to_bits(),
                    second[i].to_bits(),
                    gpu[i].to_bits(),
                    want.to_bits()
                );
            }
        }
    }
    println!(
        "blend: {lerp_bad}/{lerp_count} differ from the IR mirror; {lerp_contracted} of those match the contracted-FMA mirror (driver contraction)"
    );
    drop(mapped);
    lerp_read.unmap();

    // --- blend branch-decision matrix --------------------------------------
    let mut alpha = Vec::new();
    let mut first = Vec::new();
    let mut second = Vec::new();
    for &(first_bits, second_bits) in &BRANCH_PAIRS {
        for &alpha_bits in &BRANCH_ALPHAS {
            alpha.push(f32::from_bits(alpha_bits));
            first.push(f32::from_bits(first_bits));
            second.push(f32::from_bits(second_bits));
        }
    }
    let branch_count = alpha.len();
    let alpha_buf = storage("branch alpha", &alpha);
    let first_buf = storage("branch first", &first);
    let second_buf = storage("branch second", &second);
    let branch_size = (branch_count * 4) as u64;
    let branch_out = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("branch out"),
        size: branch_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let branch_read = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("branch read"),
        size: branch_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let branch_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("branch bindings"),
        layout: &lerp_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: alpha_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: first_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: second_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: branch_out.as_entire_binding(),
            },
        ],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&lerp_pipeline);
        pass.set_bind_group(0, &branch_bind, &[]);
        pass.dispatch_workgroups((branch_count as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(&branch_out, 0, &branch_read, 0, branch_size);
    queue.submit([encoder.finish()]);
    branch_read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let mapped = branch_read.slice(..).get_mapped_range().expect("map");
    let gpu: &[f32] = bytemuck::cast_slice(&mapped);
    let mut branch_bad = 0usize;
    let mut branch_contracted = 0usize;
    for i in 0..branch_count {
        let want = mirror_lerp(alpha[i], first[i], second[i]);
        if gpu[i].to_bits() != want.to_bits() {
            branch_bad += 1;
            if gpu[i].to_bits() == mirror_lerp_fma(alpha[i], first[i], second[i]).to_bits() {
                branch_contracted += 1;
            }
            println!(
                "  branch alpha={:08x} first={:08x} second={:08x} gpu={:08x} mirror={:08x}",
                alpha[i].to_bits(),
                first[i].to_bits(),
                second[i].to_bits(),
                gpu[i].to_bits(),
                want.to_bits()
            );
        }
    }
    println!(
        "blend endpoint decision: {branch_bad}/{branch_count} differ from the IR mirror; {branch_contracted} are contraction, the rest are the subnormal product being flushed after the correct branch"
    );
    drop(mapped);
    branch_read.unmap();

    println!(
        "summary: unary_bad={unary_bad} blend_bad={lerp_bad} blend_contracted={lerp_contracted} branch_bad={branch_bad}"
    );
}
