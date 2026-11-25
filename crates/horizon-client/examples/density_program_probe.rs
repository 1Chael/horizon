//! Compare the production-exact (non-FMA) density-program evaluator with WGSL.
//!
//! Phase 50 established that production worldgen is non-FMA and that the
//! non-FMA mirror `evaluate` equals the production samplers bit-for-bit. This
//! probe therefore uses `evaluate` / `wgsl` (not the historical FMA diagnostic).

use horizon_core::{
    density::program::{DensityProgram, PerlinProgram, PerlinSample},
    noise::{PerlinNoise, wrap},
    random::LegacyRandom,
};
use wgpu::util::DeviceExt;

#[path = "density_program_world.rs"]
mod world_volume;

const N: usize = 60_000;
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

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GpuSample {
    cell: [i32; 4],
    offset: [f32; 4],
    fade_y: f32,
    amp: f32,
    pad: [f32; 2],
}

fn axis(coordinate: f64, offset: f64) -> (i32, f32) {
    let shifted = wrap(coordinate) + offset;
    let cell = shifted.floor() as i32;
    (cell, (shifted - f64::from(cell)) as f32)
}

fn main() {
    let instance = wgpu::Instance::default();
    let adapter = pollster::block_on(wgpu::util::initialize_adapter_from_env_or_default(
        &instance, None,
    ))
    .expect("adapter");
    let info = adapter.get_info();
    println!(
        "adapter: {} ({:?}, {:?})",
        info.name, info.device_type, info.backend
    );
    let shader_f64 = adapter.features().contains(wgpu::Features::SHADER_F64);
    println!("wgpu 30.0.1; naga 30.0.1; shader_f64={shader_f64}; compilation_options=default");
    let (device, queue) =
        pollster::block_on(adapter.request_device(&Default::default())).expect("device");

    let mut random = LegacyRandom::new(0x5eed_1234);
    let noise = PerlinNoise::new(&mut random);
    let program = PerlinProgram::from_permutation(noise.table().permutations());
    let final_density = world_volume::trivial_final_density();
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut inputs = Vec::with_capacity(N);
    let mut gpu_inputs = Vec::with_capacity(N);
    let mut reference = Vec::with_capacity(N);
    let offsets = noise.table().offsets();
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
        let (cx, dx) = axis(point[0], offsets[0]);
        let (cy, dy) = axis(point[1], offsets[1]);
        let (cz, dz) = axis(point[2], offsets[2]);
        let sample = PerlinSample {
            cell: [cx, cy, cz],
            offset: [dx, dy, dz],
            fade_y: dy,
        };
        inputs.push(sample);
        gpu_inputs.push(GpuSample {
            cell: [cx, cy, cz, 0],
            offset: [dx, dy, dz, 0.0],
            fade_y: dy,
            amp: 1.0,
            pad: [0.0; 2],
        });
        reference.push(noise.get3(point[0], point[1], point[2]));
    }
    let ir = DensityProgram::Perlin(program.clone());
    let cpu: Vec<f32> = inputs.iter().map(|sample| ir.evaluate(*sample)).collect();
    let cpu_mismatches = report("CPU IR vs PerlinNoise", &reference, &cpu);

    let permutation: Vec<u32> = noise
        .table()
        .permutations()
        .iter()
        .map(|&v| u32::from(v))
        .collect();
    let points = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("density program inputs"),
        contents: bytemuck::cast_slice(&gpu_inputs),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let perm = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("seeded Perlin permutation"),
        contents: bytemuck::cast_slice(&permutation),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let grads = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("Perlin gradients"),
        contents: bytemuck::cast_slice(&GRADIENTS),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let output = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("density program output"),
        size: (N * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("density program readback"),
        size: (N * 4) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let leaf_values = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("materialized Perlin leaf values"),
        size: (N * 4) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[
            points_entry(0, true),
            points_entry(1, false),
            points_entry(2, true),
            points_entry(3, true),
            points_entry(4, true),
        ],
    });
    let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: points.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: perm.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: grads.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: leaf_values.as_entire_binding(),
            },
        ],
    });
    let leaf = || DensityProgram::Perlin(program.clone());
    let cases = [
        ("R1 Perlin", leaf()),
        (
            "R2 lerp interior",
            DensityProgram::Lerp {
                alpha: Box::new(DensityProgram::Constant(0.375)),
                first: Box::new(leaf()),
                second: Box::new(DensityProgram::Constant(-0.25)),
            },
        ),
        (
            "R2 lerp alpha zero",
            DensityProgram::Lerp {
                alpha: Box::new(DensityProgram::Constant(0.0)),
                first: Box::new(leaf()),
                second: Box::new(DensityProgram::Constant(-0.25)),
            },
        ),
        (
            "R2 lerp alpha one",
            DensityProgram::Lerp {
                alpha: Box::new(DensityProgram::Constant(1.0)),
                first: Box::new(leaf()),
                second: Box::new(DensityProgram::Constant(-0.25)),
            },
        ),
        (
            "R3 spline",
            DensityProgram::Spline {
                input: Box::new(leaf()),
                x0: -2.0,
                x1: 2.0,
                y0: -0.75,
                y1: 0.875,
                d0: 0.125,
                d1: -0.25,
            },
        ),
        (
            "R4 coordinate offset",
            DensityProgram::Offset {
                input: Box::new(leaf()),
                delta: [0.375, -0.25, 0.75],
            },
        ),
        (
            "R5 add/multiply/blend composition",
            DensityProgram::Blend {
                alpha: Box::new(DensityProgram::Constant(0.375)),
                first: Box::new(DensityProgram::Add(
                    Box::new(leaf()),
                    Box::new(DensityProgram::Constant(0.125)),
                )),
                second: Box::new(DensityProgram::Multiply(
                    Box::new(leaf()),
                    Box::new(DensityProgram::Constant(-0.5)),
                )),
            },
        ),
        (
            "R6 trivial-router final_density",
            DensityProgram::Add(
                Box::new(DensityProgram::Constant(0.125)),
                Box::new(DensityProgram::Constant(0.125)),
            ),
        ),
    ];
    let mut failed = cpu_mismatches != 0;
    let mut r6_gpu = None;
    for (label, program) in cases {
        // Production-exact contract (Phase 50): the non-FMA mirror `evaluate`
        // equals the production samplers bit-for-bit, so the WGSL lowering is
        // the non-FMA `wgsl`, not the historical FMA diagnostic.
        let expected: Vec<f32> = inputs
            .iter()
            .map(|sample| program.evaluate(*sample))
            .collect();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(
                if label == "R1 Perlin" || label == "R4 coordinate offset" {
                    program.wgsl()
                } else {
                    program.wgsl_with_precomputed_leaf()
                }
                .into(),
            ),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(label),
            bind_group_layouts: &[Some(&layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(&pipeline_layout),
            module: &shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups((N as u32).div_ceil(64), 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &readback, 0, (N * 4) as u64);
        if label == "R1 Perlin" {
            encoder.copy_buffer_to_buffer(&output, 0, &leaf_values, 0, (N * 4) as u64);
        }
        queue.submit([encoder.finish()]);
        readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("poll");
        let mapped = readback.slice(..).get_mapped_range().expect("map");
        let actual: Vec<f32> = bytemuck::cast_slice(&mapped).to_vec();
        drop(mapped);
        readback.unmap();
        failed |= report(&format!("{label}: WGSL vs CPU IR"), &expected, &actual) != 0;
        if label == "R6 trivial-router final_density" {
            r6_gpu = Some(actual);
        }
    }

    // --- Phase 60: subnormal intermediates, every rung ---------------------
    // These are informational: a mismatch here is the OPEN arithmetic
    // denormal-flush boundary (Phase 56/59), not a failed normal-input rung.
    let min_subnormal = f32::from_bits(0x0000_0001);
    let max_subnormal = f32::from_bits(0x007f_ffff);
    let min_normal = f32::from_bits(0x0080_0000);
    let subnormal_cases = [
        (
            "R2 lerp min-subnormal alpha",
            true,
            DensityProgram::Lerp {
                alpha: Box::new(DensityProgram::Constant(min_subnormal)),
                first: Box::new(DensityProgram::Multiply(
                    Box::new(leaf()),
                    Box::new(DensityProgram::Constant(0.0)),
                )),
                second: Box::new(DensityProgram::Constant(2.0)),
            },
        ),
        (
            "R2 lerp max-subnormal alpha",
            true,
            DensityProgram::Lerp {
                alpha: Box::new(DensityProgram::Constant(max_subnormal)),
                first: Box::new(DensityProgram::Multiply(
                    Box::new(leaf()),
                    Box::new(DensityProgram::Constant(0.0)),
                )),
                second: Box::new(DensityProgram::Constant(2.0)),
            },
        ),
        (
            "R2 lerp min-normal alpha",
            true,
            DensityProgram::Lerp {
                alpha: Box::new(DensityProgram::Constant(min_normal)),
                first: Box::new(DensityProgram::Multiply(
                    Box::new(leaf()),
                    Box::new(DensityProgram::Constant(0.0)),
                )),
                second: Box::new(DensityProgram::Constant(2.0)),
            },
        ),
        (
            "R3 spline subnormal y",
            true,
            DensityProgram::Spline {
                input: Box::new(leaf()),
                x0: -2.0,
                x1: 2.0,
                y0: 0.0,
                y1: min_subnormal,
                d0: 0.0,
                d1: 0.0,
            },
        ),
        (
            "R4 offset min-subnormal delta",
            false,
            DensityProgram::Offset {
                input: Box::new(leaf()),
                delta: [min_subnormal, 0.0, -min_subnormal],
            },
        ),
        (
            "R5 blend min-subnormal alpha",
            true,
            DensityProgram::Blend {
                alpha: Box::new(DensityProgram::Constant(min_subnormal)),
                first: Box::new(DensityProgram::Multiply(
                    Box::new(leaf()),
                    Box::new(DensityProgram::Constant(0.0)),
                )),
                second: Box::new(DensityProgram::Constant(2.0)),
            },
        ),
        (
            "R6 subnormal add",
            true,
            DensityProgram::Add(
                Box::new(DensityProgram::Constant(min_subnormal)),
                Box::new(DensityProgram::Constant(min_subnormal)),
            ),
        ),
        (
            "R6 subnormal multiply",
            true,
            DensityProgram::Multiply(
                Box::new(DensityProgram::Constant(min_subnormal)),
                Box::new(DensityProgram::Constant(2.0)),
            ),
        ),
    ];
    let mut subnormal_mismatches = 0usize;
    for (label, precomputed_leaf, program) in subnormal_cases {
        let expected: Vec<f32> = inputs
            .iter()
            .map(|sample| program.evaluate(*sample))
            .collect();
        let actual = run_gpu(
            &device,
            &queue,
            &layout,
            &bind,
            &output,
            &readback,
            &program,
            label,
            N,
            precomputed_leaf,
        );
        subnormal_mismatches += report(&format!("{label}: WGSL vs CPU IR"), &expected, &actual);
    }

    // R1 with subnormal *inputs*: the Perlin leaf is evaluated from a sample
    // whose offset components are subnormals. This isolates an input flush from
    // an intermediate flush.
    const SUB_COUNT: usize = 4096;
    let mut sub_inputs = Vec::with_capacity(SUB_COUNT);
    let mut sub_points = Vec::with_capacity(SUB_COUNT);
    let mut sub_state = 0x0ddc_0ffe_e123_4567u64;
    let mut sub_next = || {
        sub_state ^= sub_state << 13;
        sub_state ^= sub_state >> 7;
        sub_state ^= sub_state << 17;
        sub_state
    };
    for _ in 0..SUB_COUNT {
        let pick = |n: u64| {
            f32::from_bits(match n % 6 {
                0 => 0x0000_0001,
                1 => 0x8000_0001,
                2 => 0x007f_ffff,
                3 => 0x807f_ffff,
                4 => 0x0080_0000,
                _ => 0x0000_0000,
            })
        };
        let ox = pick(sub_next());
        let oy = pick(sub_next());
        let oz = pick(sub_next());
        let cell = [
            sub_next() as i32 % 7 - 3,
            sub_next() as i32 % 7 - 3,
            sub_next() as i32 % 7 - 3,
        ];
        sub_inputs.push(PerlinSample {
            cell,
            offset: [ox, oy, oz],
            fade_y: oy,
        });
        sub_points.push(GpuSample {
            cell: [cell[0], cell[1], cell[2], 0],
            offset: [ox, oy, oz, 0.0],
            fade_y: oy,
            amp: 1.0,
            pad: [0.0; 2],
        });
    }
    let sub_points_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("subnormal density program inputs"),
        contents: bytemuck::cast_slice(&sub_points),
        usage: wgpu::BufferUsages::STORAGE,
    });
    let sub_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("subnormal density program bindings"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: sub_points_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: output.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: perm.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: grads.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: leaf_values.as_entire_binding(),
            },
        ],
    });
    let leaf_program = leaf();
    let expected: Vec<f32> = sub_inputs
        .iter()
        .map(|sample| leaf_program.evaluate(*sample))
        .collect();
    let actual = run_gpu(
        &device,
        &queue,
        &layout,
        &sub_bind,
        &output,
        &readback,
        &leaf_program,
        "R1 Perlin subnormal offsets",
        SUB_COUNT,
        false,
    );
    let subnormal_input_mismatches = report(
        "R1 Perlin subnormal offsets: WGSL vs CPU IR",
        &expected,
        &actual,
    );
    println!(
        "subnormal summary: intermediates={subnormal_mismatches}; R1 input offsets={subnormal_input_mismatches} (OPEN arithmetic flush)"
    );

    let r6_program = DensityProgram::Add(
        Box::new(DensityProgram::Constant(0.125)),
        Box::new(DensityProgram::Constant(0.125)),
    );
    let output = world_volume::fill_and_capture(final_density);
    let expected_ir = vec![r6_program.evaluate(PerlinSample::default()); output.direct.len()];
    let mut phase17_failed = false;
    phase17_failed |= report(
        "Phase 17 (a) fill_noise_inner vs (b) direct final_density volume",
        &output.direct,
        &output.fill_noise,
    ) != 0;
    phase17_failed |= report(
        "Phase 17 (b) production sampler vs IR CPU evaluator",
        &expected_ir,
        &output.direct,
    ) != 0;
    let gpu_volume = &r6_gpu.as_ref().expect("R6 GPU output")[..output.direct.len()];
    phase17_failed |= report(
        "Phase 17 (b) IR CPU evaluator vs (c) IR GPU lowering",
        &expected_ir,
        gpu_volume,
    ) != 0;
    println!(
        "Phase 17 fixed volume: {} cells; default-block voxels={}",
        output.direct.len(),
        output.solid_blocks
    );
    failed |= phase17_failed;
    if failed {
        std::process::exit(1);
    }
}

fn points_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

/// Dispatch one program and read back `count` outputs. Used by the Phase 60
/// subnormal sections so they do not disturb the published normal-input loop.
#[allow(clippy::too_many_arguments)]
fn run_gpu(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    bind: &wgpu::BindGroup,
    output: &wgpu::Buffer,
    readback: &wgpu::Buffer,
    program: &DensityProgram,
    label: &str,
    count: usize,
    precomputed_leaf: bool,
) -> Vec<f32> {
    let source = if precomputed_leaf {
        program.wgsl_with_precomputed_leaf()
    } else {
        program.wgsl()
    };
    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &[Some(layout)],
        immediate_size: 0,
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(label),
        layout: Some(&pipeline_layout),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bytes = (count * 4) as u64;
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, bind, &[]);
        pass.dispatch_workgroups((count as u32).div_ceil(64), 1, 1);
    }
    encoder.copy_buffer_to_buffer(output, 0, readback, 0, bytes);
    queue.submit([encoder.finish()]);
    readback
        .slice(..bytes)
        .map_async(wgpu::MapMode::Read, |_| {});
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let mapped = readback.slice(..bytes).get_mapped_range().expect("map");
    let actual = bytemuck::cast_slice(&mapped).to_vec();
    drop(mapped);
    readback.unmap();
    actual
}

fn report(label: &str, expected: &[f32], actual: &[f32]) -> usize {
    let mut mismatches = 0;
    let mut max_abs = 0.0f32;
    let mut max_ulp = 0i64;
    for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
        max_abs = max_abs.max((a - b).abs());
        if a.to_bits() != b.to_bits() {
            mismatches += 1;
            max_ulp = max_ulp.max((ordered(a.to_bits()) - ordered(b.to_bits())).abs());
            if mismatches == 1 {
                println!(
                    "{label} first divergence {i}: expected {:08x}, got {:08x}",
                    a.to_bits(),
                    b.to_bits()
                );
            }
        }
    }
    println!(
        "{label}: {mismatches}/{} mismatches; max_abs={max_abs:e}; max_ulp={max_ulp}",
        expected.len()
    );
    mismatches
}

fn ordered(bits: u32) -> i64 {
    if bits & 0x8000_0000 != 0 {
        i64::from(!bits)
    } else {
        i64::from(bits | 0x8000_0000)
    }
}
