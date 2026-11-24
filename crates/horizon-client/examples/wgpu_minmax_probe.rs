//! Phase 56 GPU verification: does the emitted WGSL `java_min_f`/`java_max_f`
//! reproduce Java `Math.min`/`Math.max` bit-for-bit on the NaN / signed-zero /
//! infinity / subnormal edge matrix?
//!
//! The helper block is sliced out of the real `DensityProgram::wgsl()` source
//! (so this tests what the production shader emits, not a copy), then driven
//! over every pair in a 14x14 edge matrix. The reference values are the ones a
//! real Java 26 oracle produced (`Math.min`/`Math.max` +
//! `Float.floatToRawIntBits`).
//!
//! Run (software): `LIBGL_ALWAYS_SOFTWARE=1 cargo run --profile fast \
//!   -p horizon-client --example wgpu_minmax_probe`

use horizon_core::density::DensitySampler;
use horizon_core::density::program::DensityProgram;
use wgpu::util::DeviceExt;

/// Edge values as raw bits, so NaN payloads and signed zeros are exact.
const EDGES: [u32; 14] = [
    0x0000_0000, // +0
    0x8000_0000, // -0
    0x3f80_0000, // 1
    0xbf80_0000, // -1
    0x0000_0001, // smallest subnormal
    0x8000_0001, // -smallest subnormal
    0x7f7f_ffff, // f32::MAX
    0xff7f_ffff, // -f32::MAX
    0x7f80_0000, // +inf
    0xff80_0000, // -inf
    0x7fc0_0000, // canonical quiet NaN
    0x7fa0_0001, // signaling NaN with a payload
    0xffc0_1234, // negative quiet NaN with a payload
    0x3f00_0000, // 0.5
];

/// Java `Math.min(float,float)` / `Math.max(float,float)` as an independent
/// reference (a-NaN wins, else b-NaN keeps its payload; ±0 -> `|` / `&`).
fn java_reference(max: bool, a: f32, b: f32) -> f32 {
    if a.is_nan() {
        return a;
    }
    if a == 0.0 && b == 0.0 {
        return if max {
            f32::from_bits(a.to_bits() & b.to_bits())
        } else {
            f32::from_bits(a.to_bits() | b.to_bits())
        };
    }
    let ordered = if max { a >= b } else { a <= b };
    if ordered { a } else { b }
}

fn main() {
    // Slice the `is_nan_f` .. `java_max_f` helper block out of the production
    // shader so the probe cannot drift from what the tier emits.
    let emitted = DensityProgram::Constant(0.0).wgsl();
    let start = emitted
        .find("fn is_nan_f")
        .expect("is_nan_f in emitted WGSL");
    let end = emitted
        .find("fn clamp_value")
        .expect("clamp_value in emitted WGSL");
    let helpers = &emitted[start..end];
    assert!(
        helpers.contains("fn java_min_f") && helpers.contains("fn java_max_f"),
        "helper block must carry both min and max"
    );

    let shader = format!(
        r#"{helpers}
@group(0) @binding(0) var<storage, read> left: array<f32>;
@group(0) @binding(1) var<storage, read> right: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_min: array<f32>;
@group(0) @binding(3) var<storage, read_write> out_max: array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let i = id.x;
    if (i >= arrayLength(&left)) {{ return; }}
    out_min[i] = java_min_f(left[i], right[i]);
    out_max[i] = java_max_f(left[i], right[i]);
}}
"#
    );

    // Build the edge matrix, preserving pair order for the readback.
    let mut left = Vec::new();
    let mut right = Vec::new();
    for &a in &EDGES {
        for &b in &EDGES {
            left.push(f32::from_bits(a));
            right.push(f32::from_bits(b));
        }
    }
    // A subnormal-heavy random extension: uniform random bit patterns, plus
    // pairs where one operand is a random subnormal. Adapters that flush
    // denormals would diverge here if the helper used a float compare.
    let mut state = 0x0ddc_0ffe_e123_4567u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let edge_count = left.len();
    for _ in 0..4096 {
        let a = next() as u32;
        let b = next() as u32;
        left.push(f32::from_bits(a));
        right.push(f32::from_bits(b));
        // Random subnormal (either sign) against a random finite value.
        let sub = (next() as u32 % 0x007f_ffff) | 0x0000_0001;
        let sub = if next() & 1 == 0 {
            sub
        } else {
            sub | 0x8000_0000
        };
        let other = f32::from_bits(next() as u32 * 0x9e37_79b9u32.wrapping_add(1));
        let other = if other.is_finite() && !other.is_nan() {
            other
        } else {
            0.5
        };
        left.push(f32::from_bits(sub));
        right.push(other);
    }
    let count = left.len();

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
    let (device, queue) =
        pollster::block_on(adapter.request_device(&Default::default())).expect("device");

    let storage = |label: &str, data: &[f32]| {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: wgpu::BufferUsages::STORAGE,
        })
    };
    let left_buf = storage("minmax left", &left);
    let right_buf = storage("minmax right", &right);
    let output_size = (count * 4) as u64;
    let output = |label: &str| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: output_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    };
    let min_buf = output("minmax min");
    let max_buf = output("minmax max");
    let readback = |label: &str| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: output_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    };
    let min_read = readback("minmax min readback");
    let max_read = readback("minmax max readback");

    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("minmax layout"),
        entries: &[0u32, 1, 2, 3].map(|binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage {
                    read_only: binding < 2,
                },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }),
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("minmax bindings"),
        layout: &layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: left_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: right_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: min_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: max_buf.as_entire_binding(),
            },
        ],
    });
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("minmax"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("minmax pipeline layout"),
        bind_group_layouts: &[Some(&layout)],
        ..Default::default()
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("minmax"),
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
    encoder.copy_buffer_to_buffer(&min_buf, 0, &min_read, 0, output_size);
    encoder.copy_buffer_to_buffer(&max_buf, 0, &max_read, 0, output_size);
    queue.submit([encoder.finish()]);
    min_read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    max_read.slice(..).map_async(wgpu::MapMode::Read, |_| {});
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");

    let min_mapped = min_read.slice(..).get_mapped_range().expect("min map");
    let max_mapped = max_read.slice(..).get_mapped_range().expect("max map");
    let gpu_min: &[f32] = bytemuck::cast_slice(&min_mapped);
    let gpu_max: &[f32] = bytemuck::cast_slice(&max_mapped);

    let mut min_bad = Vec::new();
    let mut max_bad = Vec::new();
    for i in 0..count {
        let expect_min = java_reference(false, left[i], right[i]);
        let expect_max = java_reference(true, left[i], right[i]);
        if gpu_min[i].to_bits() != expect_min.to_bits() {
            min_bad.push((i, gpu_min[i].to_bits(), expect_min.to_bits()));
        }
        if gpu_max[i].to_bits() != expect_max.to_bits() {
            max_bad.push((i, gpu_max[i].to_bits(), expect_max.to_bits()));
        }
    }

    println!(
        "matrix: {count} pairs ({edge_count} edge = {}x{}, {} random subnormal-heavy)",
        EDGES.len(),
        EDGES.len(),
        count - edge_count
    );
    println!(
        "java_min_f: {}/{count} differ from Java Math.min",
        min_bad.len()
    );
    println!(
        "java_max_f: {}/{count} differ from Java Math.max",
        max_bad.len()
    );
    for (i, got, want) in min_bad.iter().take(6) {
        println!(
            "  min[{i}] ({} , {}) gpu={got:08x} java={want:08x}",
            left[*i].to_bits(),
            right[*i].to_bits()
        );
    }
    for (i, got, want) in max_bad.iter().take(6) {
        println!(
            "  max[{i}] ({} , {}) gpu={got:08x} java={want:08x}",
            left[*i].to_bits(),
            right[*i].to_bits()
        );
    }

    // An independent check of the Rust mirror and both production paths on the
    // same matrix, printed so the run is self-contained.
    let mut scalar_bad = 0usize;
    let volume =
        horizon_core::noise::DensityVolume::new([1, 1, 1], [0, 0, 0], [1, 1, 1]).expect("volume");
    let mut buffer = [0f32; 1];
    for i in 0..count {
        for max in [false, true] {
            let expect = java_reference(max, left[i], right[i]);
            let operation = if max {
                horizon_core::density::BinaryOp::Maximum {
                    right_max: right[i],
                }
            } else {
                horizon_core::density::BinaryOp::Minimum {
                    right_min: right[i],
                }
            };
            let sampler = horizon_core::density::BinarySampler {
                left: std::sync::Arc::new(horizon_core::density::ConstantSampler(left[i])),
                right: std::sync::Arc::new(horizon_core::density::ConstantSampler(right[i])),
                operation,
            };
            let scalar = sampler
                .sample_value(
                    &mut horizon_core::density::SamplerContext::default(),
                    [0, 0, 0],
                )
                .expect("scalar");
            sampler
                .sample_volume(
                    &mut horizon_core::density::SamplerContext::default(),
                    &mut buffer,
                    volume,
                )
                .expect("bulk");
            if scalar.to_bits() != expect.to_bits() || buffer[0].to_bits() != expect.to_bits() {
                scalar_bad += 1;
            }
        }
    }
    println!(
        "CPU scalar+bulk vs Java (same matrix): {scalar_bad}/{} bad",
        count * 2
    );

    drop(min_mapped);
    min_read.unmap();
    drop(max_mapped);
    max_read.unmap();

    if min_bad.is_empty() && max_bad.is_empty() && scalar_bad == 0 {
        println!("RESULT: PASS");
    } else {
        println!("RESULT: FAIL");
        std::process::exit(1);
    }
}
