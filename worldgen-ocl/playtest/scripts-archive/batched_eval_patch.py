import pathlib
p = pathlib.Path('$REPO/worldgen-ocl/crates/worldgen-ocl/src/graph.rs')
t = p.read_text()

code = '''
const FILL_BATCHED_SOURCE: &str = include_str!("../../../kernels/fill_batched.cl");

/// Descriptor stride (int32 per chunk) shared by the batched mono and
/// batched fill kernels (Phase 14.1): vol_min(3), vol_sizes(3),
/// vol_steps(3), coarse_min(3), coarse_sizes(3), cell(3),
/// lattice_off, vol_size.
const DESC_STRIDE: usize = 20;

/// Prepare a batched segmented kernel (Phase 14.1): one launch per
/// kernel per batch of same-shaped chunks, coordinates from a
/// descriptor buffer.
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
            lattice_off = lattice_off
                .saturating_add(i32::try_from(coarse.size()).unwrap_or(i32::MAX));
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
#[expect(clippy::too_many_arguments, reason = "fill geometry bundle")]
pub(crate) fn fill_device_batched(
    session: &mut exec::Session,
    lattice: &Buffer,
    volumes: &[VolumeSpec],
    coarses: &[VolumeSpec],
    cell_size: [i32; 3],
    options: &str,
) -> Result<Buffer> {
    let source = format!("#pragma OPENCL FP_CONTRACT OFF\\n{FILL_BATCHED_SOURCE}");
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
        #[expect(clippy::as_conversions, clippy::cast_precision_loss, reason = "production inverse computation")]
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
    exec::launch_recorded(
        session,
        program_index,
        global,
        "fill_batched",
        total,
    )?;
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
            && volume.minimum.get(i).copied().unwrap_or(0)
                .rem_euclid(cell_size.get(i).copied().unwrap_or(1))
                == 0
    })
}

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
    if let DumpNode::Interpolated { input, xz, y } = node {
        let cell_size = [xz, y, xz];
        if volumes.iter().all(|v| aligned_with_cell(v, cell_size)) {
            return eval_batch_mono(session, dump, input, volumes, options, world_field);
        }
        let uniform_step1 = volumes.iter().all(|v| v.steps == [1; 3]);
        if uniform_step1 {
            let coarses: Vec<VolumeSpec> =
                volumes.iter().map(|v| coarse_volume(v, cell_size)).collect();
            let uniform_coarse = coarses
                .first()
                .is_some_and(|first| coarses.iter().all(|c| c.sizes == first.sizes));
            if uniform_coarse {
                let (inner, _coarse_total) =
                    eval_batch_mono(session, dump, input, &coarses, options, world_field)?;
                let filled = fill_device_batched(
                    session,
                    &inner,
                    volumes,
                    &coarses,
                    cell_size,
                    options,
                )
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
    collect_segment_leaves(dump, fid, &mut leaves);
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
            Some(DumpNode::Interpolated { .. }) => {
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
    let first = volumes[0];
    if !volumes
        .iter()
        .all(|v| v.sizes == first.sizes && v.steps == first.steps)
    {
        return Err(Error::UnsupportedGraph(
            "batched eval requires uniform sizes/steps".to_string(),
        ));
    }
    let (buffer, total) =
        eval_batch_mono(session, dump, root, volumes, options, world_field)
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

'''
anchor = "pub(crate) fn eval_segmented_mono("
idx = t.index(anchor)
t = t[:idx] + code + t[idx:]
p.write_text(t)
print("batched eval appended")
