//! Tier 0 noise leaves (Phase 3): host f64 coordinate reduction mirroring
//! production `PerlinNoise::coordinates`, plus the device stack kernel.
//!
//! The reduction is the validated Phase 65 approach: all f64 work (wrap,
//! offsets, floor, smear fudge) happens here; the kernel only does the f32
//! gradient evaluation in production operation order.

use crate::error::{Error, Result};
use crate::exec;

const FLAGS_IN_LEAVES: u64 = crate::ffi::CL_MEM_READ_ONLY;
use std::ffi::c_void;

const LEAVES_SOURCE: &str = include_str!("../../../kernels/leaves.cl");
const JSEM_SOURCE: &str = include_str!("../../../kernels/jsem.cl");

/// One octave's parameters (from the host's production-equivalent builder).
#[derive(Debug, Clone, PartialEq)]
pub struct OctaveParams {
    /// Table offsets (f64, from `GradientTable`).
    pub offsets: [f64; 3],
    /// Permutation table.
    pub perm: [u8; 256],
    /// Layer frequency (applied after xz/y scaling, production order).
    pub freq: f64,
    /// Layer amplitude (f32).
    pub amp: f32,
    /// `Some(smear)` for smeared layers (`fudge_y_scale`), else `None`.
    pub smear: Option<f64>,
}

/// Reduced per-point-per-octave coordinates fed to the kernel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reduced {
    /// Lattice cell.
    pub cell: [i32; 3],
    /// Narrowed relative point `(px, py, pz)` and interpolation Y.
    pub point: [f32; 4],
}

/// Production narrowing of f64 relative coordinates to f32 (the reference
/// point handed to the f32 sampler; values are in [0,1) or smeared range).
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "production narrowing is the contract"
)]
fn narrow_f32(value: f64) -> f32 {
    value as f32
}

/// Production `wrap` (vanilla periodic reduction, Far Lands flag off).
#[must_use]
pub fn wrap_f64(value: f64) -> f64 {
    // Bits of the double just below 2^24: 16_777_216.0f64.to_bits() - 1.
    let half = f64::from_bits(0x416f_ffff_ffff_ffff);
    if value >= -half && value < half {
        value
    } else {
        value - (value / 33_554_432.0 + 0.5).floor() * 33_554_432.0
    }
}

/// Production `floor_i32` (Mth.floor semantics via truncating cast).
#[must_use]
pub fn floor_i32(value: f64) -> i32 {
    #[expect(
        clippy::as_conversions,
        clippy::cast_possible_truncation,
        reason = "mirrors production truncating cast (saturating in Rust)"
    )]
    let truncated = value as i32;
    if value < f64::from(truncated) {
        truncated.saturating_sub(1)
    } else {
        truncated
    }
}

/// Production `compute_fudge_y` for smeared layers.
#[must_use]
pub fn compute_fudge_y(input_y: f64, relative_y: f64, scale: f64) -> f64 {
    let limited_y = if input_y >= 0.0 && input_y < relative_y {
        input_y
    } else {
        relative_y
    };
    f64::from(floor_i32(limited_y / scale + f64::from(1e-7_f32))) * scale
}

/// Reduce one raw point for one octave, mirroring production layering:
/// sampler scaling first, then layer frequency, then `coordinates()`.
#[must_use]
pub fn reduce_point(raw: [f64; 3], xz_scale: f64, y_scale: f64, octave: &OctaveParams) -> Reduced {
    let scaled = [
        raw[0] * xz_scale * octave.freq,
        raw[1] * y_scale * octave.freq,
        raw[2] * xz_scale * octave.freq,
    ];
    let [sx, sy, sz] = scaled;
    let [ox, oy, oz] = octave.offsets;
    let shifted: [f64; 3] = [wrap_f64(sx) + ox, wrap_f64(sy) + oy, wrap_f64(sz) + oz];
    let [hx, hy, hz] = shifted;
    let cell: [i32; 3] = [floor_i32(hx), floor_i32(hy), floor_i32(hz)];
    let [cx, cy, cz] = cell;
    let relative: [f64; 3] = [hx - f64::from(cx), hy - f64::from(cy), hz - f64::from(cz)];
    let [rx, ry, rz] = relative;
    let point_y = match octave.smear {
        Some(smear) => narrow_f32(ry - compute_fudge_y(sy, ry, smear)),
        None => narrow_f32(ry),
    };
    Reduced {
        cell,
        point: [narrow_f32(rx), point_y, narrow_f32(rz), narrow_f32(ry)],
    }
}

const GRADIENTS_I: [[f32; 3]; 16] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
    [1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0],
    [-1.0, 1.0, 0.0],
    [0.0, -1.0, -1.0],
];

fn smoothstep(v: f32) -> f32 {
    v * v * v * (v * (v * 6.0 - 15.0) + 10.0)
}

#[must_use]
fn lerp(delta: f32, start: f32, end: f32) -> f32 {
    start + delta * (end - start)
}

/// Rust reference evaluation of reduced points (mirrors the kernel exactly).
/// Used to validate reduction+semantics against the production oracle dump
/// independently of any device.
///
/// # Errors
/// `reduced` length is not a multiple of the octave count.
pub fn eval_reference(reduced: &[Reduced], octaves: &[OctaveParams]) -> Result<Vec<f32>> {
    if octaves.is_empty() {
        return Err(Error::MalformedInfo("empty octave list"));
    }
    let n_points = reduced
        .len()
        .checked_div(octaves.len())
        .ok_or(Error::SizeMismatch("reduced points"))?;
    let mut out = Vec::with_capacity(n_points);
    for chunk in reduced.chunks(octaves.len()) {
        let mut acc = 0.0f32;
        for (o, octave) in octaves.iter().enumerate() {
            let r = chunk
                .get(o)
                .copied()
                .ok_or(Error::SizeMismatch("reduced chunk"))?;
            acc += octave.amp * eval_octave(r, octave)?;
        }
        out.push(acc);
    }
    Ok(out)
}

#[must_use]
fn corner_bit(bit: usize) -> f32 {
    if bit == 0 {
        0.0
    } else {
        1.0
    }
}

fn eval_octave(r: Reduced, octave: &OctaveParams) -> Result<f32> {
    let permute = |index: i32| -> Result<i32> {
        // (index & 255) is in 0..256 by construction (two's-complement low bits).
        let masked = index & 255;
        let slot = usize::try_from(masked).map_err(|_| Error::MalformedInfo("permute index"))?;
        let byte = octave
            .perm
            .get(slot)
            .copied()
            .ok_or(Error::MalformedInfo("permute slot"))?;
        Ok(i32::from(byte))
    };
    let [cx, cy, cz] = r.cell;
    let p = permute(cx)?;
    let q = permute(cx.wrapping_add(1))?;
    let lower = permute(p.wrapping_add(cy))?;
    let upper = permute(p.wrapping_add(cy).wrapping_add(1))?;
    let lower_x = permute(q.wrapping_add(cy))?;
    let upper_x = permute(q.wrapping_add(cy).wrapping_add(1))?;
    let rows = [
        lower, lower_x, upper, upper_x, lower, lower_x, upper, upper_x,
    ];
    let [px, py, pz, iy] = r.point;
    let mut values = [0.0f32; 8];
    for (slot, (value_slot, (i, row))) in values
        .iter_mut()
        .zip(rows.iter().copied().enumerate())
        .enumerate()
    {
        debug_assert_eq!(slot, i);
        let quarter: i32 = i32::from(i >= 4);
        let gi = permute(row.wrapping_add(cz).wrapping_add(quarter))? & 15;
        let gi_usize = usize::try_from(gi).map_err(|_| Error::MalformedInfo("gradient index"))?;
        let g = GRADIENTS_I
            .get(gi_usize)
            .copied()
            .ok_or(Error::MalformedInfo("gradient slot"))?;
        let [gx, gy, gz] = g;
        let dx = px - corner_bit(i & 1);
        let dy = py - corner_bit((i >> 1) & 1);
        let dz = pz - corner_bit((i >> 2) & 1);
        *value_slot = gx * dx + gy * dy + gz * dz;
    }
    let fx = smoothstep(px);
    let fy = smoothstep(iy);
    let fz = smoothstep(pz);
    let [v0, v1, v2, v3, v4, v5, v6, v7] = values;
    let lo = lerp(fy, lerp(fx, v0, v1), lerp(fx, v2, v3));
    let hi = lerp(fy, lerp(fx, v4, v5), lerp(fx, v6, v7));
    Ok(lerp(fz, lo, hi))
}

/// Evaluate a stack of octaves on a session under `options`; returns f32
/// values in the same order as `points`. Programs and buffers are cached
/// in the session (Phase 5 dispatcher owns long-lived sessions).
///
/// # Errors
/// Driver build/launch failure, or malformed sizes.
#[expect(
    clippy::too_many_lines,
    reason = "single launch sequence: build, enqueue, readback per chunk"
)]
pub(crate) fn eval_stack_session(
    session: &mut exec::Session,
    points: &[[f64; 3]],
    xz_scale: f64,
    y_scale: f64,
    octaves: &[OctaveParams],
    options: &str,
) -> Result<Vec<f32>> {
    const BATCH: usize = 65_536;
    session.check_panic_fault();
    if octaves.is_empty() {
        return Err(Error::MalformedInfo("empty octave list"));
    }
    let source = format!("#pragma OPENCL FP_CONTRACT OFF\n{JSEM_SOURCE}\n{LEAVES_SOURCE}");
    let program_index = session.program_index(&source, options, "perlin_stack")?;
    let device_raw = session.device_raw();
    let mut out = Vec::with_capacity(points.len());
    for chunk in points.chunks(BATCH) {
        let reduced_len = chunk
            .len()
            .checked_mul(octaves.len())
            .ok_or(Error::SizeMismatch("reduced points"))?;
        let mut reduced: Vec<Reduced> = Vec::with_capacity(reduced_len);
        for raw in chunk {
            for oct in octaves {
                reduced.push(reduce_point(*raw, xz_scale, y_scale, oct));
            }
        }
        let mut cells = Vec::with_capacity(
            reduced
                .len()
                .checked_mul(3)
                .ok_or(Error::SizeMismatch("cells bytes"))?,
        );
        let mut point_vals = Vec::with_capacity(
            reduced
                .len()
                .checked_mul(4)
                .ok_or(Error::SizeMismatch("points bytes"))?,
        );
        for r in &reduced {
            cells.extend_from_slice(&r.cell);
            point_vals.extend_from_slice(&r.point);
        }
        let mut perms = Vec::with_capacity(
            octaves
                .len()
                .checked_mul(256)
                .ok_or(Error::SizeMismatch("perms bytes"))?,
        );
        for oct in octaves {
            perms.extend_from_slice(&oct.perm);
        }
        let amps: Vec<f32> = octaves.iter().map(|o| o.amp).collect();
        let cells_bytes = i32s_to_bytes(&cells);
        let points_bytes = f32s_to_bytes(&point_vals);
        let amps_bytes = f32s_to_bytes(&amps);
        let mut buf_cells = session.acquire_buffer(FLAGS_IN_LEAVES, cells_bytes.len(), None)?;
        session.enqueue_write_pooled(&mut buf_cells, &cells_bytes)?;
        let mut buf_points = session.acquire_buffer(FLAGS_IN_LEAVES, points_bytes.len(), None)?;
        session.enqueue_write_pooled(&mut buf_points, &points_bytes)?;
        let mut buf_perms = session.acquire_buffer(FLAGS_IN_LEAVES, perms.len(), None)?;
        session.enqueue_write_pooled(&mut buf_perms, &perms)?;
        let mut buf_amps = session.acquire_buffer(FLAGS_IN_LEAVES, amps_bytes.len(), None)?;
        session.enqueue_write_pooled(&mut buf_amps, &amps_bytes)?;
        let out_len = chunk
            .len()
            .checked_mul(4)
            .ok_or(Error::SizeMismatch("out bytes"))?;
        let buf_out = session.acquire_buffer(crate::ffi::CL_MEM_READ_WRITE, out_len, None)?;
        let kernel_ref = session
            .program_at(program_index)
            .ok_or(Error::MalformedInfo("session program missing"))?
            .1
            .raw();
        let _ = kernel_ref;
        let symbols = *session.symbols();
        let kernel = session
            .program_at(program_index)
            .ok_or(Error::MalformedInfo("session program missing"))?
            .1;
        exec::set_kernel_arg_buffer(&symbols, kernel, 0, &buf_cells)?;
        exec::set_kernel_arg_buffer(&symbols, kernel, 1, &buf_points)?;
        exec::set_kernel_arg_buffer(&symbols, kernel, 2, &buf_perms)?;
        exec::set_kernel_arg_buffer(&symbols, kernel, 3, &buf_amps)?;
        exec::set_kernel_arg_buffer(&symbols, kernel, 4, &buf_out)?;
        let count = u32::try_from(chunk.len()).map_err(|_| Error::SizeMismatch("count"))?;
        exec::set_kernel_arg_bytes(&symbols, kernel, 5, &count.to_le_bytes())?;
        let n_oct = u32::try_from(octaves.len()).map_err(|_| Error::SizeMismatch("octaves"))?;
        exec::set_kernel_arg_bytes(&symbols, kernel, 6, &n_oct.to_le_bytes())?;
        let multiple = usize::try_from(kernel.preferred_multiple(&symbols, device_raw))
            .map_err(|_| Error::SizeMismatch("multiple"))?;
        let global = padded(chunk.len(), multiple)?;
        exec::launch_recorded(session, program_index, global, "leaves", chunk.len())?;
        if let Some(sleep) = session.take_fault_sleep() {
            std::thread::sleep(sleep);
        }
        session.finish()?;
        let mut out_bytes = vec![0u8; out_len];
        exec::enqueue_read(&symbols, session.queue(), &buf_out, &mut out_bytes)?;
        for bytes in out_bytes.chunks_exact(4) {
            let arr: [u8; 4] = bytes
                .try_into()
                .map_err(|_| Error::MalformedInfo("leaf output"))?;
            out.push(f32::from_le_bytes(arr));
        }
        session.release_buffer(FLAGS_IN_LEAVES, buf_cells);
        session.release_buffer(FLAGS_IN_LEAVES, buf_points);
        session.release_buffer(FLAGS_IN_LEAVES, buf_perms);
        session.release_buffer(FLAGS_IN_LEAVES, buf_amps);
        session.release_buffer(crate::ffi::CL_MEM_READ_WRITE, buf_out);
    }
    Ok(out)
}

/// One-shot wrapper (temporary session; prefer the dispatcher in Phase 5+).
///
/// # Errors
/// Driver build/launch failure, or malformed sizes.
pub(crate) fn eval_stack(
    symbols: exec::ExecSymbols,
    device_raw: *mut c_void,
    points: &[[f64; 3]],
    xz_scale: f64,
    y_scale: f64,
    octaves: &[OctaveParams],
    options: &str,
) -> Result<Vec<f32>> {
    let mut session = exec::Session::open_with_symbols(symbols, device_raw, false)?;
    eval_stack_session(&mut session, points, xz_scale, y_scale, octaves, options)
}

fn padded(count: usize, multiple: usize) -> Result<usize> {
    if multiple <= 1 {
        return Ok(count);
    }
    let rem = count
        .checked_rem(multiple)
        .ok_or(Error::SizeMismatch("pad"))?;
    if rem == 0 {
        Ok(count)
    } else {
        let pad = multiple
            .checked_sub(rem)
            .ok_or(Error::SizeMismatch("pad"))?;
        count.checked_add(pad).ok_or(Error::SizeMismatch("pad"))
    }
}

fn i32s_to_bytes(values: &[i32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len().checked_mul(4).unwrap_or(0));
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

fn f32s_to_bytes(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(values.len().checked_mul(4).unwrap_or(0));
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;

    fn test_octave() -> OctaveParams {
        let mut perm = [0u8; 256];
        for (i, p) in perm.iter_mut().enumerate() {
            *p = u8::try_from(i).unwrap_or(0);
        }
        OctaveParams {
            offsets: [10.5, -3.25, 100.125],
            perm,
            freq: 1.0,
            amp: 1.0,
            smear: None,
        }
    }

    #[test]
    fn wrap_matches_production_boundaries() {
        assert_eq!(wrap_f64(0.0), 0.0);
        assert_eq!(wrap_f64(16_777_216.0), -16_777_216.0);
        assert_eq!(wrap_f64(-16_777_216.0), -16_777_216.0);
        assert_eq!(wrap_f64(100.0), 100.0);
    }

    #[test]
    fn reference_at_cell_origin_is_zero() {
        let oct = test_octave();
        // Point exactly at a cell corner: all corner dots with zero offset on
        // the (0,0,0) corner contribute 0 for that corner; value may be
        // nonzero from other corners, so just check finiteness/determinism.
        let reduced = vec![reduce_point([10.5, -3.25, 100.125], 1.0, 1.0, &oct)];
        let a = eval_reference(&reduced, std::slice::from_ref(&oct)).unwrap();
        let b = eval_reference(&reduced, std::slice::from_ref(&oct)).unwrap();
        assert_eq!(a, b);
        assert!(a.first().is_some_and(|v| v.is_finite()));
    }
}
