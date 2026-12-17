//! L0 conformance probe: Java-semantics arithmetic/conversions on a device
//! vs a Rust CPU reference (plan Phase 2).
//!
//! The probe is the exactness authority (plan §5): a device is trusted only
//! if every category below reports 0 mismatches under default optimisation.

use crate::device::{Device, Platform};
use crate::error::{Error, Result};
use crate::exec::{self, Buffer, Context, Kernel, Program, Queue};
use crate::ffi::Loader;
use serde::{Deserialize, Serialize};
use std::ffi::c_void;
use std::time::Instant;

const JSEM_SOURCE: &str = include_str!("../../../kernels/jsem.cl");
const PROBE_SOURCE: &str = include_str!("../../../kernels/probe.cl");

/// The correctly-rounded-divide-sqrt flag (Phase 2b ladder). Required where
/// the device advertises it (`CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT` in the
/// single config); never used when the bit is absent.
pub const FP32_CRDSQ_FLAG: &str = "-cl-fp32-correctly-rounded-divide-sqrt";

/// Build options base for exact probe builds. No fast-math flags.
pub const EXACT_OPTIONS: &str = "-cl-std=CL1.2";

/// One rung of the per-device mode ladder (Phase 2b-1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModeSpec {
    /// Short mode name recorded in reports/certs.
    pub name: String,
    /// Full build-options string.
    pub options: String,
}

/// The mode ladder for a device with the given single-precision config:
/// default opt + CRDSQ flag (when advertised), then opt-disable + flag.
/// Without the CRDSQ bit the flag is skipped (recorded in the cert).
#[must_use]
pub fn ladder_modes(single_fp_config: u64) -> Vec<ModeSpec> {
    let crdsq = single_fp_config & crate::ffi::CL_FP_CORRECTLY_ROUNDED_DIV_SQRT != 0;
    let flag = if crdsq {
        format!(" {FP32_CRDSQ_FLAG}")
    } else {
        String::new()
    };
    let suffix = if crdsq { "+fp32crdsq" } else { "" };
    vec![
        ModeSpec {
            name: format!("default{suffix}"),
            options: format!("{EXACT_OPTIONS}{flag}"),
        },
        ModeSpec {
            name: format!("opt-disable{suffix}"),
            options: format!("{EXACT_OPTIONS} -cl-opt-disable{flag}"),
        },
    ]
}
/// Retry build when the default build fails (plan §5).
pub const OPT_DISABLE_OPTIONS: &str = "-cl-std=CL1.2 -cl-opt-disable";
/// Deliberately wrong build used only to prove the probe detects contraction.
pub const MAD_OPTIONS: &str = "-cl-std=CL1.2 -cl-mad-enable";

/// One op category result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CategoryResult {
    /// Op name (see `Op`).
    pub op: String,
    /// Mismatching values (NaN-payload-only diffs on arithmetic ops excluded, see below).
    pub mismatches: usize,
    /// Arithmetic-op results that were NaN with a different payload/sign than
    /// the Rust reference. IEEE does not pin NaN payloads for arithmetic and
    /// the production audits do not either (only min/max operand returns are
    /// payload-pinned, and those are strict). Counted for transparency.
    pub nan_payload_diffs: usize,
    /// Values tested.
    pub total: usize,
    /// First mismatch detail (`a_bits b_bits got want`), if any.
    pub first_mismatch: Option<String>,
}

/// Full L0 probe report for one device under one build.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProbeReport {
    /// `platform / device` label (no identifiers).
    pub device_label: String,
    /// Build options used.
    pub options: String,
    /// Ladder mode name that produced this report.
    pub mode: String,
    /// FNV-1a hash of kernel sources (cache key component).
    pub source_hash: String,
    /// Per-category results.
    pub categories: Vec<CategoryResult>,
    /// Contraction cases where the device returned the fused result.
    pub contraction_detected: usize,
    /// Warm run time in milliseconds.
    pub elapsed_ms: u128,
    /// All categories zero mismatches.
    pub pass: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Op {
    AddD,
    SubD,
    MulD,
    DivD,
    SqrtD,
    MinD,
    MaxD,
    AddF,
    SubF,
    MulF,
    DivF,
    SqrtF,
    MinF,
    MaxF,
    ContractD,
    ContractF,
    ToInt,
    ToLong,
    FloorToInt,
    FloorMod,
    AbsInt,
    ShlInt,
    ShrInt,
    WrapAddU32,
    WrapMulU32,
    AbsD,
    AbsF,
    RoundF,
}

impl Op {
    fn code(self) -> u32 {
        match self {
            Self::AddD => 0,
            Self::SubD => 1,
            Self::MulD => 2,
            Self::DivD => 3,
            Self::SqrtD => 4,
            Self::MinD => 5,
            Self::MaxD => 6,
            Self::AddF => 10,
            Self::SubF => 11,
            Self::MulF => 12,
            Self::DivF => 13,
            Self::SqrtF => 14,
            Self::MinF => 15,
            Self::MaxF => 16,
            Self::ContractD => 20,
            Self::ContractF => 21,
            Self::ToInt => 30,
            Self::ToLong => 31,
            Self::FloorToInt => 32,
            Self::FloorMod => 33,
            Self::AbsInt => 34,
            Self::ShlInt => 35,
            Self::ShrInt => 36,
            Self::WrapAddU32 => 37,
            Self::WrapMulU32 => 38,
            Self::AbsD => 39,
            Self::AbsF => 40,
            Self::RoundF => 41,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::AddD => "add_d",
            Self::SubD => "sub_d",
            Self::MulD => "mul_d",
            Self::DivD => "div_d",
            Self::SqrtD => "sqrt_d",
            Self::MinD => "min_d",
            Self::MaxD => "max_d",
            Self::AddF => "add_f",
            Self::SubF => "sub_f",
            Self::MulF => "mul_f",
            Self::DivF => "div_f",
            Self::SqrtF => "sqrt_f",
            Self::MinF => "min_f",
            Self::MaxF => "max_f",
            Self::ContractD => "contract_d",
            Self::ContractF => "contract_f",
            Self::ToInt => "to_int_saturating",
            Self::ToLong => "to_long_saturating",
            Self::FloorToInt => "floor_to_int",
            Self::FloorMod => "floormod_int",
            Self::AbsInt => "abs_int",
            Self::ShlInt => "shl_int_masked",
            Self::ShrInt => "shr_int_masked",
            Self::WrapAddU32 => "wrap_add_u32",
            Self::WrapMulU32 => "wrap_mul_u32",
            Self::AbsD => "abs_d_signbit",
            Self::AbsF => "abs_f_signbit",
            Self::RoundF => "math_round_f32",
        }
    }
    const ALL: [Op; 28] = [
        Op::AddD,
        Op::SubD,
        Op::MulD,
        Op::DivD,
        Op::SqrtD,
        Op::MinD,
        Op::MaxD,
        Op::AddF,
        Op::SubF,
        Op::MulF,
        Op::DivF,
        Op::SqrtF,
        Op::MinF,
        Op::MaxF,
        Op::ContractD,
        Op::ContractF,
        Op::ToInt,
        Op::ToLong,
        Op::FloorToInt,
        Op::FloorMod,
        Op::AbsInt,
        Op::ShlInt,
        Op::ShrInt,
        Op::WrapAddU32,
        Op::WrapMulU32,
        Op::AbsD,
        Op::AbsF,
        Op::RoundF,
    ];
}

/// Deterministic xorshift64* PRNG (fixed seed; cases are reproducible).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Random finite-ish double bits: uniform exponent in a sane band plus edges injected by caller.
    fn next_f64_bits(&mut self) -> u64 {
        let mantissa = self.next() & 0x000F_FFFF_FFFF_FFFF;
        let exponent = (self.next() % 400).wrapping_add(900); // ~2^-123 .. 2^276 scale band
        let sign = (self.next() & 1) << 63;
        sign | (exponent << 52) | mantissa
    }
    fn next_f32_bits(&mut self) -> u32 {
        let bits64 = self.next_f64_bits();
        // Narrow a random double to float then take its bits (finite, varied).
        f64_as_f32(f64::from_bits(bits64)).to_bits()
    }
}

fn edge_f64_bits() -> Vec<u64> {
    let values = [
        0.0f64,
        -0.0,
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        1.0e300,
        -1.0e300,
        1.0e-300,
        f64::MAX,
        f64::MIN_POSITIVE,
        5e-324,
        2.5e-324,
    ];
    let mut bits: Vec<u64> = values.iter().map(|v| v.to_bits()).collect();
    bits.push(0x7ff0_0000_0000_0000); // +inf
    bits.push(0xfff0_0000_0000_0000); // -inf
    bits.push(0x7ff8_0000_0000_0000); // canonical NaN
    bits.push(0x7ff0_0000_0000_0001); // NaN payload 1
    bits.push(0xfff8_1234_5678_9abc); // negative NaN payload
    bits.push(0x000f_ffff_ffff_ffff); // largest subnormal
    bits.push(0x0010_0000_0000_0000); // smallest normal
    bits.push(0x800f_ffff_ffff_ffff); // negative largest subnormal
                                      // Values near an integer-overflow boundary for conversions.
    for v in [
        2_147_483_647.0_f64,
        2_147_483_648.0,
        -2_147_483_649.0,
        4_294_967_295.0,
        -4_294_967_296.0,
    ] {
        bits.push(v.to_bits());
    }
    bits
}

fn java_min_f32_bits(a: u32, b: u32) -> u32 {
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    if x.is_nan() {
        return a;
    }
    if x == 0.0 && y == 0.0 {
        return a | b;
    }
    if x <= y {
        a
    } else {
        b
    }
}

fn java_max_f32_bits(a: u32, b: u32) -> u32 {
    let (x, y) = (f32::from_bits(a), f32::from_bits(b));
    if x.is_nan() {
        return a;
    }
    if x == 0.0 && y == 0.0 {
        return a & b;
    }
    if x >= y {
        a
    } else {
        b
    }
}

fn java_min_f64_bits(a: u64, b: u64) -> u64 {
    let (x, y) = (f64::from_bits(a), f64::from_bits(b));
    if x.is_nan() {
        return a;
    }
    if x == 0.0 && y == 0.0 {
        return a | b;
    }
    if x <= y {
        a
    } else {
        b
    }
}

fn java_max_f64_bits(a: u64, b: u64) -> u64 {
    let (x, y) = (f64::from_bits(a), f64::from_bits(b));
    if x.is_nan() {
        return a;
    }
    if x == 0.0 && y == 0.0 {
        return a & b;
    }
    if x >= y {
        a
    } else {
        b
    }
}

#[expect(
    clippy::arithmetic_side_effects,
    reason = "shifts are guarded to 0..32 and mirror production bit manipulation exactly"
)]
fn math_round_f32_bits(a: u32) -> u32 {
    let value = f32::from_bits(a);
    let bits = u32_as_i32(a);
    let shift = 149 - ((bits >> 23) & 0xff);
    let rounded: i32 = if (0..32).contains(&shift) {
        let mut significand = (bits & 0x7f_ffff) | 0x80_0000;
        if bits < 0 {
            significand = -significand;
        }
        ((significand >> shift) + 1) >> 1
    } else {
        f32_as_i32(value)
    };
    i32_as_f32(rounded).to_bits()
}

/// Low 32 bits of a 64-bit slot (float/int view of a probe input word).
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "deliberate narrowing: low word is the float/int operand"
)]
fn lo32(bits: u64) -> u32 {
    bits as u32
}

/// Reinterpret a u32 bit pattern as i32 (two's complement, Java int view).
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_wrap,
    reason = "bit reinterpretation, not a numeric conversion"
)]
fn u32_as_i32(bits: u32) -> i32 {
    bits as i32
}

/// Reinterpret i32 bits as u32.
#[expect(
    clippy::as_conversions,
    clippy::cast_sign_loss,
    reason = "bit reinterpretation, not a numeric conversion"
)]
fn i32_as_u32(value: i32) -> u32 {
    value as u32
}

/// Reinterpret i64 bits as u64.
#[expect(
    clippy::as_conversions,
    clippy::cast_sign_loss,
    reason = "bit reinterpretation, not a numeric conversion"
)]
fn i64_as_u64(value: i64) -> u64 {
    value as u64
}

/// Java saturating `(int)` cast of a float (Math.round fallback path).
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Java saturating cast semantics are the contract"
)]
fn f32_as_i32(value: f32) -> i32 {
    value as i32
}

/// Java saturating `(int)` cast of a double (Rust `as` saturates, NaN -> 0).
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Java saturating cast semantics are the contract"
)]
fn f64_as_i32(value: f64) -> i32 {
    value as i32
}

/// Java saturating `(long)` cast of a double.
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "Java saturating cast semantics are the contract"
)]
fn f64_as_i64(value: f64) -> i64 {
    value as i64
}

/// Narrow a random double to float for operand generation (values only;
/// results are never compared as doubles).
#[expect(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    reason = "operand generation only"
)]
fn f64_as_f32(value: f64) -> f32 {
    value as f32
}

/// java.lang.Math.round result (saturated int) converted to float, as in
/// production (`rounded as f32`): lossy above 2^24 by specification.
#[expect(
    clippy::as_conversions,
    clippy::cast_precision_loss,
    reason = "production conversion is defined as this lossy cast"
)]
fn i32_as_f32(value: i32) -> f32 {
    value as f32
}

/// Rust CPU reference for one case (`b` ignored by unary ops).
#[expect(
    clippy::arithmetic_side_effects,
    reason = "IEEE float arithmetic is the reference; integer ops use wrapping_*/checked paths or Java-defined overflow cases handled explicitly"
)]
fn expected(op: Op, a_bits: u64, b_bits: u64) -> u64 {
    let lhs = f64::from_bits(a_bits);
    let rhs = f64::from_bits(b_bits);
    let lhs_f = f32::from_bits(lo32(a_bits));
    let rhs_f = f32::from_bits(lo32(b_bits));
    match op {
        Op::AddD => (lhs + rhs).to_bits(),
        Op::SubD => (lhs - rhs).to_bits(),
        Op::MulD => (lhs * rhs).to_bits(),
        Op::DivD => (lhs / rhs).to_bits(),
        Op::SqrtD => lhs.sqrt().to_bits(),
        Op::MinD => java_min_f64_bits(a_bits, b_bits),
        Op::MaxD => java_max_f64_bits(a_bits, b_bits),
        Op::AddF => u64::from((lhs_f + rhs_f).to_bits()),
        Op::SubF => u64::from((lhs_f - rhs_f).to_bits()),
        Op::MulF => u64::from((lhs_f * rhs_f).to_bits()),
        Op::DivF => u64::from((lhs_f / rhs_f).to_bits()),
        Op::SqrtF => u64::from(lhs_f.sqrt().to_bits()),
        Op::MinF => u64::from(java_min_f32_bits(lo32(a_bits), lo32(b_bits))),
        Op::MaxF => u64::from(java_max_f32_bits(lo32(a_bits), lo32(b_bits))),
        Op::ContractD => {
            let product = lhs * rhs;
            (product + lhs).to_bits()
        }
        Op::ContractF => {
            let product = lhs_f * rhs_f;
            u64::from((product + lhs_f).to_bits())
        }
        Op::ToInt => u64::from(i32_as_u32(f64_as_i32(lhs))),
        Op::ToLong => i64_as_u64(f64_as_i64(lhs)),
        Op::FloorToInt => u64::from(i32_as_u32(f64_as_i32(lhs.floor()))),
        Op::FloorMod => {
            let (x, y) = (u32_as_i32(lo32(a_bits)), u32_as_i32(lo32(b_bits)));
            if y == 0 || (x == i32::MIN && y == -1) {
                0
            } else {
                let mut r = x % y;
                if r != 0 && ((r ^ y) < 0) {
                    r += y;
                }
                u64::from(i32_as_u32(r))
            }
        }
        Op::AbsInt => u64::from(i32_as_u32(u32_as_i32(lo32(a_bits)).wrapping_abs())),
        Op::ShlInt => u64::from(i32_as_u32(
            u32_as_i32(lo32(a_bits)).wrapping_shl(lo32(b_bits) & 31),
        )),
        Op::ShrInt => u64::from(i32_as_u32(
            u32_as_i32(lo32(a_bits)).wrapping_shr(lo32(b_bits) & 31),
        )),
        Op::WrapAddU32 => u64::from(lo32(a_bits).wrapping_add(lo32(b_bits))),
        Op::WrapMulU32 => u64::from(lo32(a_bits).wrapping_mul(lo32(b_bits))),
        Op::AbsD => a_bits & 0x7fff_ffff_ffff_ffff,
        Op::AbsF => u64::from(lo32(a_bits) & 0x7fff_ffff),
        Op::RoundF => u64::from(math_round_f32_bits(lo32(a_bits))),
    }
}

/// Fused-candidate check for contraction cases (host-side, for detection stats).
fn fused_value(op: Op, a_bits: u64, b_bits: u64) -> u64 {
    match op {
        Op::ContractD => {
            let a = f64::from_bits(a_bits);
            let b = f64::from_bits(b_bits);
            a.mul_add(b, a).to_bits()
        }
        Op::ContractF => {
            let a = f32::from_bits(lo32(a_bits));
            let b = f32::from_bits(lo32(b_bits));
            u64::from(a.mul_add(b, a).to_bits())
        }
        _ => expected(op, a_bits, b_bits),
    }
}

fn cases_for(op: Op, rng: &mut Rng) -> Vec<(u64, u64)> {
    const RANDOM_PAIRS: usize = 2048;
    let edges = edge_f64_bits();
    let mut cases: Vec<(u64, u64)> = Vec::new();
    match op {
        Op::ContractD | Op::ContractF => {
            // Collect cases where fused != unfused (otherwise they prove nothing).
            let mut tries: usize = 0;
            while cases.len() < 256 && tries < 200_000 {
                tries = tries.saturating_add(1);
                let (a, b) = if op == Op::ContractD {
                    (rng.next_f64_bits(), rng.next_f64_bits())
                } else {
                    (
                        u64::from(rng.next_f32_bits()),
                        u64::from(rng.next_f32_bits()),
                    )
                };
                if fused_value(op, a, b) != expected(op, a, b) {
                    cases.push((a, b));
                }
            }
        }
        Op::AddF | Op::SubF | Op::MulF | Op::DivF | Op::MinF | Op::MaxF => {
            for a in &edges {
                cases.push((u64::from(lo32(*a)), u64::from(lo32(*a))));
            }
            for _ in 0..RANDOM_PAIRS {
                cases.push((
                    u64::from(rng.next_f32_bits()),
                    u64::from(rng.next_f32_bits()),
                ));
            }
            // NaN payload pairs (float widths).
            for a in [0x7fc0_0000u32, 0x7f80_0001, 0xffc0_1234, 0x7f80_0000] {
                for b in [0x3f80_0000u32, 0x7fa0_0001, 0xbf80_0000] {
                    cases.push((u64::from(a), u64::from(b)));
                }
            }
        }
        Op::SqrtF | Op::AbsF | Op::RoundF => {
            for a in &edges {
                cases.push((u64::from(lo32(*a)), 0));
            }
            for _ in 0..RANDOM_PAIRS {
                cases.push((u64::from(rng.next_f32_bits()), 0));
            }
        }
        Op::ToInt | Op::ToLong | Op::FloorToInt | Op::SqrtD | Op::AbsD => {
            for a in &edges {
                cases.push((*a, 0));
            }
            for _ in 0..RANDOM_PAIRS {
                cases.push((rng.next_f64_bits(), 0));
            }
        }
        Op::FloorMod | Op::AbsInt | Op::ShlInt | Op::ShrInt | Op::WrapAddU32 | Op::WrapMulU32 => {
            let edge_ints: [u32; 10] = [
                0,
                1,
                u32::MAX,
                0x8000_0000,
                0x7fff_ffff,
                31,
                32,
                63,
                64,
                0xffff_ffff,
            ];
            for a in edge_ints {
                for b in edge_ints {
                    cases.push((u64::from(a), u64::from(b)));
                }
            }
            for _ in 0..RANDOM_PAIRS {
                cases.push((rng.next(), rng.next()));
            }
            // Shift counts beyond the width must mask (Java) — included above.
            for n in [0u64, 31, 32, 33, 63, 64, 100, u64::MAX] {
                cases.push((0x1234_5678, n));
                cases.push((0x8000_0000, n));
            }
        }
        _ => {
            for a in &edges {
                for b in &edges {
                    cases.push((*a, *b));
                }
            }
            for _ in 0..RANDOM_PAIRS {
                cases.push((rng.next_f64_bits(), rng.next_f64_bits()));
            }
        }
    }
    cases
}

#[must_use]
pub fn source_hash() -> String {
    // FNV-1a 64 over both kernel sources.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in JSEM_SOURCE.bytes().chain(PROBE_SOURCE.bytes()) {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("{hash:016x}")
}

#[must_use]
fn is_nan_bits(op: Op, bits: u64) -> bool {
    match op {
        Op::AddF
        | Op::SubF
        | Op::MulF
        | Op::DivF
        | Op::SqrtF
        | Op::ContractF
        | Op::AbsF
        | Op::MinF
        | Op::MaxF
        | Op::RoundF => {
            let b = lo32(bits);
            (b & 0x7f80_0000) == 0x7f80_0000 && (b & 0x007f_ffff) != 0
        }
        _ => {
            (bits & 0x7ff0_0000_0000_0000) == 0x7ff0_0000_0000_0000
                && (bits & 0x000f_ffff_ffff_ffff) != 0
        }
    }
}

#[must_use]
fn is_arithmetic(op: Op) -> bool {
    matches!(
        op,
        Op::AddD
            | Op::SubD
            | Op::MulD
            | Op::DivD
            | Op::SqrtD
            | Op::AddF
            | Op::SubF
            | Op::MulF
            | Op::DivF
            | Op::SqrtF
            | Op::ContractD
            | Op::ContractF
    )
}

/// Bit-exact, except arithmetic NaN payloads (see `nan_payload_diffs`).
#[must_use]
fn values_match(op: Op, got: u64, want: u64) -> bool {
    got == want || (is_arithmetic(op) && is_nan_bits(op, got) && is_nan_bits(op, want))
}

fn padded_global(count: usize, multiple: usize) -> Result<usize> {
    if multiple <= 1 {
        return Ok(count);
    }
    let rem = count
        .checked_rem(multiple)
        .ok_or(Error::SizeMismatch("padded global size"))?;
    if rem == 0 {
        Ok(count)
    } else {
        let pad = multiple
            .checked_sub(rem)
            .ok_or(Error::SizeMismatch("padded global size"))?;
        count
            .checked_add(pad)
            .ok_or(Error::SizeMismatch("padded global size"))
    }
}

/// Run one op category on one device under one build. Returns raw outputs.
fn run_op(
    symbols: &exec::ExecSymbols,
    device_raw: *mut c_void,
    context: &Context,
    queue: &Queue,
    kernel: &Kernel,
    op: Op,
    cases: &[(u64, u64)],
) -> Result<Vec<u64>> {
    let out_len = cases
        .len()
        .checked_mul(8)
        .ok_or(Error::SizeMismatch("case bytes"))?;
    let mut a_bytes = Vec::with_capacity(out_len);
    let mut b_bytes = Vec::with_capacity(out_len);
    for (a, b) in cases {
        a_bytes.extend_from_slice(&a.to_le_bytes());
        b_bytes.extend_from_slice(&b.to_le_bytes());
    }
    let out_len = cases
        .len()
        .checked_mul(8)
        .ok_or(Error::SizeMismatch("case bytes"))?;
    let flags_in = crate::ffi::CL_MEM_READ_ONLY | crate::ffi::CL_MEM_COPY_HOST_PTR;
    let buf_a = Buffer::create(symbols, context, flags_in, a_bytes.len(), Some(&a_bytes))?;
    let buf_b = Buffer::create(symbols, context, flags_in, b_bytes.len(), Some(&b_bytes))?;
    let buf_out = Buffer::create(
        symbols,
        context,
        crate::ffi::CL_MEM_READ_WRITE,
        out_len,
        None,
    )?;
    exec::set_kernel_arg_buffer(symbols, kernel, 0, &buf_a)?;
    exec::set_kernel_arg_buffer(symbols, kernel, 1, &buf_b)?;
    exec::set_kernel_arg_buffer(symbols, kernel, 2, &buf_out)?;
    exec::set_kernel_arg_bytes(symbols, kernel, 3, &op.code().to_le_bytes())?;
    let count = u32::try_from(cases.len()).map_err(|_| Error::SizeMismatch("case count"))?;
    exec::set_kernel_arg_bytes(symbols, kernel, 4, &count.to_le_bytes())?;
    // Pad the global size to the preferred work-group multiple; the kernel
    // bounds-checks `count` so padded items do no work (Phase 2b-6).
    let multiple = usize::try_from(kernel.preferred_multiple(symbols, device_raw))
        .map_err(|_| Error::SizeMismatch("preferred multiple"))?;
    let global = padded_global(cases.len(), multiple)?;
    exec::enqueue_range_1d(symbols, queue, kernel, global)?;
    queue.finish(symbols)?;
    let mut out_bytes = vec![0u8; out_len];
    exec::enqueue_read(symbols, queue, &buf_out, &mut out_bytes)?;
    let mut values = Vec::with_capacity(cases.len());
    for chunk in out_bytes.chunks_exact(8) {
        let array: [u8; 8] = chunk
            .try_into()
            .map_err(|_| Error::MalformedInfo("probe output"))?;
        values.push(u64::from_le_bytes(array));
    }
    Ok(values)
}

fn build_kernel(
    symbols: &exec::ExecSymbols,
    context: &Context,
    device_raw: *mut c_void,
    options: &str,
) -> Result<(Program, Kernel)> {
    let source = format!("#pragma OPENCL FP_CONTRACT OFF\n{JSEM_SOURCE}\n{PROBE_SOURCE}");
    let program = Program::build(symbols, context, device_raw, &[source], options)?;
    let kernel = Kernel::create(symbols, &program, "probe_op")?;
    Ok((program, kernel))
}

/// Run the full L0 probe on one device under one build option set.
pub(crate) fn run_probe(
    symbols: &exec::ExecSymbols,
    device_raw: *mut c_void,
    device_label: &str,
    mode: &ModeSpec,
) -> Result<ProbeReport> {
    let options = mode.options.as_str();
    let started = Instant::now();
    let context = Context::create(symbols, device_raw)?;
    let queue = Queue::create(symbols, &context, device_raw, false)?;
    let (program, kernel) = build_kernel(symbols, &context, device_raw, options)?;
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let mut categories = Vec::new();
    let mut contraction_detected = 0usize;
    let mut all_pass = true;
    for op in Op::ALL {
        let cases = cases_for(op, &mut rng);
        let got = run_op(symbols, device_raw, &context, &queue, &kernel, op, &cases)?;
        let mut mismatches = 0usize;
        let mut nan_payload_diffs = 0usize;
        let mut first: Option<String> = None;
        for (index, ((a, b), value)) in cases.iter().zip(got.iter()).enumerate() {
            let want = expected(op, *a, *b);
            if *value != want && values_match(op, *value, want) {
                nan_payload_diffs = nan_payload_diffs.saturating_add(1);
                continue;
            }
            if *value != want {
                mismatches = mismatches.saturating_add(1);
                if first.is_none() {
                    first = Some(format!(
                        "case {index}: a={a:#018x} b={b:#018x} got={value:#018x} want={want:#018x}"
                    ));
                }
            }
            if matches!(op, Op::ContractD | Op::ContractF)
                && *value == fused_value(op, *a, *b)
                && *value != want
            {
                contraction_detected = contraction_detected.saturating_add(1);
            }
        }
        if mismatches != 0 {
            all_pass = false;
        }
        categories.push(CategoryResult {
            op: op.name().to_string(),
            mismatches,
            nan_payload_diffs,
            total: cases.len(),
            first_mismatch: first,
        });
    }
    drop(kernel);
    drop(program);
    drop(queue);
    drop(context);
    Ok(ProbeReport {
        device_label: device_label.to_string(),
        options: options.to_string(),
        mode: mode.name.clone(),
        source_hash: source_hash(),
        categories,
        contraction_detected,
        elapsed_ms: started.elapsed().as_millis(),
        pass: all_pass,
    })
}

/// Probe every eligible device; returns one report per eligible device
/// (default build, each followed by a `-cl-mad-enable` contraction check
/// encoded as a second report entry with `pass` reflecting detection only
/// for contract categories — see Phase 2 report for interpretation).
///
/// # Errors
/// Driver call/build failure on any device stops the run (exact-or-off:
/// an unbuilt probe is a failed probe, never a pass).
pub(crate) fn probe_all(
    loader: &Loader,
    options: &str,
    device_filter: &dyn Fn(&crate::device::DeviceCertificate) -> bool,
) -> Result<Vec<ProbeReport>> {
    let mode = ModeSpec {
        name: "explicit".to_string(),
        options: options.to_string(),
    };
    probe_with_modes(loader, device_filter, &move |_| vec![mode.clone()])
}

/// Run the Phase 2b mode ladder on every eligible device; the applicable
/// modes per device come from its single-precision config.
///
/// # Errors
/// Driver call/build failure on any eligible device.
pub(crate) fn probe_ladder_all(
    loader: &Loader,
    device_filter: &dyn Fn(&crate::device::DeviceCertificate) -> bool,
) -> Result<Vec<ProbeReport>> {
    probe_with_modes(loader, device_filter, &|cert| {
        ladder_modes(cert.single_fp_config)
    })
}

fn probe_with_modes(
    loader: &Loader,
    device_filter: &dyn Fn(&crate::device::DeviceCertificate) -> bool,
    modes_for: &dyn Fn(&crate::device::DeviceCertificate) -> Vec<ModeSpec>,
) -> Result<Vec<ProbeReport>> {
    let symbols = exec::resolve(loader)?;
    let platforms = crate::device::enumerate_platforms(loader)?;
    let mut reports = Vec::new();
    for platform in &platforms {
        probe_platform(
            loader,
            &symbols,
            platform,
            device_filter,
            modes_for,
            &mut reports,
        )?;
    }
    Ok(reports)
}

fn probe_platform(
    loader: &Loader,
    symbols: &exec::ExecSymbols,
    platform: &Platform,
    device_filter: &dyn Fn(&crate::device::DeviceCertificate) -> bool,
    modes_for: &dyn Fn(&crate::device::DeviceCertificate) -> Vec<ModeSpec>,
    reports: &mut Vec<ProbeReport>,
) -> Result<()> {
    let devices = Device::enumerate(loader, platform)?;
    for device in &devices {
        let cert = device.certificate(loader, platform)?;
        if !device_filter(&cert) {
            continue;
        }
        let label = format!("{} / {}", cert.platform_name, cert.device_name);
        for mode in modes_for(&cert) {
            let report = run_probe(symbols, device.raw_id(), &label, &mode)?;
            reports.push(report);
        }
    }
    Ok(())
}

/// Cache path for a probe verdict (device label + options + source hash).
#[must_use]
pub fn cache_key(device_label: &str, options: &str) -> String {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in device_label
        .bytes()
        .chain(options.bytes())
        .chain(source_hash().bytes())
    {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    format!("l0-{hash:016x}.json")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contract_cases_distinguish_fused_from_unfused() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for op in [Op::ContractD, Op::ContractF] {
            let cases = cases_for(op, &mut rng);
            assert!(!cases.is_empty(), "no distinguishing cases for {op:?}");
            for (a, b) in cases {
                assert_ne!(fused_value(op, a, b), expected(op, a, b));
            }
        }
    }

    #[test]
    fn java_min_max_match_production_semantics() {
        // NaN payloads preserved (production asserts the same, Phase 56).
        assert_eq!(java_min_f32_bits(0x7fa0_0001, 0x3f80_0000), 0x7fa0_0001);
        assert_eq!(java_min_f32_bits(0x3f80_0000, 0x7fa0_0001), 0x7fa0_0001);
        assert_eq!(java_max_f32_bits(0x8000_0000, 0x0000_0000), 0x0000_0000);
        assert_eq!(java_min_f32_bits(0x8000_0000, 0x0000_0000), 0x8000_0000);
    }

    #[test]
    fn ladder_includes_crdsqs_flag_only_when_advertised() {
        let with_bit = ladder_modes(0xbf);
        assert_eq!(with_bit.len(), 2);
        for mode in &with_bit {
            assert!(
                mode.options.contains(FP32_CRDSQ_FLAG),
                "flag missing in {}",
                mode.name
            );
            assert!(mode.name.contains("fp32crdsq"));
        }
        let without_bit = ladder_modes(0x06);
        for mode in &without_bit {
            assert!(!mode.options.contains(FP32_CRDSQ_FLAG));
        }
    }

    #[test]
    fn exact_options_contain_no_banned_flags() {
        for banned in [
            "-cl-fast-relaxed-math",
            "-cl-mad-enable",
            "-cl-unsafe-math-optimizations",
            "-cl-finite-math-only",
            "-cl-no-signed-zeros",
            "-cl-denorms-are-zero",
        ] {
            assert!(
                !EXACT_OPTIONS.contains(banned),
                "banned flag in exact options"
            );
            assert!(!OPT_DISABLE_OPTIONS.contains(banned));
        }
    }
}
