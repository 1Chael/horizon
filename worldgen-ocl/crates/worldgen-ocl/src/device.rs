//! Platform/device enumeration and the JSON-serialisable device certificate.

use crate::error::{Error, Result};
use crate::ffi;
use serde::Serialize;
use std::ffi::c_void;
use std::mem::MaybeUninit;
use std::ptr::NonNull;

/// An `OpenCL` platform handle (validated non-null at enumeration).
pub struct Platform {
    id: NonNull<c_void>,
}

/// An `OpenCL` device handle (validated non-null at enumeration).
pub struct Device {
    id: NonNull<c_void>,
}

/// FP64 capability verdict for one device (plan §5 gate inputs).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "flat certificate: each bool is an independently reported gate input"
)]
pub struct Capability {
    /// `CL_DEVICE_DOUBLE_FP_CONFIG` raw bitfield.
    pub double_fp_config: u64,
    /// Round-to-nearest double support bit.
    pub round_to_nearest: bool,
    /// Denormal double support bit.
    pub denormals: bool,
    /// Inf/NaN double support bit.
    pub inf_nan: bool,
    /// Correctly-rounded divide/sqrt claim bit (probe is the authority).
    pub correctly_rounded_div_sqrt_claim: bool,
    /// `cl_khr_fp64` present, or an `OpenCL` 3.x device reporting double support.
    pub fp64_advertised: bool,
    /// `CL_DEVICE_COMPILER_AVAILABLE` was 1.
    pub compiler_available: bool,
    /// Little-endian device.
    pub little_endian: bool,
    /// All plan §5 gate inputs present.
    pub eligible: bool,
    /// Human-readable reasons when not eligible (empty when eligible).
    pub rejection_reasons: Vec<String>,
}

impl Capability {
    fn evaluate(config: u64, fp64_advertised: bool, compiler: bool, little: bool) -> Self {
        let round_to_nearest = config & ffi::CL_FP_ROUND_TO_NEAREST != 0;
        let denormals = config & ffi::CL_FP_DENORM != 0;
        let inf_nan = config & ffi::CL_FP_INF_NAN != 0;
        let div_sqrt = config & ffi::CL_FP_CORRECTLY_ROUNDED_DIV_SQRT != 0;
        let mut reasons = Vec::new();
        if !fp64_advertised {
            reasons.push("no cl_khr_fp64 and no OpenCL 3.x double support".to_string());
        }
        if !round_to_nearest {
            reasons.push("CL_FP_ROUND_TO_NEAREST absent".to_string());
        }
        if !denormals {
            reasons.push("CL_FP_DENORM absent".to_string());
        }
        if !inf_nan {
            reasons.push("CL_FP_INF_NAN absent".to_string());
        }
        if !compiler {
            reasons.push("no OpenCL compiler available".to_string());
        }
        if !little {
            reasons.push("big-endian device (host buffers would need swapping)".to_string());
        }
        Self {
            double_fp_config: config,
            round_to_nearest,
            denormals,
            inf_nan,
            correctly_rounded_div_sqrt_claim: div_sqrt,
            fp64_advertised,
            compiler_available: compiler,
            little_endian: little,
            eligible: reasons.is_empty(),
            rejection_reasons: reasons,
        }
    }
}

/// Serialisable certificate for one device (no unique machine identifiers).
#[expect(
    clippy::struct_excessive_bools,
    reason = "flat certificate: each bool is an independently reported device fact"
)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DeviceCertificate {
    /// Platform display name.
    pub platform_name: String,
    /// Platform version string.
    pub platform_version: String,
    /// Platform vendor string.
    pub platform_vendor: String,
    /// Device display name.
    pub device_name: String,
    /// Device vendor string.
    pub device_vendor: String,
    /// Device version string.
    pub device_version: String,
    /// Driver version string.
    pub driver_version: String,
    /// `"cpu"`, `"gpu"`, `"accelerator"`, `"custom"` or `"unknown"`.
    pub device_kind: String,
    /// Max compute units.
    pub compute_units: u32,
    /// Max clock frequency in MHz.
    pub max_clock_mhz: u32,
    /// Global memory in bytes.
    pub global_mem_bytes: u64,
    /// Max single allocation in bytes.
    pub max_mem_alloc_bytes: u64,
    /// `CL_DEVICE_SINGLE_FP_CONFIG` raw bitfield.
    pub single_fp_config: u64,
    /// Correctly-rounded-divide-sqrt bit in the single config.
    pub correctly_rounded_single: bool,
    /// `CL_DEVICE_HOST_UNIFIED_MEMORY` was 1.
    pub host_unified_memory: bool,
    /// `CL_DEVICE_QUEUE_PROPERTIES` raw bitfield (deprecated param, recorded).
    pub queue_properties: u64,
    /// Tier 0 leaf kernels are f32 with host-side f64 reduction, so FP64 is
    /// not required for them (Phase 2b review finding, verified in
    /// production code: leaf/graph arithmetic is f32). The Tier 1 graph
    /// kernel does its noise reduction in-kernel in f64 and therefore
    /// requires `fp64_required_graph` below.
    pub fp64_required_tier01: bool,
    /// Tier 1 graph kernels require device FP64 (in-kernel f64 reduction).
    pub fp64_required_graph: bool,
    /// Single-precision config has round-to-nearest + inf/NaN + denormals:
    /// eligible for the f32 Tier 0/1 kernels (probe in the chosen mode is
    /// still the authority).
    pub tier01_eligible: bool,
    /// FP64 is native to the platform stack (heuristic: false only for the
    /// Mesa `rusticl` stack, whose FP64 is feature-forced/emulated on this
    /// machine; the probe result is the authority, this is a label).
    pub fp64_native: bool,
    /// Relevant environment overrides in effect (`NAME=value`), from an
    /// allowlist of codegen/feature-changing variables. Empty on a stock install.
    pub env_overrides: Vec<String>,
    /// Extension names (platform-reported; no identifiers).
    pub extensions: Vec<String>,
    /// Capability verdict.
    pub capability: Capability,
}

impl Platform {
    /// Query one platform info parameter as a string.
    ///
    /// # Errors
    /// Driver call failure or malformed info bytes.
    pub(crate) fn info_string(
        &self,
        loader: &crate::ffi::Loader,
        param: u32,
        what: &'static str,
    ) -> Result<String> {
        query_string(loader.get_platform_info, self.id.as_ptr(), param, what)
    }
}

impl Device {
    pub(crate) fn raw_id(&self) -> *mut std::ffi::c_void {
        self.id.as_ptr()
    }

    /// Enumerate devices of `platform` (all types).
    ///
    /// # Errors
    /// Driver call failure or a null handle in the returned list.
    pub(crate) fn enumerate(
        loader: &crate::ffi::Loader,
        platform: &Platform,
    ) -> Result<Vec<Device>> {
        let ids = enumerate_ids(loader, platform)?;
        let mut devices = Vec::with_capacity(ids.len());
        for raw in ids {
            devices.push(Device {
                id: ffi::valid_handle(raw, "device")?,
            });
        }
        Ok(devices)
    }

    /// Build the certificate for this device.
    ///
    /// # Errors
    /// Driver call failure or malformed info bytes.
    #[expect(
        clippy::too_many_lines,
        reason = "certificate assembly is one linear query sequence; splitting would scatter it"
    )]
    pub(crate) fn certificate(
        &self,
        loader: &crate::ffi::Loader,
        platform: &Platform,
    ) -> Result<DeviceCertificate> {
        let device_string = |param: u32, what: &'static str| {
            query_string(loader.get_device_info, self.id.as_ptr(), param, what)
        };
        let extensions_text = device_string(ffi::CL_DEVICE_EXTENSIONS, "device extensions")?;
        let extensions: Vec<String> = extensions_text
            .split_whitespace()
            .map(ToString::to_string)
            .collect();
        let config = scalar_u64(
            loader.get_device_info,
            self.id.as_ptr(),
            ffi::CL_DEVICE_DOUBLE_FP_CONFIG,
            "double fp config",
        )?;
        let compiler = scalar_bool(
            loader.get_device_info,
            self.id.as_ptr(),
            ffi::CL_DEVICE_COMPILER_AVAILABLE,
            "compiler available",
        )?;
        let little = scalar_bool(
            loader.get_device_info,
            self.id.as_ptr(),
            ffi::CL_DEVICE_ENDIAN_LITTLE,
            "device endian",
        )?;
        let device_kind = scalar_u64(
            loader.get_device_info,
            self.id.as_ptr(),
            ffi::CL_DEVICE_TYPE,
            "device type",
        )?;
        let single_config = scalar_u64(
            loader.get_device_info,
            self.id.as_ptr(),
            ffi::CL_DEVICE_SINGLE_FP_CONFIG,
            "single fp config",
        )?;
        let host_unified = scalar_bool(
            loader.get_device_info,
            self.id.as_ptr(),
            ffi::CL_DEVICE_HOST_UNIFIED_MEMORY,
            "host unified memory",
        )?;
        let queue_props = scalar_u64(
            loader.get_device_info,
            self.id.as_ptr(),
            ffi::CL_DEVICE_QUEUE_PROPERTIES,
            "queue properties",
        )?;
        let has_fp64_ext = extensions.iter().any(|e| e == "cl_khr_fp64");
        let version = device_string(ffi::CL_DEVICE_VERSION, "device version")?;
        let fp64_advertised = has_fp64_ext || (version.starts_with("OpenCL 3.") && config != 0);
        let platform_name = platform.info_string(loader, ffi::CL_PLATFORM_NAME, "platform name")?;
        let fp64_native = !platform_name_is_rusticl(&platform_name);
        Ok(DeviceCertificate {
            platform_name,
            platform_version: platform.info_string(
                loader,
                ffi::CL_PLATFORM_VERSION,
                "platform version",
            )?,
            platform_vendor: platform.info_string(
                loader,
                ffi::CL_PLATFORM_VENDOR,
                "platform vendor",
            )?,
            device_name: device_string(ffi::CL_DEVICE_NAME, "device name")?,
            device_vendor: device_string(ffi::CL_DEVICE_VENDOR, "device vendor")?,
            device_version: version,
            driver_version: device_string(ffi::CL_DEVICE_DRIVER_VERSION, "driver version")?,
            device_kind: kind_name(device_kind).to_string(),
            compute_units: scalar_u32(
                loader.get_device_info,
                self.id.as_ptr(),
                ffi::CL_DEVICE_MAX_COMPUTE_UNITS,
                "compute units",
            )?,
            max_clock_mhz: scalar_u32(
                loader.get_device_info,
                self.id.as_ptr(),
                ffi::CL_DEVICE_MAX_CLOCK_FREQUENCY,
                "max clock",
            )?,
            global_mem_bytes: scalar_u64(
                loader.get_device_info,
                self.id.as_ptr(),
                ffi::CL_DEVICE_GLOBAL_MEM_SIZE,
                "global mem",
            )?,
            max_mem_alloc_bytes: scalar_u64(
                loader.get_device_info,
                self.id.as_ptr(),
                ffi::CL_DEVICE_MAX_MEM_ALLOC_SIZE,
                "max mem alloc",
            )?,
            single_fp_config: single_config,
            correctly_rounded_single: single_config & ffi::CL_FP_CORRECTLY_ROUNDED_DIV_SQRT != 0,
            host_unified_memory: host_unified,
            queue_properties: queue_props,
            fp64_required_tier01: false,
            fp64_required_graph: true,
            tier01_eligible: single_config
                & (ffi::CL_FP_DENORM | ffi::CL_FP_INF_NAN | ffi::CL_FP_ROUND_TO_NEAREST)
                == (ffi::CL_FP_DENORM | ffi::CL_FP_INF_NAN | ffi::CL_FP_ROUND_TO_NEAREST),
            fp64_native,
            env_overrides: env_overrides(),
            extensions,
            capability: Capability::evaluate(config, fp64_advertised, compiler, little),
        })
    }
}

fn kind_name(bits: u64) -> &'static str {
    if bits == ffi::CL_DEVICE_TYPE_ALL {
        "all"
    } else if bits & ffi::CL_DEVICE_TYPE_CPU != 0 {
        "cpu"
    } else if bits & ffi::CL_DEVICE_TYPE_GPU != 0 {
        "gpu"
    } else if bits & (1 << 3) != 0 {
        "accelerator"
    } else if bits & (1 << 4) != 0 {
        "custom"
    } else {
        "unknown"
    }
}

/// Platforms present on this machine.
///
/// # Errors
/// Driver call failure or a null handle in the returned list. Zero platforms
/// is **not** an error (returns an empty vec).
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub(crate) fn enumerate_platforms(loader: &crate::ffi::Loader) -> Result<Vec<Platform>> {
    let mut count = MaybeUninit::<u32>::uninit();
    // SAFETY: null entries with the size-query form; `count` is a valid out-pointer.
    let rc = unsafe { (loader.get_platform_ids)(0, std::ptr::null_mut(), count.as_mut_ptr()) };
    ffi::check("clGetPlatformIDs", rc)?;
    // SAFETY: success guarantees `count` was written.
    let count = unsafe { count.assume_init() };
    let capacity = usize::try_from(count).map_err(|_| Error::SizeMismatch("platform count"))?;
    let mut raw: Vec<*mut c_void> = Vec::with_capacity(capacity);
    let mut written = MaybeUninit::<u32>::uninit();
    // SAFETY: buffer capacity is exactly the reported count; handles out-pointer valid.
    let rc = unsafe {
        (loader.get_platform_ids)(
            capacity_u32(capacity)?,
            raw.as_mut_ptr(),
            written.as_mut_ptr(),
        )
    };
    ffi::check("clGetPlatformIDs", rc)?;
    // SAFETY: success guarantees `written` was written.
    let written = unsafe { written.assume_init() };
    let written = usize::try_from(written).map_err(|_| Error::SizeMismatch("platform count"))?;
    if written > capacity {
        return Err(Error::SizeMismatch("platform count"));
    }
    // SAFETY: the driver wrote `written` initialised handles into the spare
    // capacity counted by the size query; lengths were just validated.
    unsafe { raw.set_len(written) };
    let mut platforms = Vec::with_capacity(raw.len());
    for ptr in raw {
        platforms.push(Platform {
            id: ffi::valid_handle(ptr, "platform")?,
        });
    }
    Ok(platforms)
}

#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
fn enumerate_ids(loader: &crate::ffi::Loader, platform: &Platform) -> Result<Vec<*mut c_void>> {
    let mut count = MaybeUninit::<u32>::uninit();
    // SAFETY: size-query form with null entries; `count` valid out-pointer.
    let rc = unsafe {
        (loader.get_device_ids)(
            platform.id.as_ptr(),
            ffi::CL_DEVICE_TYPE_ALL,
            0,
            std::ptr::null_mut(),
            count.as_mut_ptr(),
        )
    };
    ffi::check("clGetDeviceIDs", rc)?;
    // SAFETY: success guarantees `count` was written.
    let count = unsafe { count.assume_init() };
    let capacity = usize::try_from(count).map_err(|_| Error::SizeMismatch("device count"))?;
    let mut raw: Vec<*mut c_void> = Vec::with_capacity(capacity);
    let mut written = MaybeUninit::<u32>::uninit();
    // SAFETY: buffer capacity is exactly the reported count; out-pointer valid.
    let rc = unsafe {
        (loader.get_device_ids)(
            platform.id.as_ptr(),
            ffi::CL_DEVICE_TYPE_ALL,
            capacity_u32(capacity)?,
            raw.as_mut_ptr(),
            written.as_mut_ptr(),
        )
    };
    ffi::check("clGetDeviceIDs", rc)?;
    // SAFETY: success guarantees `written` was written.
    let written = unsafe { written.assume_init() };
    let written = usize::try_from(written).map_err(|_| Error::SizeMismatch("device count"))?;
    if written > capacity {
        return Err(Error::SizeMismatch("device count"));
    }
    // SAFETY: driver wrote `written` initialised handles (validated above).
    unsafe { raw.set_len(written) };
    Ok(raw)
}

fn capacity_u32(capacity: usize) -> Result<u32> {
    u32::try_from(capacity).map_err(|_| Error::SizeMismatch("count exceeds u32"))
}

#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
fn query_string(
    info_fn: ffi::InfoFn,
    id: *mut c_void,
    param: u32,
    what: &'static str,
) -> Result<String> {
    let bytes = ffi::query_info(
        |value, size, size_ret| {
            // SAFETY: `value`/`size_ret` are caller-provided per query_info contract.
            unsafe { info_fn(id, param, size, value, size_ret) }
        },
        "clGetInfo",
        what,
    )?;
    ffi::info_string(&bytes, what)
}

#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
fn query_bytes(
    info_fn: ffi::InfoFn,
    id: *mut c_void,
    param: u32,
    what: &'static str,
) -> Result<Vec<u8>> {
    ffi::query_info(
        |value, size, size_ret| {
            // SAFETY: `value`/`size_ret` are caller-provided per query_info contract.
            unsafe { info_fn(id, param, size, value, size_ret) }
        },
        "clGetInfo",
        what,
    )
}

fn scalar_u32(
    info_fn: ffi::InfoFn,
    id: *mut c_void,
    param: u32,
    what: &'static str,
) -> Result<u32> {
    ffi::info_u32(&query_bytes(info_fn, id, param, what)?, what)
}

fn scalar_u64(
    info_fn: ffi::InfoFn,
    id: *mut c_void,
    param: u32,
    what: &'static str,
) -> Result<u64> {
    ffi::info_u64(&query_bytes(info_fn, id, param, what)?, what)
}

fn scalar_bool(
    info_fn: ffi::InfoFn,
    id: *mut c_void,
    param: u32,
    what: &'static str,
) -> Result<bool> {
    ffi::info_bool(&query_bytes(info_fn, id, param, what)?, what)
}

fn platform_name_is_rusticl(name: &str) -> bool {
    name.eq_ignore_ascii_case("rusticl")
}

/// Allowlisted codegen/feature environment overrides currently in effect.
fn env_overrides() -> Vec<String> {
    const VARS: [&str; 3] = [
        "RUSTICL_FEATURES",
        "RUSTICL_ENABLE",
        "HSA_OVERRIDE_GFX_VERSION",
    ];
    let mut out = Vec::new();
    for var in VARS {
        if let Some(value) = std::env::var_os(var) {
            out.push(format!("{var}={}", value.to_string_lossy()));
        }
    }
    out
}

#[cfg(test)]
#[expect(clippy::assert_is_empty, reason = "test code")]
mod tests {
    use super::*;

    #[test]
    fn simulated_limits_reject() {
        // Phase 17 B7: simulated capability limits (PoCL-style small
        // configs) must reject with reasons, never pass silently.
        let none = Capability::evaluate(0, false, false, false);
        assert!(!none.eligible);
        assert!(
            none.rejection_reasons.len() >= 5,
            "{:?}",
            none.rejection_reasons
        );
        // Missing denormals only (round-to-nearest + inf/nan set).
        let no_denorm = Capability::evaluate(
            crate::ffi::CL_FP_ROUND_TO_NEAREST
                | crate::ffi::CL_FP_INF_NAN
                | crate::ffi::CL_FP_CORRECTLY_ROUNDED_DIV_SQRT,
            true,
            true,
            true,
        );
        assert!(!no_denorm.eligible);
        assert!(no_denorm
            .rejection_reasons
            .iter()
            .any(|r| r.contains("DENORM")));
        // Missing FP64 advertisement only.
        let no_fp64 = Capability::evaluate(0x3f, false, true, true);
        assert!(!no_fp64.eligible);
        assert!(no_fp64.rejection_reasons.iter().any(|r| r.contains("fp64")));
        // Big-endian only.
        let be = Capability::evaluate(0x3f, true, true, false);
        assert!(!be.eligible);
        assert!(be
            .rejection_reasons
            .iter()
            .any(|r| r.contains("big-endian")));
    }

    #[test]
    fn full_config_is_eligible() {
        let cap = Capability::evaluate(0x3f, true, true, true);
        assert!(cap.eligible);
        assert!(cap.rejection_reasons.is_empty());
        assert!(cap.round_to_nearest && cap.denormals && cap.inf_nan);
    }

    #[test]
    fn missing_fp64_is_rejected_with_reason() {
        let cap = Capability::evaluate(0, false, true, true);
        assert!(!cap.eligible);
        assert_eq!(cap.rejection_reasons.len(), 4);
    }
}
