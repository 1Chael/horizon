//! Minimal hand-written `OpenCL` FFI (CL 1.2 entry points used in Phase 1).
//!
//! Contracts per symbol (assumed Rust-side binding):
//! - Handles are opaque pointers, non-null on success; null is rejected.
//! - Out-parameters are written only on `CL_SUCCESS`; read via `MaybeUninit`.
//! - Info buffers: two-call pattern; the callee reports the actual byte size,
//!   which is validated against the allocation before any byte is read.
//! - The loader library is owned by [`super::OclRuntime`] and outlives every
//!   function pointer copied out of it (the library handle is the last field
//!   dropped and no `Drop` impl uses the pointers).

use crate::error::{Error, Result};
use std::ffi::c_void;
use std::ptr::NonNull;

pub(crate) type ClInt = i32;
pub(crate) type ClUint = u32;
pub(crate) type ClUlong = u64;
pub(crate) type ClPlatformId = *mut c_void;
pub(crate) type ClDeviceId = *mut c_void;

pub(crate) const CL_SUCCESS: ClInt = 0;
pub(crate) const CL_TRUE: u32 = 1;
pub(crate) const CL_FALSE: u32 = 0;
pub(crate) const CL_MEM_READ_WRITE: u64 = 1 << 0;
pub(crate) const CL_MEM_READ_ONLY: u64 = 1 << 2;
pub(crate) const CL_MEM_COPY_HOST_PTR: u64 = 1 << 5;
pub(crate) const CL_MEM_ALLOC_HOST_PTR: u64 = 1 << 4;
pub(crate) const CL_MAP_READ: u64 = 1 << 0;
pub(crate) const CL_MAP_WRITE: u64 = 1 << 1;
pub(crate) const CL_QUEUE_PROFILING_ENABLE: u64 = 1 << 1;
pub(crate) const CL_PROGRAM_BUILD_LOG: ClUint = 0x1183;
pub(crate) const CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE: ClUint = 0x11B3;
pub(crate) use std::mem::MaybeUninit;
pub(crate) const CL_PLATFORM_VERSION: ClUint = 0x0901;
pub(crate) const CL_PLATFORM_NAME: ClUint = 0x0902;
pub(crate) const CL_PLATFORM_VENDOR: ClUint = 0x0903;

pub(crate) const CL_DEVICE_TYPE: ClUint = 0x1000;
pub(crate) const CL_DEVICE_MAX_COMPUTE_UNITS: ClUint = 0x1002;
pub(crate) const CL_DEVICE_MAX_CLOCK_FREQUENCY: ClUint = 0x100C;
pub(crate) const CL_DEVICE_MAX_MEM_ALLOC_SIZE: ClUint = 0x1010;
pub(crate) const CL_DEVICE_GLOBAL_MEM_SIZE: ClUint = 0x101F;
pub(crate) const CL_DEVICE_COMPILER_AVAILABLE: ClUint = 0x1028;
pub(crate) const CL_DEVICE_PLATFORM: ClUint = 0x1031;
pub(crate) const CL_DEVICE_NAME: ClUint = 0x102B;
pub(crate) const CL_DEVICE_VENDOR: ClUint = 0x102C;
pub(crate) const CL_DEVICE_DRIVER_VERSION: ClUint = 0x102D;
pub(crate) const CL_DEVICE_VERSION: ClUint = 0x102F;
pub(crate) const CL_DEVICE_EXTENSIONS: ClUint = 0x1030;
pub(crate) const CL_DEVICE_DOUBLE_FP_CONFIG: ClUint = 0x1032;
pub(crate) const CL_DEVICE_SINGLE_FP_CONFIG: ClUint = 0x101B;
pub(crate) const CL_DEVICE_QUEUE_PROPERTIES: ClUint = 0x102A;
pub(crate) const CL_DEVICE_HOST_UNIFIED_MEMORY: ClUint = 0x1035;
pub(crate) const CL_DEVICE_ENDIAN_LITTLE: ClUint = 0x1026;

pub(crate) const CL_DEVICE_TYPE_ALL: ClUlong = 0xFFFF_FFFF;
pub(crate) const CL_DEVICE_TYPE_CPU: ClUlong = 1 << 1;
pub(crate) const CL_DEVICE_TYPE_GPU: ClUlong = 1 << 2;

/// `CL_FP_DENORM` bit in `CL_DEVICE_DOUBLE_FP_CONFIG`.
pub(crate) const CL_FP_DENORM: ClUlong = 1 << 0;
/// `CL_FP_INF_NAN` bit.
pub(crate) const CL_FP_INF_NAN: ClUlong = 1 << 1;
/// `CL_FP_ROUND_TO_NEAREST` bit.
pub(crate) const CL_FP_ROUND_TO_NEAREST: ClUlong = 1 << 2;
/// `CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT` bit.
pub(crate) const CL_FP_CORRECTLY_ROUNDED_DIV_SQRT: ClUlong = 1 << 7;

type GetPlatformIdsFn = unsafe extern "C" fn(ClUint, *mut ClPlatformId, *mut ClUint) -> ClInt;
type GetDeviceIdsFn =
    unsafe extern "C" fn(ClPlatformId, ClUlong, ClUint, *mut ClDeviceId, *mut ClUint) -> ClInt;
/// Both info entry points share this shape (platform/device ids are both
/// opaque `*mut c_void` handles in our binding).
pub(crate) type InfoFn =
    unsafe extern "C" fn(*mut c_void, ClUint, usize, *mut c_void, *mut usize) -> ClInt;

/// `clCreateProgramWithBinary` shape.
pub(crate) type CreateProgramBinaryFn = unsafe extern "C" fn(
    *mut c_void,
    ClUint,
    *const *mut c_void,
    *const usize,
    *const *const u8,
    *mut ClInt,
) -> *mut c_void;

/// `clGetEventProfilingInfo` shares the info-query shape.
pub(crate) type GetEventProfilingInfoFn = InfoFn;

/// `CL_PROGRAM_BINARY_SIZES` param.
pub(crate) const CL_PROGRAM_BINARY_SIZES: ClUint = 0x1165;
/// `CL_PROGRAM_BINARIES` param.
pub(crate) const CL_PROGRAM_BINARIES: ClUint = 0x1166;
/// `CL_PROFILING_COMMAND_START` param (ns timestamp).
pub(crate) const CL_PROFILING_COMMAND_START: ClUint = 0x1282;
/// `CL_PROFILING_COMMAND_END` param (ns timestamp).
pub(crate) const CL_PROFILING_COMMAND_END: ClUint = 0x1283;
/// `CL_EVENT_COMMAND_EXECUTION_STATUS` param.
pub(crate) const CL_EVENT_COMMAND_EXECUTION_STATUS: ClUint = 0x11D3;
/// `CL_COMPLETE` event status value.
pub(crate) const CL_COMPLETE: ClInt = 0;

/// The resolved `OpenCL` entry points plus the library that owns them.
pub(crate) struct Loader {
    pub(crate) get_platform_ids: GetPlatformIdsFn,
    pub(crate) get_device_ids: GetDeviceIdsFn,
    pub(crate) get_platform_info: InfoFn,
    pub(crate) get_device_info: InfoFn,
    // Last field: dropped last, after every copied function pointer.
    library: libloading::Library,
}

impl Loader {
    /// Load the ICD loader (`libOpenCL.so.1` / `OpenCL.dll`) and resolve symbols.
    ///
    /// # Errors
    /// [`Error::RuntimeNotFound`] if the library cannot be loaded,
    /// [`Error::SymbolMissing`] if a required entry point is absent.
    #[expect(
        unsafe_code,
        reason = "dlopen of the system ICD loader; see module contracts"
    )]
    pub(crate) fn load() -> Result<Self> {
        // SAFETY: dlopen of a fixed system library name; failure is an ordinary Err.
        let library = unsafe { libloading::Library::new("libOpenCL.so.1") }
            .or_else(|_| {
                // SAFETY: same fixed-name dlopen as above.
                unsafe { libloading::Library::new("OpenCL.dll") }
            })
            .map_err(|e| Error::RuntimeNotFound(e.to_string()))?;
        Ok(Self {
            get_platform_ids: load_symbol(&library, b"clGetPlatformIDs\0")?,
            get_device_ids: load_symbol(&library, b"clGetDeviceIDs\0")?,
            get_platform_info: load_symbol(&library, b"clGetPlatformInfo\0")?,
            get_device_info: load_symbol(&library, b"clGetDeviceInfo\0")?,
            library,
        })
    }
}

impl Loader {
    pub(crate) fn library(&self) -> &libloading::Library {
        &self.library
    }
}

/// Copy one function pointer out of the library.
///
/// SAFETY (caller contract): the library outlives the copied pointer because
/// [`Loader`] stores the `Library` next to the pointers and drops it last;
/// no code runs the pointers during or after `Loader` drop.
#[expect(unsafe_code, reason = "FFI symbol resolution; see SAFETY note")]
fn load_symbol<T: Copy>(library: &libloading::Library, name: &[u8]) -> Result<T> {
    // SAFETY: `name` is a NUL-terminated static byte string at every call site.
    let symbol =
        unsafe { library.get::<T>(name) }.map_err(|_| Error::SymbolMissing(symbol_name(name)))?;
    Ok(*symbol)
}

const fn symbol_name(name: &[u8]) -> &'static str {
    // Call sites pass string literals; a non-literal would be a coding error,
    // surfaced as a lossy static name rather than a panic.
    match name {
        b"clGetPlatformIDs\0" => "clGetPlatformIDs",
        b"clGetDeviceIDs\0" => "clGetDeviceIDs",
        b"clGetPlatformInfo\0" => "clGetPlatformInfo",
        b"clGetDeviceInfo\0" => "clGetDeviceInfo",
        _ => "<unknown>",
    }
}

/// Check an `OpenCL` result code.
pub(crate) fn check(function: &'static str, code: ClInt) -> Result<()> {
    if code == CL_SUCCESS {
        Ok(())
    } else {
        Err(Error::ClCall { function, code })
    }
}

/// Two-call info query: returns exactly the bytes the driver reported.
///
/// # Errors
/// Propagates the driver call failure, or [`Error::SizeMismatch`] if the
/// second call reports more bytes than the size query promised.
#[expect(
    unsafe_code,
    reason = "MaybeUninit out-params; written only on CL_SUCCESS per API contract"
)]
pub(crate) fn query_info(
    mut call: impl FnMut(*mut c_void, usize, *mut usize) -> ClInt,
    function: &'static str,
    what: &'static str,
) -> Result<Vec<u8>> {
    let mut size = MaybeUninit::<usize>::uninit();
    // `size` is a valid out-pointer; null value with size 0 is the size-query form.
    let rc = call(std::ptr::null_mut(), 0, size.as_mut_ptr());
    check(function, rc)?;
    // SAFETY: success guarantees the callee wrote `size` (API contract).
    let size = unsafe { size.assume_init() };
    let mut buffer = vec![0u8; size];
    let mut written = MaybeUninit::<usize>::uninit();
    // Buffer is a valid allocation of `size` bytes; `written` is a valid out-pointer.
    let rc = call(
        buffer.as_mut_ptr().cast::<c_void>(),
        buffer.len(),
        written.as_mut_ptr(),
    );
    check(function, rc)?;
    // SAFETY: success guarantees `written` was initialized.
    let written = unsafe { written.assume_init() };
    if written > buffer.len() {
        return Err(Error::SizeMismatch(what));
    }
    buffer.truncate(written);
    Ok(buffer)
}

/// Interpret info bytes as a NUL-terminated UTF-8 string.
pub(crate) fn info_string(bytes: &[u8], what: &'static str) -> Result<String> {
    let end = bytes
        .iter()
        .position(|b| *b == 0)
        .ok_or(Error::MalformedInfo(what))?;
    let slice = bytes.get(..end).ok_or(Error::MalformedInfo(what))?;
    String::from_utf8(slice.to_vec()).map_err(|_| Error::InvalidUtf8(what))
}

/// Interpret info bytes as a little-endian `u32` (exactly 4 bytes).
pub(crate) fn info_u32(bytes: &[u8], what: &'static str) -> Result<u32> {
    let slice = bytes
        .get(..4)
        .filter(|s| s.len() == 4)
        .ok_or(Error::MalformedInfo(what))?;
    let array: [u8; 4] = slice.try_into().map_err(|_| Error::MalformedInfo(what))?;
    Ok(u32::from_le_bytes(array))
}

/// Interpret info bytes as a little-endian `u64` (exactly 8 bytes).
pub(crate) fn info_u64(bytes: &[u8], what: &'static str) -> Result<u64> {
    let slice = bytes
        .get(..8)
        .filter(|s| s.len() == 8)
        .ok_or(Error::MalformedInfo(what))?;
    let array: [u8; 8] = slice.try_into().map_err(|_| Error::MalformedInfo(what))?;
    Ok(u64::from_le_bytes(array))
}

/// Interpret a `cl_bool`-shaped word: only 0 and 1 are valid bit patterns.
pub(crate) fn info_bool(bytes: &[u8], what: &'static str) -> Result<bool> {
    match info_u32(bytes, what)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(Error::MalformedInfo(what)),
    }
}

/// Validate a raw handle pointer into a `NonNull`.
pub(crate) fn valid_handle(ptr: *mut c_void, what: &'static str) -> Result<NonNull<c_void>> {
    NonNull::new(ptr).ok_or(Error::NullHandle(what))
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;

    #[test]
    fn string_stops_at_nul() {
        assert_eq!(info_string(b"PoCL\0junk", "x").unwrap(), "PoCL");
        assert!(info_string(b"no-nul", "x").is_err());
        assert!(info_string(&[0xff, 0], "x").is_err());
    }

    #[test]
    fn scalars_require_exact_width() {
        assert_eq!(info_u32(&[1, 0, 0, 0], "x").unwrap(), 1);
        assert!(info_u32(&[1, 0], "x").is_err());
        assert_eq!(info_u64(&1u64.to_le_bytes(), "x").unwrap(), 1);
        assert!(info_u64(&[1, 0, 0], "x").is_err());
    }

    #[test]
    fn bool_rejects_bit_patterns_other_than_0_or_1() {
        assert!(info_bool(&1u32.to_le_bytes(), "x").unwrap());
        assert!(!info_bool(&0u32.to_le_bytes(), "x").unwrap());
        assert!(info_bool(&7u32.to_le_bytes(), "x").is_err());
    }
}
