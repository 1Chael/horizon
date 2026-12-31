//! Safe-ish execution wrappers (context, queue, program, kernel, buffers).
//!
//! Ownership: each wrapper owns one `OpenCL` handle and releases it in `Drop`
//! through the matching `clRelease*`. Release failures in `Drop` cannot be
//! propagated (no caller to report to); the code is intentionally ignored
//! there and nowhere else — every fallible operation outside `Drop` returns
//! a typed [`Error`].

use crate::error::{Error, Result};
use crate::ffi::{ClInt, ClUint, Loader};
use std::ffi::c_void;
use std::ptr::NonNull;

/// An `OpenCL` context bound to one device.
pub struct Context {
    handle: NonNull<c_void>,
    release: ReleaseFn,
}

/// A command queue.
pub struct Queue {
    handle: NonNull<c_void>,
    release: ReleaseFn,
    /// Whether the queue was created with profiling enabled.
    pub profiling: bool,
}

/// A built `OpenCL` program.
pub struct Program {
    handle: NonNull<c_void>,
    release: ReleaseFn,
}

/// A kernel object.
pub struct Kernel {
    handle: NonNull<c_void>,
    release: ReleaseFn,
}

/// A device buffer.
pub struct Buffer {
    handle: NonNull<c_void>,
    release: ReleaseFn,
    len: usize,
}

/// A profiling event returned by an enqueue (Phase 12b kernel timing).
pub struct Event {
    handle: NonNull<c_void>,
    release: ReleaseFn,
}

type CreateContextFn = unsafe extern "C" fn(
    *const c_void,
    ClUint,
    *const *mut c_void,
    *mut c_void,
    *mut c_void,
    *mut ClInt,
) -> *mut c_void;
type ReleaseFn = unsafe extern "C" fn(*mut c_void) -> ClInt;
type CreateQueueFn = unsafe extern "C" fn(*mut c_void, *mut c_void, u64, *mut ClInt) -> *mut c_void;
type CreateQueuePropsFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, *const u64, *mut ClInt) -> *mut c_void;
type CreateProgramFn = unsafe extern "C" fn(
    *mut c_void,
    ClUint,
    *const *const i8,
    *const usize,
    *mut ClInt,
) -> *mut c_void;
type BuildProgramFn = unsafe extern "C" fn(
    *mut c_void,
    ClUint,
    *const *mut c_void,
    *const i8,
    *mut c_void,
    *mut c_void,
) -> ClInt;
type CreateKernelFn = unsafe extern "C" fn(*mut c_void, *const i8, *mut ClInt) -> *mut c_void;
type SetKernelArgFn = unsafe extern "C" fn(*mut c_void, ClUint, usize, *const c_void) -> ClInt;
type CreateBufferFn =
    unsafe extern "C" fn(*mut c_void, u64, usize, *mut c_void, *mut ClInt) -> *mut c_void;
type EnqueueRangeFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    ClUint,
    *const usize,
    *const usize,
    *const usize,
    ClUint,
    *const *mut c_void,
    *mut *mut c_void,
) -> ClInt;
type EnqueueBufferFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    u32,
    usize,
    usize,
    *mut c_void,
    ClUint,
    *const *mut c_void,
    *mut *mut c_void,
) -> ClInt;
type FinishFn = unsafe extern "C" fn(*mut c_void) -> ClInt;
type EnqueueMapBufferFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    u32,
    u64,
    usize,
    usize,
    u32,
    *const c_void,
    *mut c_void,
    *mut ClInt,
) -> *mut c_void;
type EnqueueUnmapMemObjectFn = unsafe extern "C" fn(
    *mut c_void,
    *mut c_void,
    *mut c_void,
    u32,
    *const c_void,
    *mut c_void,
) -> ClInt;
type GetProgramInfoFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, u32, usize, *mut c_void, *mut usize) -> ClInt;
type GetKernelInfoFn =
    unsafe extern "C" fn(*mut c_void, *mut c_void, u32, usize, *mut c_void, *mut usize) -> ClInt;

#[derive(Clone, Copy)]
pub(crate) struct ExecSymbols {
    create_context: CreateContextFn,
    release_context: ReleaseFn,
    create_queue: CreateQueueFn,
    create_queue_props: Option<CreateQueuePropsFn>,
    release_queue: ReleaseFn,
    create_program: CreateProgramFn,
    build_program: BuildProgramFn,
    create_kernel: CreateKernelFn,
    set_kernel_arg: SetKernelArgFn,
    release_kernel: ReleaseFn,
    release_program: ReleaseFn,
    create_buffer: CreateBufferFn,
    release_mem: ReleaseFn,
    enqueue_range: EnqueueRangeFn,
    enqueue_read: EnqueueBufferFn,
    enqueue_map_buffer: Option<EnqueueMapBufferFn>,
    enqueue_unmap_mem_object: Option<EnqueueUnmapMemObjectFn>,
    enqueue_write: EnqueueBufferFn,
    finish: FinishFn,
    get_kernel_info: GetKernelInfoFn,
    get_program_info: GetProgramInfoFn,
    create_program_binary: crate::ffi::CreateProgramBinaryFn,
    program_info: crate::ffi::InfoFn,
    get_event_profiling_info: crate::ffi::GetEventProfilingInfoFn,
    release_event: ReleaseFn,
    get_event_info: crate::ffi::InfoFn,
    get_device_info: crate::ffi::InfoFn,
    get_platform_info: Option<crate::ffi::InfoFn>,
}

impl Context {
    /// Create a context for one device.
    ///
    /// # Errors
    /// Driver call failure (creation returns null with an error code).
    #[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
    pub fn create(symbols: &ExecSymbols, device: *mut c_void) -> Result<Self> {
        let mut err = crate::ffi::MaybeUninit::<ClInt>::uninit();
        let devices: [*mut c_void; 1] = [device];
        // SAFETY: `devices` is a valid 1-element array for the call duration;
        // properties/notification/user_data are null per the 1.2 contract.
        let raw = unsafe {
            (symbols.create_context)(
                std::ptr::null(),
                1,
                devices.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                err.as_mut_ptr(),
            )
        };
        // SAFETY: success (`CL_SUCCESS`) guarantees `err` was written.
        let code = unsafe { err.assume_init() };
        crate::ffi::check("clCreateContext", code)?;
        Ok(Self {
            handle: crate::ffi::valid_handle(raw, "context")?,
            release: symbols.release_context,
        })
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.handle.as_ptr()
    }
}

impl Queue {
    /// Create an in-order queue; profiling when requested and supported.
    ///
    /// Prefers `clCreateCommandQueueWithProperties` (`OpenCL` 2.0+) when the
    /// runtime exposes it, else falls back to `clCreateCommandQueue` (D6).
    ///
    /// # Errors
    /// Driver call failure.
    #[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
    pub fn create(
        symbols: &ExecSymbols,
        context: &Context,
        device: *mut c_void,
        profiling: bool,
    ) -> Result<Self> {
        let mut err = crate::ffi::MaybeUninit::<ClInt>::uninit();
        let prop = if profiling {
            crate::ffi::CL_QUEUE_PROFILING_ENABLE
        } else {
            0
        };
        // Creation attempts, in order (Phase 12b): properties queue
        // with the requested profiling flag, plain 1.2 queue with the
        // flag, plain queue without profiling (AMD rejects the
        // properties form with profiling on this driver — measured).
        let mut raw: *mut c_void = std::ptr::null_mut();
        let mut code = crate::ffi::CL_SUCCESS;
        let mut made_profiling = false;
        if let Some(create_props) = symbols.create_queue_props {
            let props: [u64; 2] = [prop, 0];
            // SAFETY: `props` is a valid NUL-terminated property array.
            raw = unsafe { create_props(context.raw(), device, props.as_ptr(), err.as_mut_ptr()) };
            // SAFETY: success guarantees `err` was written.
            code = unsafe { err.assume_init() };
            made_profiling = profiling;
        }
        if code != crate::ffi::CL_SUCCESS {
            // SAFETY: plain 1.2 creation with scalar property flags.
            raw = unsafe { (symbols.create_queue)(context.raw(), device, prop, err.as_mut_ptr()) };
            // SAFETY: success guarantees `err` was written.
            code = unsafe { err.assume_init() };
            made_profiling = profiling;
        }
        if code != crate::ffi::CL_SUCCESS && profiling {
            // Last resort: no profiling (events carry no timestamps;
            // device_ns stays 0 and tables show enqueue time only).
            // SAFETY: plain creation with no properties.
            raw = unsafe { (symbols.create_queue)(context.raw(), device, 0, err.as_mut_ptr()) };
            // SAFETY: success guarantees `err` was written.
            code = unsafe { err.assume_init() };
            made_profiling = false;
        }
        crate::ffi::check("clCreateCommandQueue", code)?;
        Ok(Self {
            handle: crate::ffi::valid_handle(raw, "command queue")?,
            release: symbols.release_queue,
            profiling: made_profiling,
        })
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.handle.as_ptr()
    }

    /// Block until all queued work completes.
    ///
    /// # Errors
    /// Driver call failure.
    #[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
    pub fn finish(&self, symbols: &ExecSymbols) -> Result<()> {
        // SAFETY: queue handle owned by self and non-null.
        let rc = unsafe { (symbols.finish)(self.raw()) };
        crate::ffi::check("clFinish", rc)
    }
}

impl Program {
    /// Create and build a program from sources with the given options.
    ///
    /// On build failure the driver build log is returned in
    /// [`Error::BuildFailed`].
    ///
    /// # Errors
    /// Creation/build driver failure.
    #[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
    pub fn build(
        symbols: &ExecSymbols,
        context: &Context,
        device: *mut c_void,
        sources: &[String],
        options: &str,
    ) -> Result<Self> {
        let mut pointers: Vec<*const i8> = Vec::with_capacity(sources.len());
        let mut lengths: Vec<usize> = Vec::with_capacity(sources.len());
        for source in sources {
            pointers.push(source.as_ptr().cast::<i8>());
            lengths.push(source.len());
        }
        let mut err = crate::ffi::MaybeUninit::<ClInt>::uninit();
        // SAFETY: pointer/length arrays are valid for the call; sources outlive it.
        let raw = unsafe {
            (symbols.create_program)(
                context.raw(),
                capacity_u32(sources.len())?,
                pointers.as_ptr(),
                lengths.as_ptr(),
                err.as_mut_ptr(),
            )
        };
        // SAFETY: success guarantees `err` was written.
        let code = unsafe { err.assume_init() };
        crate::ffi::check("clCreateProgramWithSource", code)?;
        let program = Self {
            handle: crate::ffi::valid_handle(raw, "program")?,
            release: symbols.release_program,
        };
        let devices: [*mut c_void; 1] = [device];
        let options_c =
            std::ffi::CString::new(options).map_err(|_| Error::MalformedInfo("build options"))?;
        // SAFETY: devices array and options string are valid for the call.
        let rc = unsafe {
            (symbols.build_program)(
                program.raw(),
                1,
                devices.as_ptr(),
                options_c.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if rc != crate::ffi::CL_SUCCESS {
            let log = program.build_log(symbols, device).unwrap_or_default();
            return Err(Error::BuildFailed(log));
        }
        Ok(program)
    }

    /// Create a program from a cached binary blob and build it
    /// (Phase 12b program-binary cache).
    ///
    /// # Errors
    /// Creation/build driver failure (wrong-device or stale binaries
    /// surface here; callers fall back to a source build).
    #[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
    pub fn build_from_binary(
        symbols: &ExecSymbols,
        context: &Context,
        device: *mut c_void,
        binary: &[u8],
        options: &str,
    ) -> Result<Self> {
        let devices: [*mut c_void; 1] = [device];
        let lengths: [usize; 1] = [binary.len()];
        let ptrs: [*const u8; 1] = [binary.as_ptr()];
        let mut err = crate::ffi::MaybeUninit::<ClInt>::uninit();
        // SAFETY: arrays and binary slice valid for the call.
        let raw = unsafe {
            (symbols.create_program_binary)(
                context.raw(),
                1,
                devices.as_ptr(),
                lengths.as_ptr(),
                ptrs.as_ptr(),
                err.as_mut_ptr(),
            )
        };
        // SAFETY: success guarantees `err` was written.
        let code = unsafe { err.assume_init() };
        crate::ffi::check("clCreateProgramWithBinary", code)?;
        let program = Self {
            handle: crate::ffi::valid_handle(raw, "program")?,
            release: symbols.release_program,
        };
        let options_c =
            std::ffi::CString::new(options).map_err(|_| Error::MalformedInfo("build options"))?;
        // SAFETY: devices array and options string valid for the call.
        let rc = unsafe {
            (symbols.build_program)(
                program.raw(),
                1,
                devices.as_ptr(),
                options_c.as_ptr(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        };
        if rc != crate::ffi::CL_SUCCESS {
            let log = program.build_log(symbols, device).unwrap_or_default();
            return Err(Error::BuildFailed(log));
        }
        Ok(program)
    }

    /// Compiled binary for the (single) device of this program.
    ///
    /// # Errors
    /// Driver failure or no binary reported.
    #[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
    pub fn binaries(&self, symbols: &ExecSymbols) -> Result<Vec<u8>> {
        let mut size_ret = crate::ffi::MaybeUninit::<usize>::uninit();
        // SAFETY: size-query form with null value buffer.
        let rc = unsafe {
            (symbols.program_info)(
                self.raw(),
                crate::ffi::CL_PROGRAM_BINARY_SIZES,
                0,
                std::ptr::null_mut(),
                size_ret.as_mut_ptr(),
            )
        };
        crate::ffi::check("clGetProgramInfo(BINARY_SIZES)", rc)?;
        // SAFETY: success guarantees `size_ret` was written.
        let sizes_len = unsafe { size_ret.assume_init() };
        if sizes_len < std::mem::size_of::<usize>() {
            return Err(Error::MalformedInfo("program binary sizes"));
        }
        let mut sizes_buf = vec![0u8; sizes_len];
        // SAFETY: buffer valid for `sizes_len` bytes.
        let rc = unsafe {
            (symbols.program_info)(
                self.raw(),
                crate::ffi::CL_PROGRAM_BINARY_SIZES,
                sizes_buf.len(),
                sizes_buf.as_mut_ptr().cast::<c_void>(),
                std::ptr::null_mut(),
            )
        };
        crate::ffi::check("clGetProgramInfo(BINARY_SIZES)", rc)?;
        let mut total = 0usize;
        for chunk in sizes_buf.chunks_exact(std::mem::size_of::<usize>()) {
            let arr: [u8; 8] = chunk
                .try_into()
                .map_err(|_| Error::MalformedInfo("binary size entry"))?;
            total = total.saturating_add(usize::from_ne_bytes(arr));
        }
        if total == 0 {
            return Err(Error::MalformedInfo("empty program binary"));
        }
        // CL_PROGRAM_BINARIES semantics vary: some drivers copy into
        // caller buffers pointed to by the array, others return
        // driver-owned pointers. Pre-fill with our buffer, then copy
        // from the returned pointer if it differs.
        let mut buf = vec![0u8; total];
        let mut ptrs: [*mut u8; 1] = [buf.as_mut_ptr()];
        // SAFETY: pointers array valid; driver writes one pointer into it.
        let rc = unsafe {
            (symbols.program_info)(
                self.raw(),
                crate::ffi::CL_PROGRAM_BINARIES,
                std::mem::size_of::<*mut u8>(),
                ptrs.as_mut_ptr().cast::<c_void>(),
                std::ptr::null_mut(),
            )
        };
        crate::ffi::check("clGetProgramInfo(BINARIES)", rc)?;
        let returned = ptrs[0].cast_const();
        if returned.is_null() {
            return Err(Error::MalformedInfo("program binary pointer"));
        }
        if returned != buf.as_ptr() {
            // SAFETY: driver binary occupies `total` bytes at
            // `returned` while the program is alive (self).
            unsafe {
                std::ptr::copy_nonoverlapping(returned, buf.as_mut_ptr(), total);
            }
        }
        Ok(buf)
    }

    #[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
    fn build_log(&self, symbols: &ExecSymbols, device: *mut c_void) -> Result<String> {
        // clGetProgramBuildInfo(program, device, param, size, value, size_ret)
        let mut size = crate::ffi::MaybeUninit::<usize>::uninit();
        // SAFETY: size-query form with null value; `size` is a valid out-pointer.
        let rc = unsafe {
            (symbols.get_program_info)(
                self.raw(),
                device,
                crate::ffi::CL_PROGRAM_BUILD_LOG,
                0,
                std::ptr::null_mut(),
                size.as_mut_ptr(),
            )
        };
        crate::ffi::check("clGetProgramBuildInfo", rc)?;
        // SAFETY: success guarantees `size` was written.
        let size = unsafe { size.assume_init() };
        let mut buffer = vec![0u8; size];
        let mut written = crate::ffi::MaybeUninit::<usize>::uninit();
        // SAFETY: buffer valid for `size` bytes; `written` valid out-pointer.
        let rc = unsafe {
            (symbols.get_program_info)(
                self.raw(),
                device,
                crate::ffi::CL_PROGRAM_BUILD_LOG,
                buffer.len(),
                buffer.as_mut_ptr().cast::<c_void>(),
                written.as_mut_ptr(),
            )
        };
        crate::ffi::check("clGetProgramBuildInfo", rc)?;
        // SAFETY: success guarantees `written` was written.
        let written = unsafe { written.assume_init() };
        if written > buffer.len() {
            return Err(Error::SizeMismatch("build log"));
        }
        buffer.truncate(written);
        crate::ffi::info_string(&buffer, "build log")
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.handle.as_ptr()
    }
}

impl Kernel {
    /// Create a kernel by name.
    ///
    /// # Errors
    /// Driver call failure.
    #[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
    pub fn create(symbols: &ExecSymbols, program: &Program, name: &str) -> Result<Self> {
        let name_c =
            std::ffi::CString::new(name).map_err(|_| Error::MalformedInfo("kernel name"))?;
        let mut err = crate::ffi::MaybeUninit::<ClInt>::uninit();
        // SAFETY: name is a valid NUL-terminated string for the call.
        let raw =
            unsafe { (symbols.create_kernel)(program.raw(), name_c.as_ptr(), err.as_mut_ptr()) };
        // SAFETY: success guarantees `err` was written.
        let code = unsafe { err.assume_init() };
        crate::ffi::check("clCreateKernel", code)?;
        Ok(Self {
            handle: crate::ffi::valid_handle(raw, "kernel")?,
            release: symbols.release_kernel,
        })
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.handle.as_ptr()
    }

    /// Preferred work-group size multiple (0 if the query fails/unsupported).
    #[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
    pub fn preferred_multiple(&self, symbols: &ExecSymbols, device: *mut c_void) -> u32 {
        // clGetKernelWorkGroupInfo(kernel, device, param, size, value, size_ret)
        // The reported size is driver-chosen; allocate exactly that many
        // bytes on the heap (never a fixed stack slot).
        let mut size = crate::ffi::MaybeUninit::<usize>::uninit();
        // SAFETY: size-query form with null value; `size` is a valid out-pointer.
        let rc = unsafe {
            (symbols.get_kernel_info)(
                self.raw(),
                device,
                crate::ffi::CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                0,
                std::ptr::null_mut(),
                size.as_mut_ptr(),
            )
        };
        if rc != crate::ffi::CL_SUCCESS {
            return 0;
        }
        // SAFETY: success guarantees `size` was written.
        let size = unsafe { size.assume_init() };
        let mut buffer = vec![0u8; size];
        let mut written = crate::ffi::MaybeUninit::<usize>::uninit();
        // SAFETY: buffer has exactly the driver-reported size; `written` valid.
        let rc = unsafe {
            (symbols.get_kernel_info)(
                self.raw(),
                device,
                crate::ffi::CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE,
                buffer.len(),
                buffer.as_mut_ptr().cast::<c_void>(),
                written.as_mut_ptr(),
            )
        };
        if rc != crate::ffi::CL_SUCCESS {
            return 0;
        }
        crate::ffi::info_u32(&buffer, "preferred work-group multiple").unwrap_or(0)
    }
}

impl Buffer {
    /// Create a buffer, optionally copying host bytes in.
    ///
    /// # Errors
    /// Driver call failure, or a size that does not fit the API.
    #[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
    pub fn create(
        symbols: &ExecSymbols,
        context: &Context,
        flags: u64,
        len: usize,
        host: Option<&[u8]>,
    ) -> Result<Self> {
        let ptr: *mut c_void = match host {
            Some(bytes) => bytes.as_ptr().cast_mut().cast::<c_void>(),
            None => std::ptr::null_mut(),
        };
        let mut err = crate::ffi::MaybeUninit::<ClInt>::uninit();
        // SAFETY: host pointer is valid for `len` bytes when present; null/0 otherwise.
        let raw =
            unsafe { (symbols.create_buffer)(context.raw(), flags, len, ptr, err.as_mut_ptr()) };
        // SAFETY: success guarantees `err` was written.
        let code = unsafe { err.assume_init() };
        crate::ffi::check("clCreateBuffer", code)?;
        Ok(Self {
            handle: crate::ffi::valid_handle(raw, "buffer")?,
            release: symbols.release_mem,
            len,
        })
    }

    pub(crate) fn raw(&self) -> *mut c_void {
        self.handle.as_ptr()
    }

    /// Byte length this buffer was created with.
    pub fn len(&self) -> usize {
        self.len
    }
}

/// Set a kernel buffer argument.
///
/// # Errors
/// Driver call failure.
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn set_kernel_arg_buffer(
    symbols: &ExecSymbols,
    kernel: &Kernel,
    index: u32,
    buffer: &Buffer,
) -> Result<()> {
    let value: *mut c_void = buffer.raw();
    // SAFETY: argument is the buffer handle by value (size = pointer size).
    let rc = unsafe {
        (symbols.set_kernel_arg)(
            kernel.raw(),
            index,
            std::mem::size_of::<*mut c_void>(),
            std::ptr::from_ref(&value).cast::<c_void>(),
        )
    };
    crate::ffi::check("clSetKernelArg", rc)
}

/// Set a kernel scalar argument from raw bytes.
///
/// # Errors
/// Driver call failure.
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn set_kernel_arg_bytes(
    symbols: &ExecSymbols,
    kernel: &Kernel,
    index: u32,
    bytes: &[u8],
) -> Result<()> {
    // SAFETY: bytes are valid for their length for the call duration.
    let rc = unsafe {
        (symbols.set_kernel_arg)(
            kernel.raw(),
            index,
            bytes.len(),
            bytes.as_ptr().cast::<c_void>(),
        )
    };
    crate::ffi::check("clSetKernelArg", rc)
}

/// Enqueue a 1-D N-D range and finish the queue.
///
/// # Errors
/// Driver call failure.
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn enqueue_range_1d(
    symbols: &ExecSymbols,
    queue: &Queue,
    kernel: &Kernel,
    global: usize,
) -> Result<()> {
    let global_size: [usize; 1] = [global];
    // SAFETY: arrays valid for the call; no wait-list/event (null).
    let rc = unsafe {
        (symbols.enqueue_range)(
            queue.raw(),
            kernel.raw(),
            1,
            std::ptr::null(),
            global_size.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    crate::ffi::check("clEnqueueNDRangeKernel", rc)
}

/// Enqueue a 1-D N-D range returning its profiling event (Phase 12b
/// kernel timing; requires a profiling-enabled queue).
///
/// # Errors
/// Driver call failure.
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn enqueue_range_1d_event(
    symbols: &ExecSymbols,
    queue: &Queue,
    kernel: &Kernel,
    global: usize,
) -> Result<Event> {
    let global_size: [usize; 1] = [global];
    let mut event_raw = crate::ffi::MaybeUninit::<*mut c_void>::uninit();
    // SAFETY: arrays valid for the call; event out-pointer valid.
    let rc = unsafe {
        (symbols.enqueue_range)(
            queue.raw(),
            kernel.raw(),
            1,
            std::ptr::null(),
            global_size.as_ptr(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            event_raw.as_mut_ptr(),
        )
    };
    crate::ffi::check("clEnqueueNDRangeKernel", rc)?;
    // SAFETY: success guarantees the event was written.
    let raw = unsafe { event_raw.assume_init() };
    Ok(Event {
        handle: crate::ffi::valid_handle(raw, "event")?,
        release: symbols.release_event,
    })
}

/// Enqueue a launch and record kernel statistics (Phase 12b):
/// enqueue time always; device time via profiling event when the
/// session queue has profiling enabled.
///
/// # Errors
/// Driver call failure.
pub(crate) fn launch_recorded(
    session: &mut Session,
    program_index: usize,
    global: usize,
    label: &str,
    points: usize,
) -> Result<()> {
    let symbols = *session.symbols();
    let started = std::time::Instant::now();
    let event = {
        let kernel = session
            .program_at(program_index)
            .ok_or(Error::MalformedInfo("session program missing"))?
            .1;
        if session.profiling {
            Some(enqueue_range_1d_event(
                &symbols,
                session.queue(),
                kernel,
                global,
            )?)
        } else {
            enqueue_range_1d(&symbols, session.queue(), kernel, global)?;
            None
        }
    };
    let ns = started.elapsed().as_nanos();
    session.kernel_ns = session.kernel_ns.saturating_add(ns);
    session.launches = session.launches.saturating_add(1);
    session.record_kernel(label, points, ns, event);
    Ok(())
}

/// Device execution time (END-START ns) for a completed event, if the
/// driver recorded profiling timestamps.
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn event_device_ns(symbols: &ExecSymbols, event: &Event) -> Option<u128> {
    let mut start = crate::ffi::MaybeUninit::<u64>::uninit();
    let mut end = crate::ffi::MaybeUninit::<u64>::uninit();
    // SAFETY: out-pointers valid for 8-byte values.
    let rc_start = unsafe {
        (symbols.get_event_profiling_info)(
            event.handle.as_ptr(),
            crate::ffi::CL_PROFILING_COMMAND_START,
            std::mem::size_of::<u64>(),
            start.as_mut_ptr().cast::<c_void>(),
            std::ptr::null_mut(),
        )
    };
    if rc_start != crate::ffi::CL_SUCCESS {
        return None;
    }
    // SAFETY: success guarantees the value was written.
    let rc_end = unsafe {
        (symbols.get_event_profiling_info)(
            event.handle.as_ptr(),
            crate::ffi::CL_PROFILING_COMMAND_END,
            std::mem::size_of::<u64>(),
            end.as_mut_ptr().cast::<c_void>(),
            std::ptr::null_mut(),
        )
    };
    if rc_end != crate::ffi::CL_SUCCESS {
        return None;
    }
    // SAFETY: success guarantees the value was written.
    let (s, e) = unsafe { (start.assume_init(), end.assume_init()) };
    e.checked_sub(s).map(u128::from)
}

/// Blocking buffer write from host bytes.
///
/// # Errors
/// Driver call failure.
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn enqueue_write(
    symbols: &ExecSymbols,
    queue: &Queue,
    buffer: &Buffer,
    bytes: &[u8],
) -> Result<()> {
    // SAFETY: host bytes valid for their length; blocking read semantics.
    let rc = unsafe {
        (symbols.enqueue_write)(
            queue.raw(),
            buffer.raw(),
            crate::ffi::CL_TRUE,
            0,
            bytes.len(),
            bytes.as_ptr().cast_mut().cast::<c_void>(),
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    crate::ffi::check("clEnqueueWriteBuffer", rc)
}

/// Non-blocking buffer write from host bytes.
///
/// The caller must keep `bytes` alive until the write has completed
/// (the mono path retains staging bytes in the session until the
/// chain's blocking readback, which is queued after the write in the
/// in-order queue).
///
/// # Errors
/// Driver call failure.
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn enqueue_write_nb(
    symbols: &ExecSymbols,
    queue: &Queue,
    buffer: &Buffer,
    bytes: &[u8],
) -> Result<()> {
    // SAFETY: host bytes valid and retained by caller until completion.
    let rc = unsafe {
        (symbols.enqueue_write)(
            queue.raw(),
            buffer.raw(),
            crate::ffi::CL_FALSE,
            0,
            bytes.len(),
            bytes.as_ptr().cast_mut().cast::<c_void>(),
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    crate::ffi::check("clEnqueueWriteBuffer", rc)
}

/// Non-blocking buffer read into host bytes, returning the
/// completion event (Phase 13 event-based readbacks). The host
/// buffer must stay alive until the event completes.
///
/// # Errors
/// Driver call failure.
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn enqueue_read_nb(
    symbols: &ExecSymbols,
    queue: &Queue,
    buffer: &Buffer,
    out: &mut [u8],
) -> Result<Event> {
    if out.len() != buffer.len() {
        return Err(Error::SizeMismatch("read length vs buffer length"));
    }
    if out.is_empty() {
        return Err(Error::SizeMismatch("empty read"));
    }
    let mut event_raw = crate::ffi::MaybeUninit::<*mut c_void>::uninit();
    // SAFETY: out is a valid writable allocation of exactly the buffer
    // length; caller keeps it alive until event completion.
    let rc = unsafe {
        (symbols.enqueue_read)(
            queue.raw(),
            buffer.raw(),
            crate::ffi::CL_FALSE,
            0,
            out.len(),
            out.as_mut_ptr().cast::<c_void>(),
            0,
            std::ptr::null(),
            event_raw.as_mut_ptr(),
        )
    };
    crate::ffi::check("clEnqueueReadBuffer", rc)?;
    // SAFETY: success guarantees the event was written.
    let raw = unsafe { event_raw.assume_init() };
    Ok(Event {
        handle: crate::ffi::valid_handle(raw, "event")?,
        release: symbols.release_event,
    })
}

/// True when the event has completed (non-blocking status poll).
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn event_complete(symbols: &ExecSymbols, event: &Event) -> bool {
    let mut status = crate::ffi::MaybeUninit::<ClInt>::uninit();
    // SAFETY: out-pointer valid for a 4-byte value.
    let rc = unsafe {
        (symbols.get_event_info)(
            event.handle.as_ptr(),
            crate::ffi::CL_EVENT_COMMAND_EXECUTION_STATUS,
            std::mem::size_of::<ClInt>(),
            status.as_mut_ptr().cast::<c_void>(),
            std::ptr::null_mut(),
        )
    };
    if rc != crate::ffi::CL_SUCCESS {
        return false;
    }
    // SAFETY: success guarantees the value was written.
    let status_value = unsafe { status.assume_init() };
    status_value == crate::ffi::CL_COMPLETE
}

/// Blocking buffer read into host bytes (length must match the buffer).
///
/// # Errors
/// Driver call failure.
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn enqueue_read(
    symbols: &ExecSymbols,
    queue: &Queue,
    buffer: &Buffer,
    out: &mut [u8],
) -> Result<()> {
    if out.len() != buffer.len() {
        return Err(Error::SizeMismatch("read length vs buffer length"));
    }
    if out.is_empty() {
        return Err(Error::SizeMismatch("empty read"));
    }
    // SAFETY: out is a valid writable allocation of exactly the buffer length.
    let rc = unsafe {
        (symbols.enqueue_read)(
            queue.raw(),
            buffer.raw(),
            crate::ffi::CL_TRUE,
            0,
            out.len(),
            out.as_mut_ptr().cast::<c_void>(),
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    crate::ffi::check("clEnqueueReadBuffer", rc)
}

/// Blocking map of a buffer region (Phase 16.1-B copybench path).
///
/// # Errors
/// Driver call failure, or map entry points missing.
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn enqueue_map(
    symbols: &ExecSymbols,
    queue: &Queue,
    buffer: &Buffer,
    flags: u64,
) -> Result<*mut c_void> {
    let Some(map_fn) = symbols.enqueue_map_buffer else {
        return Err(Error::SymbolMissing("clEnqueueMapBuffer"));
    };
    let mut err = crate::ffi::MaybeUninit::<ClInt>::uninit();
    // SAFETY: buffer/queue owned; blocking map; full-buffer region.
    let raw = unsafe {
        map_fn(
            queue.raw(),
            buffer.raw(),
            crate::ffi::CL_TRUE,
            flags,
            0,
            buffer.len(),
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
            err.as_mut_ptr(),
        )
    };
    // SAFETY: success guarantees `err` was written.
    let code = unsafe { err.assume_init() };
    crate::ffi::check("clEnqueueMapBuffer", code)?;
    if raw.is_null() {
        return Err(Error::MalformedInfo("clEnqueueMapBuffer returned null"));
    }
    Ok(raw)
}

/// Unmap a previously mapped buffer region.
///
/// # Errors
/// Driver call failure, or unmap entry point missing.
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
pub fn enqueue_unmap(
    symbols: &ExecSymbols,
    queue: &Queue,
    buffer: &Buffer,
    mapped: *mut c_void,
) -> Result<()> {
    let Some(unmap_fn) = symbols.enqueue_unmap_mem_object else {
        return Err(Error::SymbolMissing("clEnqueueUnmapMemObject"));
    };
    // SAFETY: mapped pointer came from enqueue_map on this buffer/queue.
    let rc = unsafe {
        unmap_fn(
            queue.raw(),
            buffer.raw(),
            mapped,
            0,
            std::ptr::null(),
            std::ptr::null_mut(),
        )
    };
    crate::ffi::check("clEnqueueUnmapMemObject", rc)
}

/// Copy-mode benchmark (Phase 16.1-B): sync-timed GB/s for pageable
/// write/read vs `CL_MEM_ALLOC_HOST_PTR` mapped write/read, plus
/// single-volume (393,216 B) read latency for both modes.
///
/// # Errors
/// Driver call failure or missing map entry points.
#[expect(
    unsafe_code,
    clippy::cast_precision_loss,
    clippy::as_conversions,
    reason = "OpenCL FFI calls; bench byte counts fit f64 exactly at bench sizes"
)]
pub fn copy_bench_report(session: &mut Session) -> Result<String> {
    let size: usize = 16 * 1024 * 1024;
    let reps = 8u32;
    let pattern = vec![0xA5u8; size];
    let symbols = *session.symbols();
    // Pageable write/read.
    let buf_page = session.acquire_buffer(crate::ffi::CL_MEM_READ_WRITE, size, None)?;
    let mut host = vec![0u8; size];
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        enqueue_write(&symbols, session.queue(), &buf_page, &pattern)?;
    }
    let pageable_write_s = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        enqueue_read(&symbols, session.queue(), &buf_page, &mut host)?;
    }
    let pageable_read_s = t0.elapsed().as_secs_f64();
    session.release_buffer(crate::ffi::CL_MEM_READ_WRITE, buf_page);
    // Mapped (pinned) write/read on ALLOC_HOST_PTR memory.
    let buf_map = session.acquire_buffer(
        crate::ffi::CL_MEM_READ_WRITE | crate::ffi::CL_MEM_ALLOC_HOST_PTR,
        size,
        None,
    )?;
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        let mapped = enqueue_map(
            &symbols,
            session.queue(),
            &buf_map,
            crate::ffi::CL_MAP_WRITE,
        )?;
        // SAFETY: mapped region is `size` writable bytes for this buffer.
        unsafe {
            std::ptr::copy_nonoverlapping(pattern.as_ptr(), mapped.cast::<u8>(), size);
        }
        enqueue_unmap(&symbols, session.queue(), &buf_map, mapped)?;
    }
    let mapped_write_s = t0.elapsed().as_secs_f64();
    let t0 = std::time::Instant::now();
    let mut checksum: u64 = 0;
    for _ in 0..reps {
        let mapped = enqueue_map(&symbols, session.queue(), &buf_map, crate::ffi::CL_MAP_READ)?;
        // SAFETY: mapped region is `size` readable bytes for this buffer.
        unsafe {
            let slice = std::slice::from_raw_parts(mapped.cast::<u8>(), size);
            let first = slice.first().copied().unwrap_or(0);
            let last = slice.last().copied().unwrap_or(0);
            checksum = checksum
                .wrapping_add(u64::from(first))
                .wrapping_add(u64::from(last));
        }
        enqueue_unmap(&symbols, session.queue(), &buf_map, mapped)?;
    }
    let mapped_read_s = t0.elapsed().as_secs_f64();
    session.release_buffer(
        crate::ffi::CL_MEM_READ_WRITE | crate::ffi::CL_MEM_ALLOC_HOST_PTR,
        buf_map,
    );
    let gib = |secs: f64| -> f64 { (size as f64 * f64::from(reps)) / secs.max(1e-9) / 1e9 };
    let _ = checksum;
    Ok(format!(
        "copybench size_mb={} reps={reps} pageable_write_gbs={:.2} pageable_read_gbs={:.2} mapped_write_gbs={:.2} mapped_read_gbs={:.2}",
        size / (1024 * 1024),
        gib(pageable_write_s),
        gib(pageable_read_s),
        gib(mapped_write_s),
        gib(mapped_read_s),
    ))
}

fn capacity_u32(capacity: usize) -> Result<u32> {
    u32::try_from(capacity).map_err(|_| Error::SizeMismatch("count exceeds u32"))
}

macro_rules! release_in_drop {
    ($ty:ident) => {
        impl Drop for $ty {
            #[expect(unsafe_code, reason = "OpenCL FFI release in Drop; see module docs")]
            fn drop(&mut self) {
                // SAFETY: handle is owned and non-null; Drop runs once per value.
                let _ = unsafe { (self.release)(self.handle.as_ptr()) };
            }
        }
    };
}

release_in_drop!(Context);
release_in_drop!(Queue);
release_in_drop!(Kernel);
release_in_drop!(Program);
release_in_drop!(Buffer);
release_in_drop!(Event);

/// Resolve the execution symbol table for a loader.
///
/// # Errors
/// [`Error::SymbolMissing`] for a mandatory entry point.
pub(crate) fn resolve(loader: &Loader) -> Result<ExecSymbols> {
    let library = loader.library();
    Ok(ExecSymbols {
        create_context: load_copy(library, b"clCreateContext\0")?,
        release_context: load_copy(library, b"clReleaseContext\0")?,
        create_queue: load_copy(library, b"clCreateCommandQueue\0")?,
        create_queue_props: load_optional(library, b"clCreateCommandQueueWithProperties\0"),
        release_queue: load_copy(library, b"clReleaseCommandQueue\0")?,
        create_program: load_copy(library, b"clCreateProgramWithSource\0")?,
        build_program: load_copy(library, b"clBuildProgram\0")?,
        create_kernel: load_copy(library, b"clCreateKernel\0")?,
        set_kernel_arg: load_copy(library, b"clSetKernelArg\0")?,
        release_kernel: load_copy(library, b"clReleaseKernel\0")?,
        release_program: load_copy(library, b"clReleaseProgram\0")?,
        create_buffer: load_copy(library, b"clCreateBuffer\0")?,
        release_mem: load_copy(library, b"clReleaseMemObject\0")?,
        enqueue_range: load_copy(library, b"clEnqueueNDRangeKernel\0")?,
        enqueue_read: load_copy(library, b"clEnqueueReadBuffer\0")?,
        enqueue_map_buffer: load_optional(library, b"clEnqueueMapBuffer\0"),
        enqueue_unmap_mem_object: load_optional(library, b"clEnqueueUnmapMemObject\0"),
        enqueue_write: load_copy(library, b"clEnqueueWriteBuffer\0")?,
        finish: load_copy(library, b"clFinish\0")?,
        get_kernel_info: load_copy(library, b"clGetKernelWorkGroupInfo\0")?,
        get_program_info: load_copy(library, b"clGetProgramBuildInfo\0")?,
        create_program_binary: load_copy(library, b"clCreateProgramWithBinary\0")?,
        program_info: load_copy(library, b"clGetProgramInfo\0")?,
        get_event_profiling_info: load_copy(library, b"clGetEventProfilingInfo\0")?,
        release_event: load_copy(library, b"clReleaseEvent\0")?,
        get_event_info: load_copy(library, b"clGetEventInfo\0")?,
        get_device_info: load_copy(library, b"clGetDeviceInfo\0")?,
        get_platform_info: load_optional(library, b"clGetPlatformInfo\0"),
    })
}

/// Copy one symbol out of the library (see `ffi::load_symbol` pattern).
#[expect(unsafe_code, reason = "FFI symbol resolution; see Loader ownership")]
fn load_copy<T: Copy>(library: &libloading::Library, name: &[u8]) -> Result<T> {
    // SAFETY: `name` is a NUL-terminated static byte string at every call site.
    let symbol =
        unsafe { library.get::<T>(name) }.map_err(|_| Error::SymbolMissing(symbol_label(name)))?;
    Ok(*symbol)
}

#[expect(unsafe_code, reason = "FFI symbol resolution; see Loader ownership")]
fn load_optional<T: Copy>(library: &libloading::Library, name: &[u8]) -> Option<T> {
    // SAFETY: `name` is a NUL-terminated static byte string at the call site.
    unsafe { library.get::<T>(name).ok().map(|s| *s) }
}

const fn symbol_label(name: &[u8]) -> &'static str {
    match name {
        b"clCreateContext\0" => "clCreateContext",
        b"clReleaseContext\0" => "clReleaseContext",
        b"clCreateCommandQueue\0" => "clCreateCommandQueue",
        b"clCreateCommandQueueWithProperties\0" => "clCreateCommandQueueWithProperties",
        b"clReleaseCommandQueue\0" => "clReleaseCommandQueue",
        b"clCreateProgramWithSource\0" => "clCreateProgramWithSource",
        b"clBuildProgram\0" => "clBuildProgram",
        b"clCreateKernel\0" => "clCreateKernel",
        b"clSetKernelArg\0" => "clSetKernelArg",
        b"clReleaseKernel\0" => "clReleaseKernel",
        b"clReleaseProgram\0" => "clReleaseProgram",
        b"clCreateBuffer\0" => "clCreateBuffer",
        b"clReleaseMemObject\0" => "clReleaseMemObject",
        b"clEnqueueNDRangeKernel\0" => "clEnqueueNDRangeKernel",
        b"clEnqueueReadBuffer\0" => "clEnqueueReadBuffer",
        b"clEnqueueWriteBuffer\0" => "clEnqueueWriteBuffer",
        b"clFinish\0" => "clFinish",
        b"clGetKernelWorkGroupInfo\0" => "clGetKernelWorkGroupInfo",
        b"clGetProgramBuildInfo\0" => "clGetProgramBuildInfo",
        _ => "<unknown>",
    }
}

/// A device session: context + queue + program cache + buffer pool.
///
/// Owned by the dispatcher thread (Phase 5); all `OpenCL` calls go through
/// here so kernels, queues and programs are never touched concurrently.
type ProgramKey = (u64, String, String);

/// Cache key for prepared mono graphs: (dump identity, root, leaf map).
pub(crate) type PreparedMonoKey = (usize, usize, Vec<(usize, usize)>);

/// Prepared-graph cache (Phase 11.3): avoids re-emitting kernel source
/// per segmented request.
type PreparedMonoCache =
    std::collections::HashMap<PreparedMonoKey, std::sync::Arc<crate::graph::PreparedGraph>>;

#[expect(
    clippy::struct_excessive_bools,
    reason = "fault-injection flags + profiling + cache state are session-lifetime scalars"
)]
pub struct Session {
    // Drop order is declaration order: programs and buffers must be
    // released before the queue and context they belong to.
    programs: Vec<(ProgramKey, (Program, Kernel))>,
    /// Prepared mono graphs by (dump ptr, root, leaf map) — avoids
    /// re-emitting kernel source per request (Phase 11.3).
    pub prepared_mono: PreparedMonoCache,
    /// Cached permutation-table buffers by prepared-graph key (Phase 11.3):
    /// uploaded once per session instead of per segment, so segment
    /// chaining needs no blocking write between kernels.
    pub perms_mono: std::collections::HashMap<PreparedMonoKey, Buffer>,
    /// Prepared mono graph -> (program index, build options): avoids
    /// re-hashing kernel source per segment (Phase 11.3).
    pub program_mono: std::collections::HashMap<PreparedMonoKey, (usize, String)>,
    /// Prepared batched graphs (Phase 14.1) by mono cache key.
    pub prepared_batched:
        std::collections::HashMap<PreparedMonoKey, std::sync::Arc<crate::graph::PreparedGraph>>,
    /// Batched graph -> (program index, build options).
    pub program_batched: std::collections::HashMap<PreparedMonoKey, (usize, String)>,
    /// Host staging bytes for non-blocking writes, kept alive until a
    /// blocking readback queued after them completes (Phase 11.3).
    pub staging: Vec<Vec<u8>>,
    /// Kernel launches issued (diagnostics; Phase 11.2 breakdown).
    pub launches: u64,
    buffers: Vec<(u64, Buffer)>,
    queue: Queue,
    context: Context,
    symbols: ExecSymbols,
    device_raw: *mut c_void,
    /// Diagnostics: buffers created vs pooled (leak investigation).
    pub created_buffers: usize,
    /// Program-binary cache loads served from disk.
    pub cache_load_hits: u64,
    /// Program builds from source (cache miss or corrupt rebuild).
    pub cache_builds: u64,
    /// Corrupt cache entries detected and rebuilt.
    pub cache_corrupt: u64,
    /// Crash-sentinel file for this device session (Phase 17 B2).
    pub lane_sentinel: Option<std::path::PathBuf>,
    /// True when a stale sentinel was found at open (unclean exit).
    pub lane_stale_sentinel: bool,
    /// Accumulated host fill-mirror time (nanoseconds).
    pub fill_ns: u128,
    /// Accumulated kernel enqueue+finish time (nanoseconds).
    pub kernel_ns: u128,
    pub pool_hits: usize,
    /// Fault-injection flags for tests (consumed on use).
    pub fault_bad_source: bool,
    /// Fault-injection: sleep this long on the next eval.
    pub fault_sleep: Option<std::time::Duration>,
    /// Fault-injection: next buffer acquire requests an absurd size.
    pub fault_alloc_huge: bool,
    /// Fault-injection: panic on next segmented/leaves entry.
    pub fault_panic: bool,
    /// Host fill instead of device fill (`WGOCL_FILL_MODE=host`).
    pub fill_host: bool,
    /// Kernel fission at Cache boundaries (`WGOCL_FISSION=0` disables;
    /// Phase 16.1-C: fused `eval_root` spills ~`2990` VGPRs).
    pub fission_cache: bool,
    /// Queue was created with profiling enabled (kernel event timing).
    pub profiling: bool,
    /// Completed-event profiling awaiting drain (label, event).
    pub pending_events: Vec<(String, Event)>,
    /// Per-kernel statistics by label (Phase 12b observability).
    pub kernel_stats: std::collections::HashMap<String, KernelStat>,
    /// Accumulated host→device + device→host transfer time (ns).
    pub transfer_ns: u128,
    /// Accumulated transferred bytes.
    pub transfer_bytes: u128,
    /// Device cache key component (name|driver version).
    pub device_key: String,
    /// On-disk program-binary cache directory, if enabled.
    pub program_cache_dir: Option<std::path::PathBuf>,
    /// In-memory authorization supplied by an isolated probe provider.
    pub program_cache_load_authorized: bool,
    /// Binary-cache validation state (see `validate_binary_cache`).
    pub cache_state: CacheState,
}

/// Binary-cache trust state (Phase 12b).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CacheState {
    /// Not yet validated this session.
    #[default]
    Unvalidated,
    /// Leaves known-answer probe passed; cached binaries trusted.
    Valid,
    /// Validation failed; cache ignored for this session.
    Invalid,
}

/// Per-kernel accumulated statistics (Phase 12b).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KernelStat {
    /// Launches recorded.
    pub launches: u64,
    /// Points processed.
    pub points: u64,
    /// Host enqueue time (ns).
    pub enqueue_ns: u128,
    /// Device execution time from profiling events (ns; 0 unless
    /// profiling events were drained).
    pub device_ns: u128,
}

/// Program-binary cache directory (Phase 12b): `$WGOCL_PROGRAM_CACHE`
/// if set (empty disables), else `~/.cache/worldgen-ocl/programs`.
pub(crate) fn program_cache_dir() -> Option<std::path::PathBuf> {
    if let Ok(dir) = std::env::var("WGOCL_PROGRAM_CACHE") {
        if dir.is_empty() {
            None
        } else {
            Some(std::path::PathBuf::from(dir))
        }
    } else {
        std::env::var_os("HOME")
            .map(|home| std::path::PathBuf::from(home).join(".cache/worldgen-ocl/programs"))
    }
}

/// Kernel source from `$WGOCL_KERNEL_DIR/<name>` when set (dev-mode
/// iteration without a cargo rebuild, Phase 15.0.2); falls back to
/// the embedded source.
#[must_use]
pub(crate) fn kernel_file_source(name: &str, embedded: &str) -> String {
    if let Ok(dir) = std::env::var("WGOCL_KERNEL_DIR") {
        let path = std::path::Path::new(&dir).join(name);
        if let Ok(text) = std::fs::read_to_string(&path) {
            return text;
        }
    }
    embedded.to_string()
}

/// Loading cached binaries requires both process authorization and
/// `WGOCL_PROGRAM_CACHE_LOAD=1`. The game path stays unauthorized:
/// AMD's `clCreateProgramWithBinary` crashed in-process even after a
/// successful isolated child check. Export/store still happens.
#[expect(
    dead_code,
    reason = "superseded by Session::cache_load_allowed (Phase 17 B2)"
)]
fn cache_load_enabled() -> bool {
    std::env::var("WGOCL_PROGRAM_CACHE_LOAD").is_ok_and(|v| v == "1")
}

/// True when the device is a CPU device. The binary cache is
/// disabled there: CPU JIT compiles are fast, and `PoCL`'s binary
/// export crashes in-process (observed SIGSEGV in
/// `clGetProgramInfo`).
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
fn device_is_cpu(symbols: &ExecSymbols, device: *mut c_void) -> bool {
    let mut ty = crate::ffi::MaybeUninit::<u64>::uninit();
    // SAFETY: out-pointer valid for an 8-byte value.
    let rc = unsafe {
        (symbols.get_device_info)(
            device,
            crate::ffi::CL_DEVICE_TYPE,
            std::mem::size_of::<u64>(),
            ty.as_mut_ptr().cast::<c_void>(),
            std::ptr::null_mut(),
        )
    };
    if rc != crate::ffi::CL_SUCCESS {
        return false;
    }
    // SAFETY: success guarantees the value was written.
    let ty = unsafe { ty.assume_init() };
    ty & crate::ffi::CL_DEVICE_TYPE_CPU != 0
}

/// Device identity for cache keys: `NAME|DRIVER_VERSION` (empty
/// components on query failure — cache keys stay conservative).
#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
fn device_cache_key(symbols: &ExecSymbols, device: *mut c_void) -> String {
    fn query_device(symbols: &ExecSymbols, device: *mut c_void, param: u32) -> String {
        let mut size = crate::ffi::MaybeUninit::<usize>::uninit();
        // SAFETY: size-query form with null value buffer.
        let rc = unsafe {
            (symbols.get_device_info)(device, param, 0, std::ptr::null_mut(), size.as_mut_ptr())
        };
        if rc != crate::ffi::CL_SUCCESS {
            return String::new();
        }
        // SAFETY: success guarantees `size` was written.
        let size = unsafe { size.assume_init() };
        if size == 0 {
            return String::new();
        }
        let mut buffer = vec![0u8; size];
        // SAFETY: buffer valid for `size` bytes.
        let rc = unsafe {
            (symbols.get_device_info)(
                device,
                param,
                buffer.len(),
                buffer.as_mut_ptr().cast::<c_void>(),
                std::ptr::null_mut(),
            )
        };
        if rc != crate::ffi::CL_SUCCESS {
            return String::new();
        }
        let text = String::from_utf8_lossy(&buffer);
        text.trim_end_matches('\0').to_string()
    }
    let name = query_device(symbols, device, crate::ffi::CL_DEVICE_NAME);
    let driver = query_device(symbols, device, crate::ffi::CL_DEVICE_DRIVER_VERSION);
    let vendor = query_device(symbols, device, crate::ffi::CL_DEVICE_VENDOR);
    let dev_ver = query_device(symbols, device, crate::ffi::CL_DEVICE_VERSION);
    // Platform name/version via CL_DEVICE_PLATFORM handle query.
    let (plat_name, plat_ver) = query_platform(symbols, device);
    format!(
        "{name}|{driver}|{vendor}|{dev_ver}|{plat_name}|{plat_ver}|{}",
        env!("CARGO_PKG_VERSION")
    )
}

#[expect(unsafe_code, reason = "OpenCL FFI calls; see ffi module contracts")]
fn query_platform(symbols: &ExecSymbols, device: *mut c_void) -> (String, String) {
    let Some(get_platform_info) = symbols.get_platform_info else {
        return (String::new(), String::new());
    };
    let mut size = crate::ffi::MaybeUninit::<usize>::uninit();
    // SAFETY: size-query form with null value buffer.
    let rc = unsafe {
        (symbols.get_device_info)(
            device,
            crate::ffi::CL_DEVICE_PLATFORM,
            0,
            std::ptr::null_mut(),
            size.as_mut_ptr(),
        )
    };
    if rc != crate::ffi::CL_SUCCESS {
        return (String::new(), String::new());
    }
    // SAFETY: success guarantees `size` was written.
    let size = unsafe { size.assume_init() };
    let mut handle = crate::ffi::MaybeUninit::<*mut c_void>::uninit();
    // SAFETY: buffer valid for a platform handle.
    let rc = unsafe {
        (symbols.get_device_info)(
            device,
            crate::ffi::CL_DEVICE_PLATFORM,
            std::mem::size_of::<*mut c_void>(),
            handle.as_mut_ptr().cast::<c_void>(),
            std::ptr::null_mut(),
        )
    };
    let _ = size;
    if rc != crate::ffi::CL_SUCCESS {
        return (String::new(), String::new());
    }
    // SAFETY: success guarantees the handle was written.
    let platform = unsafe { handle.assume_init() };
    let query = |param: u32| -> String {
        let mut sz = crate::ffi::MaybeUninit::<usize>::uninit();
        // SAFETY: size-query form with null value buffer.
        let rc =
            unsafe { get_platform_info(platform, param, 0, std::ptr::null_mut(), sz.as_mut_ptr()) };
        if rc != crate::ffi::CL_SUCCESS {
            return String::new();
        }
        // SAFETY: success guarantees `sz` was written.
        let sz = unsafe { sz.assume_init() };
        if sz == 0 {
            return String::new();
        }
        let mut buffer = vec![0u8; sz];
        // SAFETY: buffer valid for `sz` bytes.
        let rc = unsafe {
            get_platform_info(
                platform,
                param,
                buffer.len(),
                buffer.as_mut_ptr().cast::<c_void>(),
                std::ptr::null_mut(),
            )
        };
        if rc != crate::ffi::CL_SUCCESS {
            return String::new();
        }
        String::from_utf8_lossy(&buffer)
            .trim_end_matches('\0')
            .to_string()
    };
    (
        query(crate::ffi::CL_PLATFORM_NAME),
        query(crate::ffi::CL_PLATFORM_VERSION),
    )
}

impl Session {
    /// Open a session on one device (profiling queue when requested).
    ///
    /// # Errors
    /// Symbol resolution or driver creation failure.
    pub fn open(
        loader: &crate::ffi::Loader,
        device_raw: *mut c_void,
        profiling: bool,
    ) -> Result<Self> {
        let symbols = resolve(loader)?;
        let context = Context::create(&symbols, device_raw)?;
        let queue = Queue::create(&symbols, &context, device_raw, profiling)?;
        let profiling = queue.profiling;
        let device_key = device_cache_key(&symbols, device_raw);
        let program_cache_dir = if device_is_cpu(&symbols, device_raw) {
            None
        } else {
            program_cache_dir()
        };
        if let Some(dir) = program_cache_dir.as_ref() {
            prune_cache_dir(dir);
        }
        let (lane_sentinel, lane_stale_sentinel) = match program_cache_dir.as_ref() {
            Some(dir) => sentinel_claim(dir, &device_key),
            None => (None, false),
        };
        Ok(Self {
            symbols,
            context,
            queue,
            device_raw,
            programs: Vec::new(),
            prepared_mono: std::collections::HashMap::new(),
            perms_mono: std::collections::HashMap::new(),
            program_mono: std::collections::HashMap::new(),
            prepared_batched: std::collections::HashMap::new(),
            program_batched: std::collections::HashMap::new(),
            staging: Vec::new(),
            launches: 0,
            buffers: Vec::new(),
            created_buffers: 0,
            cache_load_hits: 0,
            cache_builds: 0,
            cache_corrupt: 0,
            lane_sentinel,
            lane_stale_sentinel,
            fill_ns: 0,
            kernel_ns: 0,
            pool_hits: 0,
            fault_bad_source: false,
            fault_sleep: None,
            fault_alloc_huge: false,
            fault_panic: false,
            fill_host: std::env::var("WGOCL_FILL_MODE").is_ok_and(|v| v == "host"),
            fission_cache: std::env::var("WGOCL_FISSION").is_ok_and(|v| v == "1"),
            profiling,
            pending_events: Vec::new(),
            kernel_stats: std::collections::HashMap::new(),
            transfer_ns: 0,
            transfer_bytes: 0,
            device_key,
            program_cache_dir,
            program_cache_load_authorized: false,
            cache_state: CacheState::Unvalidated,
        })
    }

    pub(crate) fn symbols(&self) -> &ExecSymbols {
        &self.symbols
    }

    pub(crate) fn device_raw(&self) -> *mut c_void {
        self.device_raw
    }

    pub(crate) fn queue(&self) -> &Queue {
        &self.queue
    }

    /// Record one kernel launch (Phase 12b observability).
    pub fn record_kernel(
        &mut self,
        label: &str,
        points: usize,
        enqueue_ns: u128,
        event: Option<Event>,
    ) {
        let stat = self.kernel_stats.entry(label.to_string()).or_default();
        stat.launches = stat.launches.saturating_add(1);
        stat.points = stat
            .points
            .saturating_add(u64::try_from(points).unwrap_or(u64::MAX));
        stat.enqueue_ns = stat.enqueue_ns.saturating_add(enqueue_ns);
        if let Some(event) = event {
            self.pending_events.push((label.to_string(), event));
        }
    }

    /// Fold completed profiling events into per-kernel device times.
    /// Call only when queued work is known complete (after a blocking
    /// read/finish).
    pub fn drain_profiling_events(&mut self) {
        if self.pending_events.is_empty() {
            return;
        }
        let items = std::mem::take(&mut self.pending_events);
        for (label, event) in items {
            if let Some(ns) = event_device_ns(&self.symbols, &event) {
                let stat = self.kernel_stats.entry(label).or_default();
                stat.device_ns = stat.device_ns.saturating_add(ns);
            }
        }
    }

    /// Cache loading requires both explicit opt-in and in-memory
    /// authorization from an isolated probe provider. The game adapter
    /// keeps authorization false even after child validation because a
    /// later in-process driver load still crashed.
    fn cache_load_allowed(&self) -> bool {
        cache_load_allowed(
            self.program_cache_load_authorized,
            std::env::var("WGOCL_PROGRAM_CACHE_LOAD").ok().as_deref(),
        )
    }

    /// Cache file + key for one program build, if caching is enabled.
    /// Key = SHA-256(source-hash \0 options \0 kernel \0 device-key)
    /// (Phase 16.2: device key carries driver/platform/CL versions and
    /// crate version; any change recompiles automatically).
    fn cache_path_for(
        &self,
        source_hash: u64,
        options: &str,
        kernel_name: &str,
    ) -> Option<(std::path::PathBuf, String)> {
        let dir = self.program_cache_dir.as_ref()?;
        let material = format!(
            "{source_hash:016x}\0{options}\0{kernel_name}\0{}",
            self.device_key
        );
        let key = sha256_hex(material.as_bytes());
        Some((dir.join(format!("{key}.bin")), key))
    }

    /// Validate the binary cache by re-running a leaves known-answer
    /// eval from source (plan §8: never trust a cached binary blind).
    /// Runs at most once per session; sets `cache_state`.
    fn validate_binary_cache(&mut self, options: &str) -> bool {
        if self.cache_state != CacheState::Unvalidated {
            return self.cache_state == CacheState::Valid;
        }
        // Mark running first: the validation eval itself goes through
        // program_index, which must not re-enter validation.
        self.cache_state = CacheState::Invalid;
        let mut perm = [0u8; 256];
        for (i, slot) in perm.iter_mut().enumerate() {
            *slot = u8::try_from(i).unwrap_or(0);
        }
        let octaves = vec![crate::leaves::OctaveParams {
            offsets: [1.5, -2.25, 3.75],
            perm,
            freq: 1.0,
            amp: 1.0,
            smear: None,
        }];
        let points: Vec<[f64; 3]> = vec![
            [0.5, 1.5, 2.5],
            [10.25, -3.5, 7.75],
            [-100.0, 42.0, 0.0],
            [1000.0, -64.0, 999.0],
        ];
        let Ok(values) =
            crate::leaves::eval_stack_session(self, &points, 1.0, 1.0, &octaves, options)
        else {
            return false;
        };
        let reduced: Vec<_> = points
            .iter()
            .flat_map(|raw| {
                octaves
                    .iter()
                    .map(move |oct| crate::leaves::reduce_point(*raw, 1.0, 1.0, oct))
            })
            .collect();
        let Ok(want) = crate::leaves::eval_reference(&reduced, &octaves) else {
            return false;
        };
        let ok = values.len() == want.len()
            && values
                .iter()
                .zip(want.iter())
                .all(|(got, want)| got.to_bits() == want.to_bits());
        if ok {
            self.cache_state = CacheState::Valid;
        }
        ok
    }

    /// Index of a cached (program, kernel) pair, building on first use.
    ///
    /// # Errors
    /// Build failure (including injected bad-source faults).
    pub fn program_index(
        &mut self,
        source: &str,
        options: &str,
        kernel_name: &str,
    ) -> Result<usize> {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for byte in source.bytes() {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let key = (hash, options.to_string(), kernel_name.to_string());
        if let Some(pos) = self.programs.iter().position(|(k, _)| *k == key) {
            return Ok(pos);
        }
        let fault = self.fault_bad_source;
        if fault {
            self.fault_bad_source = false;
        }
        // Disk binary cache (Phase 12b): trusted only after the
        // leaves known-answer validation passes for this session.
        let mut program: Option<Program> = None;
        let mut cache_key_hex = String::new();
        let mut cache_file: Option<std::path::PathBuf> = None;
        if !fault {
            if let Some((path, key_hex)) = self.cache_path_for(hash, options, kernel_name) {
                cache_key_hex = key_hex;
                if path.exists() {
                    if self.cache_state == CacheState::Unvalidated {
                        self.validate_binary_cache(options);
                    }
                    if self.cache_state == CacheState::Valid && self.cache_load_allowed() {
                        if let Ok(bytes) = std::fs::read(&path) {
                            match strip_cache_header(&bytes, &cache_key_hex) {
                                Some(binary) => {
                                    if let Ok(built) = Program::build_from_binary(
                                        &self.symbols,
                                        &self.context,
                                        self.device_raw,
                                        &binary,
                                        options,
                                    ) {
                                        self.cache_load_hits =
                                            self.cache_load_hits.saturating_add(1);
                                        program = Some(built);
                                    }
                                }
                                None => {
                                    self.cache_corrupt = self.cache_corrupt.saturating_add(1);
                                }
                            }
                        }
                    }
                }
                cache_file = Some(path);
            }
        }
        let program = if let Some(built) = program {
            built
        } else {
            let build_source = if fault {
                format!("{source}\nthis_is_not_opencl_c(;")
            } else {
                source.to_string()
            };
            let built = Program::build(
                &self.symbols,
                &self.context,
                self.device_raw,
                &[build_source],
                options,
            )?;
            self.cache_builds = self.cache_builds.saturating_add(1);
            if !fault {
                if let (Some(path), key_hex) = (&cache_file, &cache_key_hex) {
                    if let Ok(binary) = built.binaries(&self.symbols) {
                        if let Some(parent) = path.parent() {
                            drop(std::fs::create_dir_all(parent));
                        }
                        let mut blob = cache_header(key_hex);
                        blob.extend_from_slice(&binary);
                        publish_cache_file(path, &blob);
                    }
                }
            }
            built
        };
        let kernel = Kernel::create(&self.symbols, &program, kernel_name)?;
        self.programs.push((key, (program, kernel)));
        self.programs
            .len()
            .checked_sub(1)
            .ok_or(Error::MalformedInfo("program cache empty"))
    }

    pub(crate) fn program_at(&self, index: usize) -> Option<(&Program, &Kernel)> {
        self.programs.get(index).map(|(_, pair)| (&pair.0, &pair.1))
    }

    /// Open a session from pre-resolved symbols (one-shot compatibility).
    ///
    /// # Errors
    /// Driver creation failure.
    pub(crate) fn open_with_symbols(
        symbols: ExecSymbols,
        device_raw: *mut c_void,
        profiling: bool,
    ) -> Result<Self> {
        let context = Context::create(&symbols, device_raw)?;
        let queue = Queue::create(&symbols, &context, device_raw, profiling)?;
        let profiling = queue.profiling;
        let device_key = device_cache_key(&symbols, device_raw);
        let program_cache_dir = if device_is_cpu(&symbols, device_raw) {
            None
        } else {
            program_cache_dir()
        };
        if let Some(dir) = program_cache_dir.as_ref() {
            prune_cache_dir(dir);
        }
        let (lane_sentinel, lane_stale_sentinel) = match program_cache_dir.as_ref() {
            Some(dir) => sentinel_claim(dir, &device_key),
            None => (None, false),
        };
        Ok(Self {
            programs: Vec::new(),
            prepared_mono: std::collections::HashMap::new(),
            perms_mono: std::collections::HashMap::new(),
            program_mono: std::collections::HashMap::new(),
            prepared_batched: std::collections::HashMap::new(),
            program_batched: std::collections::HashMap::new(),
            staging: Vec::new(),
            launches: 0,
            buffers: Vec::new(),
            queue,
            context,
            symbols,
            device_raw,
            created_buffers: 0,
            cache_load_hits: 0,
            cache_builds: 0,
            cache_corrupt: 0,
            lane_sentinel,
            lane_stale_sentinel,
            fill_ns: 0,
            kernel_ns: 0,
            pool_hits: 0,
            fault_bad_source: false,
            fault_sleep: None,
            fault_alloc_huge: false,
            fault_panic: false,
            fill_host: std::env::var("WGOCL_FILL_MODE").is_ok_and(|v| v == "host"),
            fission_cache: std::env::var("WGOCL_FISSION").is_ok_and(|v| v == "1"),
            profiling,
            pending_events: Vec::new(),
            kernel_stats: std::collections::HashMap::new(),
            transfer_ns: 0,
            transfer_bytes: 0,
            device_key,
            program_cache_dir,
            program_cache_load_authorized: false,
            cache_state: CacheState::Unvalidated,
        })
    }

    /// Acquire a buffer from the pool (exact length+flags) or create one.
    ///
    /// # Errors
    /// Driver allocation failure.
    pub fn acquire_buffer(
        &mut self,
        flags: u64,
        len: usize,
        host: Option<&[u8]>,
    ) -> Result<Buffer> {
        if self.fault_alloc_huge {
            self.fault_alloc_huge = false;
            // Deliberately absurd allocation (fault injection §9 case 5).
            let huge = usize::MAX / 2;
            return Buffer::create(&self.symbols, &self.context, flags, huge, None);
        }
        if host.is_none() {
            if let Some(pos) = self
                .buffers
                .iter()
                .position(|(f, b)| *f == flags && b.len() == len)
            {
                let (_, buffer) = self.buffers.remove(pos);
                self.pool_hits = self.pool_hits.saturating_add(1);
                return Ok(buffer);
            }
        }
        self.created_buffers = self.created_buffers.saturating_add(1);
        Buffer::create(&self.symbols, &self.context, flags, len, host)
    }

    /// Return a buffer to the pool (capped; excess buffers are freed).
    pub fn release_buffer(&mut self, flags: u64, buffer: Buffer) {
        if self.buffers.len() < 256 {
            self.buffers.push((flags, buffer));
        }
    }

    /// Blocking pooled-buffer write from host bytes.
    ///
    /// # Errors
    /// Driver call failure.
    pub fn enqueue_write_pooled(&mut self, buffer: &mut Buffer, bytes: &[u8]) -> Result<()> {
        let started = std::time::Instant::now();
        let result = enqueue_write(&self.symbols, &self.queue, buffer, bytes);
        self.transfer_ns = self
            .transfer_ns
            .saturating_add(started.elapsed().as_nanos());
        self.transfer_bytes = self
            .transfer_bytes
            .saturating_add(u128::try_from(bytes.len()).unwrap_or(u128::MAX));
        result
    }

    /// Non-blocking pooled-buffer write from host bytes. Caller retains
    /// `bytes` until completion (see [`enqueue_write_nb`]).
    ///
    /// # Errors
    /// Driver call failure.
    pub fn enqueue_write_pooled_nb(&mut self, buffer: &Buffer, bytes: &[u8]) -> Result<()> {
        let started = std::time::Instant::now();
        let result = enqueue_write_nb(&self.symbols, &self.queue, buffer, bytes);
        self.transfer_ns = self
            .transfer_ns
            .saturating_add(started.elapsed().as_nanos());
        self.transfer_bytes = self
            .transfer_bytes
            .saturating_add(u128::try_from(bytes.len()).unwrap_or(u128::MAX));
        result
    }

    /// Finish the queue (blocking), then fold profiling events.
    ///
    /// # Errors
    /// Driver failure.
    pub fn finish(&mut self) -> Result<()> {
        let result = self.queue.finish(&self.symbols);
        if result.is_ok() {
            self.drain_profiling_events();
        }
        result
    }

    #[expect(
        clippy::panic,
        reason = "deliberate fault-injection panic for dispatcher containment tests (Fault::Panic)"
    )]
    pub(crate) fn check_panic_fault(&mut self) {
        if self.fault_panic {
            self.fault_panic = false;
            panic!("injected dispatcher panic (Fault::Panic)");
        }
    }

    /// Take (and clear) a pending sleep fault.
    pub fn take_fault_sleep(&mut self) -> Option<std::time::Duration> {
        self.fault_sleep.take()
    }
}

fn cache_load_allowed(child_validated: bool, env: Option<&str>) -> bool {
    child_validated && env == Some("1")
}

// ---------------------------------------------------------------------------
// Program-binary cache hardening + verdict cache (Phase 16.2).

const CACHE_HEADER_MAGIC: &str = "WGOCLBIN1\n";
const CACHE_MAX_BYTES: u64 = 512 * 1024 * 1024;
const CACHE_MAX_AGE_SECS: u64 = 30 * 24 * 3600;

/// SHA-256 (FIPS 180-4) hex digest. Pure-Rust, no new dependency.
#[expect(
    clippy::unreadable_literal,
    clippy::many_single_char_names,
    clippy::as_conversions,
    clippy::needless_range_loop,
    clippy::arithmetic_side_effects,
    clippy::indexing_slicing,
    reason = "FIPS 180-4 round constants/state; indices bounded by construction (64-byte chunks)"
)]
#[must_use]
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut msg: Vec<u8> = data.to_vec();
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for chunk in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let at = i * 4;
            w[i] = u32::from_be_bytes([chunk[at], chunk[at + 1], chunk[at + 2], chunk[at + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) =
            (h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7]);
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = String::with_capacity(64);
    for word in h {
        for shift in [28u32, 24, 20, 16, 12, 8, 4, 0] {
            let nibble = usize::try_from((word >> shift) & 0xf).unwrap_or(0);
            out.push(char::from(HEX[nibble]));
        }
    }
    out
}

/// Whether a process id is alive. Linux reads /proc; elsewhere
/// assume alive (never disable the lane on a platform we cannot check).
fn pid_alive(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        std::path::Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pid;
        true
    }
}

/// Claim the crash sentinel for this process (Phase 17 B2).
/// Returns (path, stale): stale only when the previous owner's PID
/// is dead (same-process concurrent sessions and live peers are
/// not stale).
fn sentinel_claim(dir: &std::path::Path, device_key: &str) -> (Option<std::path::PathBuf>, bool) {
    let path = sentinel_path(dir, device_key);
    let my_pid = std::process::id();
    let mut stale = false;
    if let Ok(text) = std::fs::read_to_string(&path) {
        let prev_pid: Option<u32> = text
            .trim()
            .strip_prefix("pid=")
            .and_then(|v| v.parse().ok());
        stale = match prev_pid {
            Some(pid) if pid != my_pid => !pid_alive(pid),
            Some(_) => false,
            None => true,
        };
    }
    if !stale {
        drop(std::fs::write(&path, format!("pid={my_pid}\n")));
    }
    (Some(path), stale)
}

/// Remove crash sentinels whose owner PID is dead (Phase 17 B2 child
/// probe entry): a stale sentinel from a killed run must not poison
/// first-contact validation — the parent game session still applies
/// its own stale check on open.
pub fn clear_stale_sentinels(dir: &std::path::Path) {
    let my_pid = std::process::id();
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = path.file_name().map(|n| n.to_string_lossy().to_string());
        let Some(name) = name else { continue };
        if !name.starts_with("lane-active-") || !name.ends_with(".sentinel") {
            continue;
        }
        let dead = std::fs::read_to_string(&path).map_or(true, |text| {
            match text
                .trim()
                .strip_prefix("pid=")
                .and_then(|v| v.parse::<u32>().ok())
            {
                Some(pid) => pid != my_pid && !pid_alive(pid),
                None => true,
            }
        });
        if dead {
            drop(std::fs::remove_file(&path));
        }
    }
}

fn sentinel_path(dir: &std::path::Path, device_key: &str) -> std::path::PathBuf {
    let digest = sha256_hex(device_key.as_bytes());
    let short: String = digest.chars().take(16).collect();
    dir.join(format!("lane-active-{short}.sentinel"))
}

impl Drop for Session {
    fn drop(&mut self) {
        if let Some(path) = &self.lane_sentinel {
            let mine = std::fs::read_to_string(path)
                .is_ok_and(|text| text.trim() == format!("pid={}", std::process::id()));
            if mine {
                drop(std::fs::remove_file(path));
            }
        }
    }
}

fn cache_header(key_hex: &str) -> Vec<u8> {
    format!("{CACHE_HEADER_MAGIC}{key_hex}\n").into_bytes()
}

/// Validate cache blob header against the expected key; returns the
/// binary payload. `None` = corrupt/stale (caller rebuilds).
fn strip_cache_header(bytes: &[u8], key_hex: &str) -> Option<Vec<u8>> {
    let header = cache_header(key_hex);
    if bytes.len() <= header.len() {
        return None;
    }
    if bytes.get(..header.len()) != Some(header.as_slice()) {
        return None;
    }
    let payload = bytes.get(header.len()..)?;
    if payload.is_empty() || payload.iter().all(|b| *b == 0) {
        return None;
    }
    Some(payload.to_vec())
}

/// Atomic publish with a best-effort lock file: temp write + rename
/// under a `create_new` lock, so concurrent processes never read partial
/// binaries. Lock acquisition failure after spinning proceeds
/// unlocked (rename is still atomic).
fn publish_cache_file(path: &std::path::Path, bytes: &[u8]) {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let lock_path = path.with_extension("bin.lock");
    let mut locked = false;
    for _ in 0..200 {
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(_) => {
                locked = true;
                break;
            }
            Err(_) => std::thread::sleep(std::time::Duration::from_millis(5)),
        }
    }
    let seq = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let tmp = path.with_extension(format!("tmp-{}-{seq}", std::process::id()));
    if std::fs::write(&tmp, bytes).is_ok() {
        drop(std::fs::rename(&tmp, path));
    }
    if locked {
        drop(std::fs::remove_file(&lock_path));
    }
}

/// Best-effort cache hygiene: drop entries older than the age cap,
/// then oldest-first until under the size cap.
fn prune_cache_dir(dir: &std::path::Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let now = std::time::SystemTime::now();
    let mut files: Vec<(std::time::SystemTime, u64, std::path::PathBuf)> = Vec::new();
    let mut total: u64 = 0;
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().is_none_or(|e| e != "bin") {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        let modified = meta.modified().unwrap_or(now);
        let expired = now
            .duration_since(modified)
            .is_ok_and(|age| age.as_secs() > CACHE_MAX_AGE_SECS);
        if expired {
            drop(std::fs::remove_file(&path));
            continue;
        }
        total = total.saturating_add(meta.len());
        files.push((modified, meta.len(), path));
    }
    files.sort_by_key(|(modified, _, _)| *modified);
    for (_, len, path) in files {
        if total <= CACHE_MAX_BYTES {
            break;
        }
        if std::fs::remove_file(&path).is_ok() {
            total = total.saturating_sub(len);
        }
    }
}

/// Verdict cache path for one device key (no identifiers in names
/// beyond the key hash; driver string enters via the key hash).
#[must_use]
pub fn verdict_cache_path(dir: &std::path::Path, device_key: &str) -> std::path::PathBuf {
    let digest = sha256_hex(device_key.as_bytes());
    let short: String = digest.chars().take(16).collect();
    dir.join(format!("verdict-{short}.txt"))
}

/// A stored per-device verdict (Phase 16.2): probe mode, copy mode,
/// and the CPU context it was measured under.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeviceVerdict {
    pub mode: String,
    pub copy_mode: String,
    pub clock_ghz_milli: u64,
    pub workers: u64,
    pub driver: String,
    pub crate_version: String,
}

/// Serialize a verdict as `key=value` lines (no identifiers beyond
/// device/driver strings already used in cache keys).
#[must_use]
pub fn render_verdict(v: &DeviceVerdict) -> String {
    format!(
        "mode={}\ncopy_mode={}\nclock_ghz_milli={}\nworkers={}\ndriver={}\ncrate_version={}\n",
        v.mode, v.copy_mode, v.clock_ghz_milli, v.workers, v.driver, v.crate_version
    )
}

/// Parse a verdict file; `None` on any malformed/missing field.
#[must_use]
pub fn parse_verdict(text: &str) -> Option<DeviceVerdict> {
    let mut mode = None;
    let mut copy_mode = None;
    let mut clock = None;
    let mut workers = None;
    let mut driver = None;
    let mut crate_version = None;
    for line in text.lines() {
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        match key {
            "mode" => mode = Some(value.to_string()),
            "copy_mode" => copy_mode = Some(value.to_string()),
            "clock_ghz_milli" => clock = value.parse().ok(),
            "workers" => workers = value.parse().ok(),
            "driver" => driver = Some(value.to_string()),
            "crate_version" => crate_version = Some(value.to_string()),
            _ => {}
        }
    }
    Some(DeviceVerdict {
        mode: mode?,
        copy_mode: copy_mode?,
        clock_ghz_milli: clock?,
        workers: workers?,
        driver: driver?,
        crate_version: crate_version?,
    })
}

/// Validity: same driver + crate version + worker count, and CPU
/// clock within 20% (a large clock change recalibrates).
#[must_use]
pub fn verdict_valid(
    stored: &DeviceVerdict,
    driver: &str,
    workers: u64,
    clock_ghz_milli: u64,
) -> bool {
    if stored.driver != driver || stored.crate_version != env!("CARGO_PKG_VERSION") {
        return false;
    }
    if stored.workers != workers {
        return false;
    }
    let lo = stored.clock_ghz_milli.saturating_mul(4) / 5;
    let hi = stored.clock_ghz_milli.saturating_mul(6) / 5;
    clock_ghz_milli >= lo && clock_ghz_milli <= hi
}

#[cfg(test)]
#[expect(
    clippy::unwrap_used,
    clippy::expect_used,
    reason = "test assertions on local temp files"
)]
mod cache_tests {
    use super::*;

    #[test]
    fn forced_binary_load_still_requires_child_authorization() {
        assert!(!cache_load_allowed(false, Some("1")));
        assert!(!cache_load_allowed(false, None));
        assert!(cache_load_allowed(true, Some("1")));
        assert!(!cache_load_allowed(true, None));
        assert!(!cache_load_allowed(true, Some("0")));
    }

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn cache_header_roundtrip_and_corrupt() {
        let key = sha256_hex(b"device|driver");
        let mut blob = cache_header(&key);
        blob.extend_from_slice(&[1, 2, 3, 4]);
        assert_eq!(strip_cache_header(&blob, &key), Some(vec![1, 2, 3, 4]));
        // Stale key (driver changed -> different key): rejected.
        let other = sha256_hex(b"device|new-driver");
        assert_eq!(strip_cache_header(&blob, &other), None);
        // Truncated / zero payload: rejected.
        assert_eq!(strip_cache_header(&cache_header(&key), &key), None);
        let mut zero = cache_header(&key);
        zero.extend_from_slice(&[0, 0]);
        assert_eq!(strip_cache_header(&zero, &key), None);
    }

    #[test]
    fn publish_concurrent_processes() {
        let dir = std::env::temp_dir().join(format!("wgo-cache-test-{}", std::process::id()));
        drop(std::fs::create_dir_all(&dir));
        let path = dir.join("prog.bin");
        let key = sha256_hex(b"k");
        let mut threads = Vec::new();
        for n in 1..5u8 {
            let path = path.clone();
            let key = key.clone();
            threads.push(std::thread::spawn(move || {
                let mut blob = cache_header(&key);
                blob.extend_from_slice(&[n; 64]);
                publish_cache_file(&path, &blob);
            }));
        }
        for th in threads {
            th.join().unwrap();
        }
        let bytes = std::fs::read(&path).unwrap();
        let payload = strip_cache_header(&bytes, &key).expect("final file must be valid");
        assert_eq!(payload.len(), 64);
        assert!(payload
            .iter()
            .all(|b| *b == payload.first().copied().unwrap_or(0)));
        drop(std::fs::remove_dir_all(&dir));
    }

    #[test]
    fn verdict_invalidation() {
        let v = DeviceVerdict {
            mode: "default+fp32crdsq".into(),
            copy_mode: "pageable".into(),
            clock_ghz_milli: 3300,
            workers: 12,
            driver: "drv1".into(),
            crate_version: env!("CARGO_PKG_VERSION").into(),
        };
        let text = render_verdict(&v);
        let back = parse_verdict(&text).unwrap();
        assert_eq!(back, v);
        assert!(verdict_valid(&back, "drv1", 12, 3300));
        assert!(verdict_valid(&back, "drv1", 12, 3600), "within 20%");
        assert!(!verdict_valid(&back, "drv2", 12, 3300), "driver change");
        assert!(!verdict_valid(&back, "drv1", 8, 3300), "worker change");
        assert!(!verdict_valid(&back, "drv1", 12, 4500), "clock change >20%");
    }
}
