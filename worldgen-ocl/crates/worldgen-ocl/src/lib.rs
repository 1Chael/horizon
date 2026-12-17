//! Exact-or-off `OpenCL` worldgen acceleration (Phase 1: loader + certificates).
//!
//! No build-time `OpenCL` dependency: the ICD loader is loaded at runtime.
//! Absent runtime is a normal outcome (`Ok(None)` from [`OclRuntime::try_load`]),
//! never a panic.

mod device;
mod error;
mod exec;
mod ffi;
pub mod graph;
pub mod leaves;
pub mod probe;
mod runtime;

pub use device::{Capability, DeviceCertificate};
pub use error::{Error, Result};
pub use exec::{
    clear_stale_sentinels, parse_verdict, render_verdict, verdict_cache_path, verdict_valid,
    DeviceVerdict,
};
pub use probe::{CategoryResult, ProbeReport};
pub use runtime::{
    combined_gain_estimate, Fault, Provider, ProviderConfig, ProviderMode, SegmentedTicket,
    SessionStats, SubmitError,
};

use device::Device;
use ffi::Loader;

/// A loaded `OpenCL` runtime ready to enumerate devices.
pub struct OclRuntime {
    loader: Loader,
}

/// Outcome of child-process first-contact validation (Phase 17 B2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChildProbeOutcome {
    /// Child validated build + cache load; parent may proceed.
    Validated {
        /// Ladder mode name the child validated.
        mode: String,
    },
    /// Child crashed/hung/failed, or verdict cache marks the key
    /// unsafe. The lane must stay off for this device+driver.
    Unsafe {
        /// Human-readable reason (no identifiers beyond device label).
        reason: String,
    },
    /// No `wgocl-probe` binary beside the executable. Parent may
    /// proceed in-process (cache load stays off without a marker).
    Unavailable,
}

impl OclRuntime {
    /// Load the `OpenCL` ICD loader if present.
    ///
    /// Returns `Ok(None)` when no runtime is installed (or when the test hook
    /// environment variable `WGOCL_FORCE_NO_RUNTIME=1` is set), which callers
    /// must treat as "GPU path disabled", not as an error.
    ///
    /// # Errors
    /// [`Error::SymbolMissing`] if the library loads but lacks an entry point,
    /// [`Error::UnsupportedHost`] on a big-endian host.
    pub fn try_load() -> Result<Option<Self>> {
        if std::env::var_os("WGOCL_FORCE_NO_RUNTIME").is_some_and(|v| v == "1") {
            return Ok(None);
        }
        if !cfg!(target_endian = "little") {
            return Err(Error::UnsupportedHost("big-endian host"));
        }
        match Loader::load() {
            Ok(loader) => Ok(Some(Self { loader })),
            Err(Error::RuntimeNotFound(_)) => Ok(None),
            Err(other) => Err(other),
        }
    }

    /// Certificates for every device on every platform (empty if none).
    ///
    /// # Errors
    /// Driver call failure or malformed driver info.
    pub fn certificates(&self) -> Result<Vec<DeviceCertificate>> {
        let platforms = device::enumerate_platforms(&self.loader)?;
        let mut out = Vec::new();
        for platform in &platforms {
            let devices = Device::enumerate(&self.loader, platform)?;
            for device in &devices {
                out.push(device.certificate(&self.loader, platform)?);
            }
        }
        Ok(out)
    }

    /// First-contact validation in a child process (Phase 17 B2).
    ///
    /// Spawns `wgocl-probe` beside the current executable when present.
    /// The child exercises enumeration, probe build, cache load and a
    /// known-answer eval; the parent only reads its verdict file. A
    /// crash/hang marks the (device, driver) verdict `unsafe-child`
    /// and is never retried automatically. On success the parent
    /// writes the `child-validated.ok` marker that enables in-process
    /// cache loading for subsequently validated entries.
    ///
    /// # Errors
    /// Never for ordinary failures — see [`ChildProbeOutcome`].
    /// (Reserved for future I/O errors.)
    pub fn probe_child_first_contact(
        &self,
        cache_dir: &std::path::Path,
    ) -> Result<ChildProbeOutcome> {
        let certificates = self.certificates()?;
        let Some(cert) = certificates.iter().find(|c| c.capability.eligible) else {
            return Ok(ChildProbeOutcome::Unsafe {
                reason: "no eligible device".to_string(),
            });
        };
        let label = format!("{} / {}", cert.platform_name, cert.device_name);
        let vkey = format!("{label}|{}", cert.driver_version);
        let vpath = verdict_cache_path(cache_dir, &vkey);
        if let Ok(text) = std::fs::read_to_string(&vpath) {
            if let Some(v) = parse_verdict(&text) {
                if v.mode.starts_with("unsafe") {
                    return Ok(ChildProbeOutcome::Unsafe {
                        reason: format!("verdict cache marks {} unsafe ({})", label, v.mode),
                    });
                }
            }
        }
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(std::path::Path::to_path_buf));
        let Some(exe_dir) = exe_dir else {
            return Ok(ChildProbeOutcome::Unavailable);
        };
        let probe_bin = exe_dir.join("wgocl-probe");
        if !probe_bin.exists() {
            return Ok(ChildProbeOutcome::Unavailable);
        }
        drop(std::fs::create_dir_all(cache_dir));
        let mut child = match std::process::Command::new(&probe_bin)
            .arg("--out")
            .arg(&vpath)
            .arg("--cache-dir")
            .arg(cache_dir)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
        {
            Ok(c) => c,
            Err(e) => {
                return Ok(ChildProbeOutcome::Unsafe {
                    reason: format!("spawn wgocl-probe failed: {e}"),
                });
            }
        };
        let deadline = std::time::Instant::now()
            .checked_add(std::time::Duration::from_secs(30))
            .unwrap_or_else(std::time::Instant::now);
        let status = loop {
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) => {
                    if std::time::Instant::now() >= deadline {
                        drop(child.kill());
                        drop(child.wait());
                        break None;
                    }
                    std::thread::sleep(std::time::Duration::from_millis(100));
                }
                Err(_) => break None,
            }
        };
        let mark_unsafe = |reason: String| {
            let verdict = DeviceVerdict {
                mode: "unsafe-child".into(),
                copy_mode: "pageable".into(),
                clock_ghz_milli: 0,
                workers: 0,
                driver: cert.driver_version.clone(),
                crate_version: env!("CARGO_PKG_VERSION").into(),
            };
            drop(std::fs::write(&vpath, render_verdict(&verdict)));
            ChildProbeOutcome::Unsafe { reason }
        };
        let Some(status) = status else {
            return Ok(mark_unsafe("wgocl-probe timed out (30s)".to_string()));
        };
        if !status.success() {
            return Ok(mark_unsafe(format!("wgocl-probe exited with {status}")));
        }
        let text = match std::fs::read_to_string(&vpath) {
            Ok(t) => t,
            Err(e) => return Ok(mark_unsafe(format!("verdict file unreadable: {e}"))),
        };
        let Some(verdict) = parse_verdict(&text) else {
            return Ok(mark_unsafe("verdict file malformed".to_string()));
        };
        if verdict.mode.starts_with("unsafe") {
            return Ok(ChildProbeOutcome::Unsafe {
                reason: format!("child verdict {}", verdict.mode),
            });
        }
        drop(std::fs::write(
            cache_dir.join("child-validated.ok"),
            b"validated by wgocl-probe\n",
        ));
        Ok(ChildProbeOutcome::Validated { mode: verdict.mode })
    }

    /// Program-binary cache directory (`$WGOCL_PROGRAM_CACHE` or the
    /// OS cache dir); `None` when caching is disabled by env.
    #[must_use]
    pub fn program_cache_dir(&self) -> Option<std::path::PathBuf> {
        exec::program_cache_dir()
    }

    /// Copy-mode benchmark on the first eligible device (Phase 16.1-B).
    ///
    /// # Errors
    /// No eligible device, or driver call failure.
    pub fn copy_bench(&self) -> Result<String> {
        let certs = self.certificates()?;
        let cert = certs
            .iter()
            .find(|c| c.capability.eligible)
            .ok_or(Error::MalformedInfo("no eligible device for copybench"))?;
        let platforms = device::enumerate_platforms(&self.loader)?;
        for platform in &platforms {
            for dev in device::Device::enumerate(&self.loader, platform)? {
                let c = dev.certificate(&self.loader, platform)?;
                if c.device_name == cert.device_name && c.platform_name == cert.platform_name {
                    let raw = dev.raw_id();
                    let mut session = exec::Session::open(&self.loader, raw, false)?;
                    return exec::copy_bench_report(&mut session);
                }
            }
        }
        Err(Error::MalformedInfo("eligible device not re-enumerated"))
    }

    /// Run the L0 conformance probe on every eligible device.
    ///
    /// # Errors
    /// Driver call/build failure on any eligible device.
    pub fn probe_eligible(&self, options: &str) -> Result<Vec<ProbeReport>> {
        probe::probe_all(&self.loader, options, &|cert| cert.capability.eligible)
    }

    /// Run the Phase 2b mode ladder on every eligible device.
    ///
    /// # Errors
    /// Driver call/build failure on any eligible device.
    pub fn probe_ladder(&self) -> Result<Vec<ProbeReport>> {
        probe::probe_ladder_all(&self.loader, &|cert| cert.capability.eligible)
    }

    /// Evaluate a leaf stack on one certified device (by label).
    ///
    /// # Errors
    /// Unknown label, or driver call/build failure.
    pub fn eval_leaves_device(
        &self,
        device_label: &str,
        options: &str,
        points: &[[f64; 3]],
        xz_scale: f64,
        y_scale: f64,
        octaves: &[leaves::OctaveParams],
    ) -> Result<Vec<f32>> {
        let symbols = exec::resolve(&self.loader)?;
        let platforms = device::enumerate_platforms(&self.loader)?;
        for platform in &platforms {
            let devices = device::Device::enumerate(&self.loader, platform)?;
            for device in &devices {
                let cert = device.certificate(&self.loader, platform)?;
                let label = format!("{} / {}", cert.platform_name, cert.device_name);
                if label == device_label {
                    return leaves::eval_stack(
                        symbols,
                        device.raw_id(),
                        points,
                        xz_scale,
                        y_scale,
                        octaves,
                        options,
                    );
                }
            }
        }
        Err(Error::MalformedInfo("device label not found"))
    }

    /// Evaluate one Tier 1a graph root on one certified device (by label).
    ///
    /// # Errors
    /// Unknown label/root, unsupported root, or driver failure.
    pub fn eval_graph_device(
        &self,
        device_label: &str,
        options: &str,
        dump: &graph::GraphDump,
        root_name: &str,
        points: &[[i32; 3]],
    ) -> Result<Vec<f32>> {
        let root = dump
            .roots
            .iter()
            .find(|(name, _)| name == root_name)
            .map(|(_, id)| *id)
            .ok_or(Error::MalformedInfo("graph root not found"))?;
        let prepared = graph::prepare(dump, root).map_err(Error::UnsupportedGraph)?;
        let symbols = exec::resolve(&self.loader)?;
        let platforms = device::enumerate_platforms(&self.loader)?;
        for platform in &platforms {
            let devices = device::Device::enumerate(&self.loader, platform)?;
            for device in &devices {
                let cert = device.certificate(&self.loader, platform)?;
                let label = format!("{} / {}", cert.platform_name, cert.device_name);
                if label == device_label {
                    return graph::eval_prepared(
                        symbols,
                        device.raw_id(),
                        &prepared,
                        points,
                        &[],
                        0,
                        options,
                    );
                }
            }
        }
        Err(Error::MalformedInfo("device label not found"))
    }

    /// Evaluate one root with Tier 1b segmented evaluation on one device.
    /// `world_field` supplies per-point `WorldField` values (production
    /// fallbacks for L2; Phase 6 declines blended chunks before calling).
    ///
    /// # Errors
    /// Unknown label/root, unsupported segment, or driver failure.
    pub fn eval_graph_segmented_device(
        &self,
        device_label: &str,
        options: &str,
        dump: &graph::GraphDump,
        root_name: &str,
        volume: &graph::VolumeSpec,
        world_field: &dyn Fn(&str, &graph::VolumeSpec) -> Vec<f32>,
    ) -> Result<Vec<f32>> {
        let root = if let Some(fid) = root_name.strip_prefix("fid:") {
            fid.parse::<usize>()
                .map_err(|_| Error::MalformedInfo("bad fid root"))?
        } else {
            dump.roots
                .iter()
                .find(|(name, _)| name == root_name)
                .map(|(_, id)| *id)
                .ok_or(Error::MalformedInfo("graph root not found"))?
        };
        let symbols = exec::resolve(&self.loader)?;
        let platforms = device::enumerate_platforms(&self.loader)?;
        for platform in &platforms {
            let devices = device::Device::enumerate(&self.loader, platform)?;
            for device in &devices {
                let cert = device.certificate(&self.loader, platform)?;
                let label = format!("{} / {}", cert.platform_name, cert.device_name);
                if label == device_label {
                    let mut session =
                        exec::Session::open_with_symbols(symbols, device.raw_id(), false)?;
                    return graph::eval_segmented_mono(
                        &mut session,
                        dump,
                        root,
                        volume,
                        options,
                        world_field,
                    );
                }
            }
        }
        Err(Error::MalformedInfo("device label not found"))
    }

    /// Consume this runtime into a dispatcher provider on one device.
    ///
    /// # Errors
    /// Unknown device label.
    pub fn into_provider(self, config: ProviderConfig) -> Result<Provider> {
        let mut found: Option<usize> = None;
        let platforms = device::enumerate_platforms(&self.loader)?;
        'outer: for platform in &platforms {
            let devices = device::Device::enumerate(&self.loader, platform)?;
            for device in &devices {
                let cert = device.certificate(&self.loader, platform)?;
                let label = format!("{} / {}", cert.platform_name, cert.device_name);
                if label == config.device_label {
                    #[expect(
                        clippy::as_conversions,
                        reason = "opaque device handle transported to the dispatcher thread as usize"
                    )]
                    let raw = device.raw_id() as usize;
                    found = Some(raw);
                    break 'outer;
                }
            }
        }
        let raw = found.ok_or(Error::MalformedInfo("device label not found"))?;
        Ok(runtime::start(self.loader, raw, config))
    }

    /// Platform count (diagnostics; certificates carry the detail).
    ///
    /// # Errors
    /// Driver call failure or malformed driver info.
    pub fn platform_count(&self) -> Result<usize> {
        Ok(device::enumerate_platforms(&self.loader)?.len())
    }
}

#[cfg(test)]
#[expect(unsafe_code, clippy::unwrap_used, reason = "test code")]
mod tests {
    use super::*;

    #[test]
    fn forced_absent_runtime_loads_as_none() {
        // SAFETY: single-threaded env mutation for this test process; no
        // other test reads WGOCL_FORCE_NO_RUNTIME concurrently.
        unsafe { std::env::set_var("WGOCL_FORCE_NO_RUNTIME", "1") };
        let loaded = OclRuntime::try_load().unwrap();
        assert!(loaded.is_none());
        unsafe { std::env::remove_var("WGOCL_FORCE_NO_RUNTIME") };
    }
}
