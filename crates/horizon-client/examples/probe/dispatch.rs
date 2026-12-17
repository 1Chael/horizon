//! How the probe binary runs a probe. main.rs lists the probes and nothing else (tools/parity.py leaves it out of
//! the harnesses' dependencies); code every probe relies on goes here.
use std::process::ExitCode;

/// `probes! { a, b, }` declares the binary's `main`, which runs the probe module named by its first argument.
macro_rules! probes {
    ($($name:ident,)*) => {
        fn run(name: &str) -> Option<std::process::ExitCode> {
            use std::process::Termination;
            Some(match name {
                $(stringify!($name) => $name::main().report(),)*
                _ => return None,
            })
        }

        fn main() -> std::process::ExitCode {
            dispatch::main(&[$(stringify!($name)),*], run)
        }
    };
}

/// The probe's command line as its own example saw it: the program, then the arguments after the probe's name.
pub fn args() -> std::vec::IntoIter<String> {
    let mut args: Vec<String> = std::env::args().collect();
    if args.len() > 1 {
        args.remove(1);
    }
    args.into_iter()
}

/// args(), as OsStrings.
pub fn args_os() -> std::vec::IntoIter<std::ffi::OsString> {
    let mut args: Vec<_> = std::env::args_os().collect();
    if args.len() > 1 {
        args.remove(1);
    }
    args.into_iter()
}

pub fn main(names: &[&str], run: fn(&str) -> Option<ExitCode>) -> ExitCode {
    // OpenCL worldgen tier entry hook (Phase 11.5): enables
    // per-pipeline GPU providers when WGOCL_ENABLED=1 (no-op otherwise),
    // so parity harnesses can run with the GPU path active.
    horizon_world::worldgen::gpu_adapter::init_from_env();
    let name = std::env::args().nth(1).unwrap_or_default();
    let code = run(&name).unwrap_or_else(|| {
        eprintln!(
            "usage: client_probe <name> [arguments...]\nprobes: {}",
            names.join(" ")
        );
        ExitCode::from(2)
    });
    // Phase 11.6 audit: per-harness GPU served fractions (opt-in print).
    if std::env::var_os("WGOCL_PRINT_COUNTERS").is_some() {
        let c = horizon_core::density::batch_counters();
        eprintln!(
            "harness_counters: final_calls={} final_served={} final_declined_dynamic={} final_declined_fill_false={} served={} volume_calls={} prefetch_calls={} prefetch_accepted={}",
            c.final_calls,
            c.final_served,
            c.final_declined_dynamic,
            c.final_declined_fill_false,
            c.served,
            c.volume_calls,
            c.prefetch_calls,
            c.prefetch_accepted,
        );
        // Retained evidence (Phase 21): the harness log drops stderr, so
        // write the same counters to a file when asked.
        if let Some(path) = std::env::var_os("WGOCL_COUNTERS_FILE") {
            let line = format!(
                "final_calls={} final_served={} served={} volume_calls={} prefetch_calls={} prefetch_accepted={}\n",
                c.final_calls, c.final_served, c.served, c.volume_calls, c.prefetch_calls, c.prefetch_accepted
            );
            drop(std::fs::write(std::path::PathBuf::from(path), line));
        }
    }
    code
}
