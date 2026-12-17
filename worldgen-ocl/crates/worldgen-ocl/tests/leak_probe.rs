//! Leak isolation probe (manual, ignored by default).
//! Run: `cargo test --test leak_probe -- --ignored --nocapture`

#![allow(
    unused_must_use,
    clippy::unwrap_used,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::let_underscore_must_use,
    reason = "test code"
)]

use worldgen_ocl::leaves::{eval_reference, OctaveParams};
use worldgen_ocl::probe::ladder_modes;
use worldgen_ocl::{OclRuntime, ProviderConfig};

fn rss_kb() -> u64 {
    let text = std::fs::read_to_string("/proc/self/status").unwrap();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            return rest.split_whitespace().next().unwrap().parse().unwrap();
        }
    }
    0
}

fn eligible() -> Option<(OclRuntime, String, String)> {
    let runtime = OclRuntime::try_load().ok()??;
    let certs = runtime.certificates().ok()?;
    let cert = certs.iter().find(|c| c.capability.eligible)?;
    let label = format!("{} / {}", cert.platform_name, cert.device_name);
    let options = ladder_modes(cert.single_fp_config)
        .first()
        .map(|m| m.options.clone())
        .unwrap_or_default();
    Some((runtime, label, options))
}

#[test]
#[ignore = "leak probe: manual soak diagnostics"]
fn leak_probe() {
    let Some((runtime, label, options)) = eligible() else {
        return;
    };
    println!("device: {label}");
    let config = ProviderConfig {
        device_label: label,
        options,
        timeout: std::time::Duration::from_secs(30),
        ..ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).unwrap();
    let mut perm = [0u8; 256];
    for (i, p) in perm.iter_mut().enumerate() {
        *p = u8::try_from(i).unwrap_or(0);
    }
    let octaves = vec![OctaveParams {
        offsets: [10.5, -3.25, 100.125],
        perm,
        freq: 1.0,
        amp: 1.0,
        smear: None,
    }];
    let npoints: usize = std::env::var("WGOCL_LEAK_POINTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let points: Vec<[f64; 3]> = (0..npoints)
        .map(|i| {
            let f = i as f64;
            [f * 1.7 - 300.0, (i % 384) as f64 - 64.0, -f * 0.3]
        })
        .collect();
    let mode = std::env::var("WGOCL_LEAK_MODE").unwrap_or_else(|_| "eval".to_string());
    if mode == "declined" {
        provider.set_enabled(false);
    }
    // Warm-up (program build etc.)
    if mode == "eval" {
        let _ = provider
            .try_eval_leaves(&points, 1.0, 1.0, &octaves)
            .unwrap();
    }
    let rss0 = rss_kb();
    for _ in 0..2000 {
        match mode.as_str() {
            "ref" => {
                let reduced: Vec<_> = points
                    .iter()
                    .flat_map(|raw| {
                        octaves
                            .iter()
                            .map(move |oct| worldgen_ocl::leaves::reduce_point(*raw, 1.0, 1.0, oct))
                    })
                    .collect();
                std::hint::black_box(eval_reference(&reduced, &octaves).unwrap());
            }
            "declined" => {
                let _ = std::hint::black_box(provider.try_eval_leaves(&points, 1.0, 1.0, &octaves));
            }
            _ => {
                let got = provider
                    .try_eval_leaves(&points, 1.0, 1.0, &octaves)
                    .unwrap();
                std::hint::black_box(got);
            }
        }
    }
    let rss1 = rss_kb();
    println!(
        "leaves eval x2000 n={npoints}: rss {rss0} -> {rss1} kb (delta {})",
        rss1 as i64 - rss0 as i64
    );
    println!(
        "stats created_buffers={} pool_hits={}",
        provider.stats().0,
        provider.stats().1
    );
    provider.shutdown();
    assert!(rss1 < rss0 + 50_000, "leak: {rss0} -> {rss1} kb");
}
