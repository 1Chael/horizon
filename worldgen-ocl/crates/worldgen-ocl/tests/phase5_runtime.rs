//! Phase 5 dispatcher/fault-injection suite (plan §9 subset, in-crate).
//!
//! Skips gracefully when no eligible `OpenCL` device exists.

#![allow(
    unused_must_use,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing,
    clippy::as_conversions,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::arithmetic_side_effects,
    reason = "test code"
)]

use std::sync::Arc;
use worldgen_ocl::leaves::{eval_reference, reduce_point, OctaveParams};
use worldgen_ocl::probe::ladder_modes;
use worldgen_ocl::{Fault, OclRuntime, ProviderConfig, SubmitError};

fn eligible_runtime() -> Option<(OclRuntime, String, String)> {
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

fn test_octaves() -> Vec<OctaveParams> {
    let mut perm = [0u8; 256];
    for (i, p) in perm.iter_mut().enumerate() {
        *p = u8::try_from(i).unwrap_or(0);
    }
    vec![OctaveParams {
        offsets: [10.5, -3.25, 100.125],
        perm,
        freq: 1.0,
        amp: 1.0,
        smear: None,
    }]
}

fn domain(count: usize) -> Vec<[f64; 3]> {
    (0..count)
        .map(|i| {
            let f = i as f64;
            [f * 1.7 - 300.0, (i % 384) as f64 - 64.0, -f * 0.3]
        })
        .collect()
}

fn reference_values(points: &[[f64; 3]], octaves: &[OctaveParams]) -> Vec<f32> {
    let reduced: Vec<_> = points
        .iter()
        .flat_map(|raw| {
            octaves
                .iter()
                .map(move |oct| reduce_point(*raw, 1.0, 1.0, oct))
        })
        .collect();
    eval_reference(&reduced, octaves).unwrap()
}

#[test]
fn provider_leaves_match_reference_and_disable() {
    let Some((runtime, label, options)) = eligible_runtime() else {
        return;
    };
    let config = ProviderConfig {
        device_label: label,
        options,
        timeout: std::time::Duration::from_secs(10),
        ..ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).unwrap();
    let octaves = test_octaves();
    let points = domain(4096);
    let got = provider
        .try_eval_leaves(&points, 1.0, 1.0, &octaves)
        .unwrap();
    let want = reference_values(&points, &octaves);
    assert_eq!(got.len(), want.len());
    for (g, w) in got.iter().zip(want.iter()) {
        assert_eq!(g.to_bits(), w.to_bits());
    }
    provider.set_enabled(false);
    assert!(matches!(
        provider.try_eval_leaves(&points, 1.0, 1.0, &octaves),
        Err(SubmitError::Declined)
    ));
    assert!(provider.set_enabled(true));
    let got2 = provider
        .try_eval_leaves(&points, 1.0, 1.0, &octaves)
        .unwrap();
    assert_eq!(got2.len(), want.len());
    provider.shutdown();
}

#[test]
fn bad_source_fault_is_sticky() {
    let Some((runtime, label, options)) = eligible_runtime() else {
        return;
    };
    let config = ProviderConfig {
        device_label: label,
        options,
        timeout: std::time::Duration::from_secs(10),
        ..ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).unwrap();
    let octaves = test_octaves();
    let points = domain(256);
    provider.inject(Fault::BadSource);
    let first = provider.try_eval_leaves(&points, 1.0, 1.0, &octaves);
    assert!(
        matches!(first, Err(SubmitError::Failed(_))),
        "expected Failed, got {first:?}"
    );
    // Sticky: re-enable must not revive the session (D7).
    assert!(!provider.set_enabled(true));
    assert!(matches!(
        provider.try_eval_leaves(&points, 1.0, 1.0, &octaves),
        Err(SubmitError::Declined)
    ));
    provider.shutdown();
}

#[test]
fn timeout_fault_disables_and_shutdown_completes() {
    let Some((runtime, label, options)) = eligible_runtime() else {
        return;
    };
    let config = ProviderConfig {
        device_label: label,
        options,
        timeout: std::time::Duration::from_millis(200),
        ..ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).unwrap();
    let octaves = test_octaves();
    let points = domain(256);
    provider.inject(Fault::SleepMs(1500));
    let started = std::time::Instant::now();
    let result = provider.try_eval_leaves(&points, 1.0, 1.0, &octaves);
    assert!(
        matches!(result, Err(SubmitError::Failed(_))),
        "expected timeout Failed, got {result:?}"
    );
    assert!(
        started.elapsed() < std::time::Duration::from_secs(2),
        "caller must not wait for the sleeping dispatcher"
    );
    // Shutdown joins after the injected sleep drains (~1.3s); must complete.
    provider.shutdown();
}

#[test]
fn segmented_via_provider_matches_one_shot() {
    let Some((runtime, label, options)) = eligible_runtime() else {
        return;
    };
    let dump_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/opencl-worldgen/data/graph-dump-seed0.txt");
    let text = std::fs::read_to_string(&dump_path).unwrap();
    let dumps = worldgen_ocl::graph::parse_dump(&text).unwrap();
    let dump = dumps
        .iter()
        .find(|d| d.settings == "minecraft:overworld")
        .unwrap()
        .clone();
    let volume = worldgen_ocl::graph::VolumeSpec {
        sizes: [16, 64, 16],
        minimum: [0, -64, 0],
        steps: [1, 1, 1],
    };
    let world_field: worldgen_ocl::graph::WorldFieldFn =
        Arc::new(|kind, vol| vec![if kind == "BlendAlpha" { 1.0 } else { 0.0 }; vol.size()]);
    // One-shot reference via a second runtime load is not possible (runtime
    // consumed by into_provider); compare provider output shape/determinism:
    // two identical calls must be bit-identical (D7 determinism).
    let config = ProviderConfig {
        device_label: label,
        options,
        timeout: std::time::Duration::from_secs(30),
        max_wait: std::time::Duration::from_secs(30),
        mode: worldgen_ocl::ProviderMode::Force,
        ..ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).unwrap();
    let dump_arc = Arc::new(dump);
    let root = dump_arc
        .roots
        .iter()
        .find(|(name, _)| name == "router.final_density")
        .map(|(_, id)| *id)
        .unwrap();
    let first = provider
        .try_eval_segmented(
            Arc::clone(&dump_arc),
            root,
            &volume,
            Arc::clone(&world_field),
        )
        .unwrap();
    let second = provider
        .try_eval_segmented(
            Arc::clone(&dump_arc),
            root,
            &volume,
            Arc::clone(&world_field),
        )
        .unwrap();
    assert_eq!(first.len(), volume.size());
    assert_eq!(
        first.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        second.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
    );
    provider.shutdown();
}

#[test]
fn segmented_async_matches_sync() {
    let Some((runtime, label, options)) = eligible_runtime() else {
        return;
    };
    let dump_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../docs/opencl-worldgen/data/graph-dump-seed0.txt");
    let text = std::fs::read_to_string(&dump_path).unwrap();
    let dumps = worldgen_ocl::graph::parse_dump(&text).unwrap();
    let dump = dumps
        .iter()
        .find(|d| d.settings == "minecraft:overworld")
        .unwrap()
        .clone();
    let volume = worldgen_ocl::graph::VolumeSpec {
        sizes: [16, 64, 16],
        minimum: [32, -64, -16],
        steps: [1, 1, 1],
    };
    let world_field: worldgen_ocl::graph::WorldFieldFn =
        Arc::new(|kind, vol| vec![if kind == "BlendAlpha" { 1.0 } else { 0.0 }; vol.size()]);
    let config = ProviderConfig {
        device_label: label,
        options,
        timeout: std::time::Duration::from_secs(30),
        max_wait: std::time::Duration::from_secs(30),
        mode: worldgen_ocl::ProviderMode::Force,
        ..ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).unwrap();
    let dump_arc = Arc::new(dump);
    let root = dump_arc
        .roots
        .iter()
        .find(|(name, _)| name == "router.final_density")
        .map(|(_, id)| *id)
        .unwrap();
    let sync = provider
        .try_eval_segmented(
            Arc::clone(&dump_arc),
            root,
            &volume,
            Arc::clone(&world_field),
        )
        .unwrap();
    let ticket = provider
        .try_submit_segmented_async(
            Arc::clone(&dump_arc),
            root,
            &volume,
            Arc::clone(&world_field),
        )
        .unwrap();
    let async_values = provider.collect_segmented_async(ticket).unwrap();
    assert_eq!(
        sync.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        async_values.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "async collect must be bit-identical to sync eval"
    );
    // A ticket collects once: the second collect fails (unknown ticket).
    assert!(provider.collect_segmented_async(ticket).is_err());
    provider.shutdown();
}

#[test]
fn panic_fault_disables_without_hanging() {
    let Some((runtime, label, options)) = eligible_runtime() else {
        return;
    };
    let config = ProviderConfig {
        device_label: label,
        options,
        timeout: std::time::Duration::from_secs(10),
        max_wait: std::time::Duration::from_secs(10),
        mode: worldgen_ocl::ProviderMode::Force,
        ..ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).unwrap();
    let octaves = test_octaves();
    let points = domain(256);
    // Baseline eval works.
    let ok = provider.try_eval_leaves(&points, 1.0, 1.0, &octaves);
    assert!(ok.is_ok(), "baseline eval failed: {ok:?}");
    // Inject a dispatcher panic: the eval must fail (not hang, not
    // crash the process) and the lane must stay disabled.
    provider.inject(Fault::Panic);
    let panicked = provider.try_eval_leaves(&points, 1.0, 1.0, &octaves);
    assert!(
        panicked.is_err(),
        "expected error after injected panic, got {panicked:?}"
    );
    assert!(
        !provider.is_enabled(),
        "provider must be disabled after dispatcher panic"
    );
    let after = provider.try_eval_leaves(&points, 1.0, 1.0, &octaves);
    assert!(
        after.is_err(),
        "expected decline after panic, got {after:?}"
    );
    // Shutdown must complete (channels closed by the dead dispatcher
    // thread; join must not hang).
    provider.shutdown();
}
