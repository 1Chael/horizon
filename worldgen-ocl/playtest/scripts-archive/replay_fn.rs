
/// `ocl-cert --replay-batch <graph-dump>`: Phase 14.1 batched replay
/// microbenchmark. Evaluates `final_density` for batches of N chunks
/// through the batched segmented path (one launch per kernel per
/// batch) and compares bit-exactly against per-chunk segmented
/// reference results. Reports host/wall ms per chunk, launches per
/// chunk, and transfer bytes per chunk for each N.
#[expect(
    clippy::too_many_lines,
    reason = "single diagnostic pass: setup, reference capture, timed batches, report"
)]
fn run_replay_batch(path: &str) -> Result<ExitCode, String> {
    use worldgen_ocl::graph::VolumeSpec;
    use worldgen_ocl::probe::ladder_modes;
    let text = std::fs::read_to_string(path).map_err(|e| e.to_string())?;
    let dumps = worldgen_ocl::graph::parse_dump(&text)?;
    let dump = dumps
        .iter()
        .find(|d| d.settings == "minecraft:overworld")
        .ok_or_else(|| "no overworld dump".to_string())?
        .clone();
    let runtime = match worldgen_ocl::OclRuntime::try_load() {
        Ok(Some(runtime)) => runtime,
        Ok(None) => {
            eprintln!("worldgen-ocl: OpenCL runtime not found; GPU worldgen disabled");
            return Ok(ExitCode::SUCCESS);
        }
        Err(e) => return Err(e.to_string()),
    };
    let certificates = runtime.certificates().map_err(|e| e.to_string())?;
    let cert = certificates
        .iter()
        .find(|c| c.capability.eligible)
        .ok_or_else(|| "no eligible device".to_string())?;
    let label = format!("{} / {}", cert.platform_name, cert.device_name);
    let options = ladder_modes(cert.single_fp_config)
        .first()
        .map(|m| m.options.clone())
        .unwrap_or_default();
    let config = worldgen_ocl::ProviderConfig {
        device_label: label.clone(),
        options,
        timeout: std::time::Duration::from_secs(300),
        max_wait: std::time::Duration::from_secs(300),
        mode: worldgen_ocl::ProviderMode::Force,
        ..worldgen_ocl::ProviderConfig::default()
    };
    let provider = runtime.into_provider(config).map_err(|e| e.to_string())?;
    let root = dump
        .roots
        .iter()
        .find(|(name, _)| name == "router.final_density")
        .map(|(_, id)| *id)
        .ok_or_else(|| "final_density root missing".to_string())?;
    let dump_arc = std::sync::Arc::new(dump);
    let world_field: worldgen_ocl::graph::WorldFieldFn = std::sync::Arc::new(|kind, vol| {
        vec![if kind == "BlendAlpha" { 1.0 } else { 0.0 }; vol.size()]
    });
    let volumes: Vec<VolumeSpec> = (0..256)
        .map(|i| {
            let x = i32::try_from(i % 16).unwrap_or(0).saturating_mul(16);
            let z = i32::try_from(i / 16).unwrap_or(0).saturating_mul(16);
            VolumeSpec {
                sizes: [16, 384, 16],
                minimum: [x, -64, z],
                steps: [1, 1, 1],
            }
        })
        .collect();
    // Reference: per-chunk segmented results for all 256 chunks.
    let reference_started = std::time::Instant::now();
    let mut reference: Vec<Vec<f32>> = Vec::with_capacity(volumes.len());
    for volume in &volumes {
        let values = provider
            .try_eval_segmented(
                std::sync::Arc::clone(&dump_arc),
                root,
                volume,
                std::sync::Arc::clone(&world_field),
            )
            .map_err(|e| e.to_string())?;
        reference.push(values);
    }
    let reference_ms = reference_started.elapsed().as_secs_f64() * 1000.0;
    println!(
        "replay-batch {label} reference_per_chunk_ms={:.3}",
        reference_ms / idx_f64(volumes.len())
    );
    for n in [1usize, 4, 16, 64, 128, 256] {
        let Some(batch) = volumes.get(..n) else {
            continue;
        };
        // Warmup (program builds), then timed reps.
        let _ = provider
            .try_eval_segmented_batched(
                std::sync::Arc::clone(&dump_arc),
                root,
                batch,
                std::sync::Arc::clone(&world_field),
            )
            .map_err(|e| e.to_string())?;
        let before = provider.stats_extended();
        let started = std::time::Instant::now();
        let mut mismatches = 0usize;
        let mut total_vs_ref = 0usize;
        let reps = 3usize;
        for _ in 0..reps {
            let values = provider
                .try_eval_segmented_batched(
                    std::sync::Arc::clone(&dump_arc),
                    root,
                    batch,
                    std::sync::Arc::clone(&world_field),
                )
                .map_err(|e| e.to_string())?;
            for (chunk_index, chunk_values) in values.iter().enumerate() {
                let Some(want) = reference.get(chunk_index) else {
                    continue;
                };
                total_vs_ref = total_vs_ref.saturating_add(want.len());
                if chunk_values.len() != want.len() {
                    mismatches = mismatches.saturating_add(1);
                    continue;
                }
                mismatches = mismatches.saturating_add(
                    chunk_values
                        .iter()
                        .zip(want.iter())
                        .filter(|(got, want)| got.to_bits() != want.to_bits())
                        .count(),
                );
            }
        }
        let wall_ms = started.elapsed().as_secs_f64() * 1000.0;
        let after = provider.stats_extended();
        let chunks_done = idx_f64(n.checked_mul(reps).unwrap_or(0));
        let launches = after.launches.saturating_sub(before.launches);
        let enqueue_ns = after.kernel_ns.saturating_sub(before.kernel_ns);
        let transfer_bytes = after
            .transfer_bytes
            .saturating_sub(before.transfer_bytes);
        println!(
            "replay-batch {label} N={n} wall_ms_per_chunk={:.3} host_enqueue_ms_per_chunk={:.3} launches_per_chunk={:.2} transfer_kb_per_chunk={:.1} mismatches={mismatches}/{total_vs_ref}",
            wall_ms / chunks_done,
            (enqueue_ns as f64 / 1_000_000.0) / chunks_done,
            launches as f64 / chunks_done,
            transfer_bytes as f64 / chunks_done / 1000.0,
        );
    }
    provider.shutdown();
    Ok(ExitCode::SUCCESS)
}
