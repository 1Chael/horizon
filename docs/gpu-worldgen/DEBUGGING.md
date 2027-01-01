# Debugging OpenCL world generation

Build the opt-in lane with the `opencl-worldgen` Cargo feature. The provider
does nothing unless `WGOCL_ENABLED=1` is also set:

```sh
WGOCL_ENABLED=1 WGOCL_MODE=auto cargo run --profile fast -p horizon-client \
  --features opencl-worldgen -- --world <world>
```

Set `WGOCL_MODE=off` to force the CPU path, `auto` to use the runtime governor,
or `force` for controlled testing. `force` does not make unsupported roots or
uncertified device modes eligible. Unset `WGOCL_ENABLED` to disable the lane
without rebuilding. The first enabled worldgen pipeline currently loads the
ICD and enumerates devices synchronously in the game process; the child probe
runs after that initial contact.

The `worldgen-ocl` workspace contains `ocl-cert` and `wgocl-probe` for device
checks. Run `cargo run --manifest-path worldgen-ocl/Cargo.toml -p ocl-cert -- --help`
for the probe options. The provider logs device rejection and soft
declines to stderr; a declined fill is evaluated by the CPU sampler.

For source locations, the Horizon adapter is in
`crates/horizon-client/src/worldgen/gpu_adapter.rs`, while the standalone
provider and kernels are in `worldgen-ocl/`.
