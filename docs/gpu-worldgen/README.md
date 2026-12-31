# OpenCL world generation (experimental)

This is an opt-in exact-or-off density provider. It batches supported
`final_density` volume work through OpenCL and falls back to the existing CPU
sampler when a device, graph, program, or result cannot be used safely.

The Cargo feature `opencl-worldgen` is off by default. When it is compiled in,
the provider remains disabled unless `WGOCL_ENABLED=1` is set. With both
conditions absent, no OpenCL loader is opened and no probe process is started.
When enabled, the first worldgen pipeline currently loads the ICD and
enumerates devices synchronously in the game process. The child probe protects
later program validation, not that initial load or enumeration; this latency
and driver safety have not been verified on the current game version.

```sh
WGOCL_ENABLED=1 WGOCL_MODE=auto cargo run --profile fast -p horizon-client \
  --features opencl-worldgen -- --world <world>
```

`WGOCL_MODE` accepts `off`, `auto`, or `force`; its default is `auto` when the
provider is explicitly enabled. `force` is for controlled testing. The tested
AMD integrated GPU was slower than the CPU in the latest synchronous runs, so
there is no default-on path and no speed claim. See [benchmarks](BENCHMARKS.md)
for the measured results and their limits.

## Design

- `horizon-core` owns the batch-provider contract and preserves the CPU path
  when a fill declines.
- `horizon-world` translates the registered density graph into the standalone
  MIT-licensed `worldgen-ocl` provider.
- The provider rejects unsupported graph roots and uncertified device modes.
  Bounded waits, fault handling, and CPU fallback keep world generation moving.
- Device setup can block the first enabled pipeline, and the initial ICD load
  and enumeration happen in-process. Keep the feature opt-in.
- Device arithmetic must pass known-answer checks before the provider serves
  work. Exactness claims are limited to the runs documented in
  [benchmarks](BENCHMARKS.md); the full lane-active parity suite remains a
  separate check.

See [compatibility](COMPATIBILITY.md), [debugging](DEBUGGING.md),
[shipping criteria](SHIPPING.md), and [provenance](CLEAN-ROOM.md).
