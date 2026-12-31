# Shipping policy

OpenCL world generation is experimental and compiled out in default builds.
Enabling the Cargo feature does not enable the provider; the process must also
set `WGOCL_ENABLED=1`.
The first enabled pipeline synchronously loads the OpenCL ICD and enumerates
devices in-process. The child probe runs later, so it does not isolate that
initial contact. This remains a known limitation of the experimental path.

There is no default-on rollout while the tested device is slower than CPU.
Future consideration requires exact lane-active parity on the supported build,
repeatable same-machine throughput gains, certificates from more than one
vendor, and a clean portable runtime test lane. Until then, the CPU path stays
the normal path and every provider decline falls back to CPU.

See [benchmarks](BENCHMARKS.md) for historical throughput and exactness
evidence, and [compatibility](COMPATIBILITY.md) for recorded device checks.
