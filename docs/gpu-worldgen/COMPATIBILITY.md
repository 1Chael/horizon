# Device compatibility

OpenCL availability alone does not make a device eligible. The provider first
runs known-answer checks for the arithmetic options it plans to use, then
declines unsupported graph roots and any work that cannot complete safely.
Unknown or rejected devices stay on the CPU path.

## Recorded development results

These results come from earlier development builds and are not certification
for Horizon 26.4.1:

| Device/runtime | Recorded result |
|---|---|
| AMD gfx1030 integrated GPU, ROCm OpenCL | Probe passed with `default+fp32crdsq`; exactness checks passed for recorded inputs. Throughput was below CPU. |
| Mesa rusticl | Rejected after capability and known-answer checks failed. |
| PoCL CPU device | Used for development and runtime tests; not a GPU performance result. |

No other vendor or driver has a recorded certificate. A successful probe is
not a promise of speed or a substitute for the lane-active parity checks.
