# OpenCL worldgen measurements

The figures below are historical measurements from the development machine,
an AMD gfx1030 integrated GPU with a Ryzen 5 6600H. They are not fresh runs of
the integration branch and do not predict results on other devices.

## Throughput

The latest rebased synchronous run used r512 pre-generation and compared the
best GPU and CPU runs in the same session:

| CPU clock cap | GPU vs CPU | Result |
|---|---:|---|
| 3.3 GHz | 0.785× | GPU slower |
| 4.5 GHz | 0.699× | GPU slower |

The earlier 0.88–0.91× result came from a different asynchronous configuration
on an older base. That configuration was not re-tested after the rebase and is
not the result above. Neither configuration met the 1.00× threshold.

The feature therefore remains opt-in and compiled out by default. No speedup
is claimed. It is not eligible for automatic enablement.

## Exactness evidence and limits

On the earlier development build, the lane-active breadth checks compared
overworld and nether generation across 50 seeds and 123 chunks per seed, with
zero mismatches across 27,465 served `final_density` volumes. End checks had
zero mismatches and served no volumes because those roots were unsupported by
design. Region files were identical in the recorded A/B runs.

Those results establish exactness only for the recorded inputs and build. The
full vanilla parity suite with the lane active has not been run on the current
integration branch. Run the same parity harnesses against CPU-only and
lane-active builds before making broader claims.

## Measurement rules

- Compare alternating CPU and GPU runs on the same machine, seed, worker count,
  and CPU clock cap.
- Report completed fills per second, served fraction, and CPU/GPU service time.
  A zero-served run is not a GPU throughput result.
- Compare generated region files and harness outputs exactly; do not add a
  tolerance for mismatches.
- Keep the GPU path off when it is slower than CPU. A future default-on decision
  requires repeatable gains and exactness on multiple device families.
