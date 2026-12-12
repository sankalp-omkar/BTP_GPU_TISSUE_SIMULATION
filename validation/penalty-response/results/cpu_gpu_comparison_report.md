# CPU vs CUDA Comparison: 100 x 100 Contact Scene

**Latest capture:** 2026-11-17 00:13 +05:30  
**GPU:** NVIDIA GeForce RTX 4050 Laptop GPU  
**Workload:** 5,000 batch steps, `dt=0.01`, 10,000 tissue vertices, 19,602 tissue triangles, one triangular tool

> **Scope:** This is the standalone 100 x 100 collision/contact/FEM benchmark. It does not include Akshit's tearing engine and is not a performance measurement of `validation/tearing/gpu_fem_collision_tearing.scn`. For the combined scene, see [`GPU_INTEGRATION_SUMMARY.md`](../../../GPU_INTEGRATION_SUMMARY.md) and [`../../tearing/results/nsight_integrated_tearing_report.md`](../../tearing/results/nsight_integrated_tearing_report.md).

## Results

| Metric | CPU baseline | CUDA path | Comparison |
|---|---:|---:|---:|
| SOFA-reported simulation time | 118.428 s | 10.2371 s | CUDA scene was **11.57x faster** |
| SOFA-reported step rate | 42.2199 steps/s | 488.422 steps/s | **11.57x** more steps/s |
| SOFA process CPU time | 114.953 s | 9.078 s | CUDA used **12.66x less CPU time** |
| CPU use, fraction of one logical processor | 96.07% | 69.23% | 26.85 percentage points lower |
| CPU use, normalized to 20 logical processors | 4.80% | 3.46% | 1.34 percentage points lower |
| Whole-device GPU busy during scene | 0.004% mean, 1% sampled peak | 32.36% mean, 45% sampled peak | 32.36 percentage points above idle |
| SOFA process exit code | 0 | 0 | Both completed successfully |

There were 19, 9, and 19 valid NVML samples in the three idle windows; all had 0% mean and peak. The CPU run had 229 valid GPU samples (0.004% mean, 1% sampled peak), and the CUDA run had 22 samples. GPU utilization is a device-wide counter, not per-process attribution.

## What was compared

Both scenes use the same 100 x 100 tissue grid, tool triangle and initial pose, `dt=0.01`, gravity, mass density, Young's modulus, Poisson ratio, fixed-node indices, and implicit CG solver settings. The CPU baseline uses CPU `Vec3`, SOFA's `CollisionPipeline` + `BruteForceBroadPhase` + `BVHNarrowPhase`, `PenalityContactForceField`, and CPU FEM. The CUDA scene uses `CudaVec3f`, project GPU broad/narrow phases, device-resident proximity contacts, CUDA penalty response, and CUDA FEM kernels.

This is an end-to-end scene comparison, not an isolated kernel comparison: CPU and CUDA paths use different collision backends and numeric state types. The measured 11.57x speedup applies to these configurations and this synthetic workload only.

## A defensible statement for the professor

> On my RTX 4050, the CUDA 100 x 100 contact scene completed 5,000 steps in 10.24 seconds (488.4 steps/s), compared with 118.43 seconds (42.2 steps/s) for the CPU SOFA baseline: an 11.57x scene-level speedup. The SOFA process used 9.08 CPU-seconds instead of 114.95, and whole-device NVML GPU busy time averaged 32.36% during the CUDA scene versus approximately 0% during idle and CPU-only windows. Both processes exited with code 0. This is a synthetic scene-level result, not an isolated-kernel benchmark or a measure of the combined tearing scene; it does not prove zero transfers or performance on anatomical meshes, GUI rendering, or haptics.

## Measurement procedure and evidence

The runner sampled process `TotalProcessorTime`, SOFA's own batch timing, and NVML GPU utilization. NVML is initialized and queried separately for each sample because repeated queries within one session returned driver errors. Three 20-second idle windows were measured around the CPU and CUDA runs. The runner waits for each child process, records its real exit code and final CPU time, and fails if an exit code is nonzero or the 5,000-step completion marker is absent.

- [`compare_cpu_gpu_100x100.ps1`](compare_cpu_gpu_100x100.ps1) reproduces the comparison.
- [`cpu_gpu_comparison.json`](cpu_gpu_comparison.json) and [`cpu_gpu_run_metrics.csv`](cpu_gpu_run_metrics.csv) contain the captured summary, including exit codes.
- [`comparison_gpu_samples.csv`](comparison_gpu_samples.csv) contains timestamped NVML samples.
- `comparison_cpu.stdout.log` / `comparison_gpu.stdout.log` contain SOFA completion output.
- `comparison_cpu.stderr.log` / `comparison_gpu.stderr.log` contain startup/plugin diagnostics.

The stderr logs contain optional-plugin autoload errors (including missing `MultiThreading`) even though both processes exit 0 and print their batch completion markers. State this caveat; these runs were not warning/error-free.

## Limits

- This single CPU/GPU pair is evidence for this workload, not a statistical benchmark; repeat alternating runs for stronger timing claims.
- GPU utilization is device-wide and can include other applications; it is not SOFA-only SM utilization.
- The mesh is synthetic; batch steps/s are not interactive FPS and do not include GUI rendering or haptics.
- Nsight reports measurable transfers. The scene-level speedup does not mean the full timestep is transfer-free.
- These values describe the 100 x 100 CPU/GPU scene only. Use the combined-scene Nsight report for collision, contact, FEM, and tearing evidence from one process.
