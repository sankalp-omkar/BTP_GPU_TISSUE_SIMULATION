# Nsight Systems: deformation and integrated pipeline

**Capture date:** 2026-12-09  
**GPU:** NVIDIA GeForce RTX 4050 Laptop GPU  
**Nsight Systems:** 2026.3.2  
**Build:** current `out/build/gpu-fem/bin/runSofa.exe`

## What was profiled

Each workload was run in batch mode under Nsight Systems. The metrics-enabled capture used CUDA tracing, memory tracing, and 1 kHz GPU-metrics sampling. `--sample=none` means CPU core sampling was not collected.

| Scene | Workload | Steps |
|---|---|---:|
| `validation/penalty-response/scenes/animated_gpu_deformation_penalty.scn` | Historical capture: animated 3D probe against a 61×43 (2,623 vertex) CUDA FEM sheet; GPU collision and penalty response | 100 |
| `validation/penalty-response/scenes/contact_100x100.scn` | Synthetic 100×100 sheet (10,000 vertices); GPU collision, penalty response, and CUDA FEM | 100 |
| `triangle_gpu_fem_constraint_tearing_profile.scn` | 651-vertex / 1,200-triangle integrated scene: GPU collision, GPU constraint response, CUDA FEM, updated GPU tearing kernels, and SOFA topology incision | 150 |

The integrated profile uses a copy of `triangle_gpu_fem_constraint_tearing.scn` that redirects its verification CSV and benchmark output into this dated results directory. The checked-in scene was not changed.

## GPU kernel and transfer totals

Kernel launch counts are the sum of Nsight's per-kernel `Instances`. Kernel time is the sum of durations for all GPU kernel instances; it is **not** wall-clock simulation time or a GPU-busy percentage. Memory totals are gross whole-process CUDA operations, including startup and teardown.

| Workload | GPU kernel launches | Summed kernel time | H→D | D→H | D→D | Device memset |
|---|---:|---:|---:|---:|---:|---:|
| Animated deformation, 100 steps | 23,117 | 36.005 ms | 319 / 0.780 MB | 7,192 / 4.772 MB | 513 / 9.574 MB | 7,560 / 278.155 MB |
| Contact 100×100, 100 steps | 13,500 | 37.660 ms | 112 / 2.991 MB | 4,403 / 16.095 MB | 307 / 36.480 MB | 4,901 / 509.672 MB |
| Integrated constraint + tearing, 150 steps | 8,148 | 129.927 ms | 2,299 / 31.745 MB | 5,698 / 37.032 MB | 403 / 2.507 MB | 2,804 / 174.076 MB |

H→D and D→H volumes are separate directions. D→D copies remain inside GPU memory. `cudaMemset` clears device buffers and is not a host/device transfer. The older 100×100 report's H→D, D→H, D→D, and memset byte totals were reproduced exactly by this fresh capture; its summed kernel time differs slightly (37.918 ms previously, 37.660 ms here).

### Kernel-active time from the CUDA trace

I also calculated the union of CUDA kernel intervals and divided it by the interval from the first recorded kernel start to the last kernel end. Each capture used one CUDA kernel stream, so there were no overlapping kernel intervals to double-count.

| Workload | First-to-last kernel interval | Time with a kernel executing | Kernel-active share of that interval |
|---|---:|---:|---:|
| Animated deformation | 509.556 ms | 36.005 ms | 7.07% |
| Contact 100×100 | 341.650 ms | 37.660 ms | 11.02% |
| Integrated constraint + tearing | 2,042.481 ms | 129.927 ms | 6.36% |

These process-specific trace-derived percentages confirm nonzero GPU execution during each recorded kernel interval. They are not the fraction of the entire application runtime, nor a measure of how many SMs were saturated. They exclude time before the first and after the last GPU kernel.

## Representative per-phase kernel evidence

The phase groups below are derived from kernel names in `cuda_gpu_kern_sum`. Broad/grid groups include AABB, grid insertion/reset, candidate generation, and broad-phase compaction. Constraint counts include the response solver's setup and iteration kernels, not just its Gauss-Seidel solve kernel.

I checked the matched kernel definitions and launch sites in `SofaGpuCollision/cuda/detail/BroadPhaseLegacy.cuh`, `FbpKernels.cuh`, `ContactForces.cuh`, `ContactConstraints.cuh`, `SofaCUDA/component/solidmechanics/fem/elastic/CudaTriangularFEMForceFieldOptim.cu`, and `SofaCUDA/Component/updated_tearing/src/SofaCUDA/component/tearing/CudaTearingEngineUpdated.cpp` plus `CudaTearingKernels.cu`.

| Workload | Broad/grid/candidates | Narrow phase | Contact/constraint response | FEM | Tearing |
|---|---:|---:|---:|---:|---:|
| Animated deformation | 595 / 2.968 ms | 79 / 0.432 ms | Penalty: 79 force + 2,449 differential-force launches / 3.737 ms | 100 `addForce` + 3,100 `addDForce` / 8.228 ms | — |
| Contact 100×100 | 700 / 5.161 ms | 100 / 0.308 ms | Penalty: 100 force launches / 0.154 ms | 100 `addForce` + 2,100 `addDForce` / 16.277 ms | — |
| Integrated constraint + tearing | 1,050 / 5.341 ms | 150 / 0.908 ms | Constraint: 2,903 kernels / 7.321 ms; includes 65 `constraintTiledGaussSeidelKernel` launches | 240 `addForce` + 150 `addDForce` / 1.062 ms | 17 named tear kernels / 0.461 ms |

In the integrated 150-step capture, Nsight therefore recorded GPU kernels from collision detection, constraint response, FEM, and tearing in the same SOFA process. The tear-related launches were `crackMarch2Kernel` (6), `officialPickKernel` (3), `endPointsKernel` (3), `crackChainKernel` (3), `crackInciseKernel` (1), and `crackSplitKernel` (1). This demonstrates that those GPU stages were invoked; a kernel trace alone does not prove a particular topology edit committed. With `inciseOnlyTear=true`, SOFA's topology incision is a CPU-side operation after the GPU tear path.

The integrated run also produced 65 constraint-verification rows, all with `reference_converged=1`. See `triangle_verify.csv`. This is solver-output verification for the active rows in this scene, not a general proof of contact correctness for all meshes or contact types.

## Per-kernel Nsight Compute cross-check

To check the zero `SMs Active` samples directly, I profiled one launch from each major GPU phase with Nsight Compute. Every selected kernel had a nonzero duration and nonzero `SM Active Cycles`; achieved occupancy was also nonzero.

| Phase | Selected kernel | Duration | SM Active Cycles | Achieved occupancy |
|---|---|---:|---:|---:|
| Broad phase | `computeObjectAabbsKernel` | 13.920 µs | 1,798.35 cycles | 16.48% |
| Narrow phase | `featureBasedProximityKernel` | 10.016 µs | 4,971.80 cycles | 39.56% |
| Penalty response | `accumulateContactPenaltyForcesKernel` | 11.840 µs | 3,701.65 cycles | 55.03% |
| FEM | `TriangularFEMForceFieldOptimCudaVec3_addForce_kernel<float>` | 16.736 µs | 32,945.40 cycles | 54.00% |
| Constraint response | `constraintTiledGaussSeidelKernel<3>` | 7.296 µs | 13,717.25 cycles | 32.65% |
| Tearing path march | `crackMarch2Kernel` (sixth of six launches) | 77.984 µs | 9,095.70 cycles | 2.08% |

This is conclusive evidence that the selected broad-phase, narrow-phase, response, FEM, and tearing launches executed on the GPU and used SMs. `SM Active Cycles` is the direct per-kernel activity evidence here. Achieved occupancy is a separate metric describing active warps relative to the hardware's occupancy limit; it is not a whole-GPU busy percentage.

The Nsight Systems GPU-metric result is **inconsistent with its CUDA trace in two captures**: all 199 sampled buckets in each of the contact and integrated captures report `SMs Active = 0%` (and zero for the sampled compute-warp/SM-issue metrics), despite 13,500 and 8,148 recorded GPU kernel launches. This is not a credible estimate of those runs' compute utilization. A periodic sample can miss short kernels, and the metric is device-level rather than process-attributed; however, the all-zero sample series cannot be explained confidently as ordinary sampling gaps from these data alone. Treat these two Systems compute-metric series as **invalid/inconclusive for utilization**, not as evidence that the GPU was idle. NVIDIA documents the device-level sampling and its lack of process/context attribution in the [Nsight Systems GPU Metrics guide](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics). The separate CUDA event trace and Nsight Compute kernel measurements provide the positive execution evidence: Nsight Compute reports nonzero `SM Active Cycles` for selected broad-phase, narrow-phase, penalty-response, FEM, constraint-response, and tearing kernels. The raw Systems samples remain in `gpu_metrics_sampling_summary.csv` for transparency. Nsight's WDDM queue report was skipped because these captures did not contain WDDM context data. CPU-core utilization was not measured. Therefore, these results establish GPU execution and per-kernel SM activity, but **do not establish a trustworthy whole-run GPU-busy percentage**.

Raw Nsight Compute outputs: `ncu_contact_phase_kernels.csv` (broad, narrow, penalty, FEM), `ncu_constraint_kernel.csv`, and `ncu_tear_march_kernel.csv`. In the 150-step NCU tearing run, the engine recorded one tear event and its audit logged both `gpu.walk.kernelExec` and `cpu.incise(SOFA)`: GPU crack-path computation ran, then SOFA performed the final `InciseAlongEdgeList` topology mutation on the CPU because the scene sets `inciseOnlyTear=true`. A `crackInciseKernel` launch also appears in the capture, but I do not count it as production tear evidence for this mode.

The NCU log files include the SOFA warning `No component has been registered from SofaCUDA.Core`; each profiled batch still completed, and Nsight Compute captured the selected kernels from `SofaCUDA.Component`, `SofaGpuCollision`, and `SofaCUDA.UpdatedTearing`.

## What the transfer results say

The aggregate copies show that the pipeline is **not transfer-free**. The integrated constraint scene has notably larger whole-process traffic (31.745 MB H→D and 37.032 MB D→H) than the two penalty scenes. Those totals cannot be assigned to a particular phase or function from this summary alone. The integrated scene's constraint solver uses a direct-matrix route that synchronizes state/corrections through SOFA host interfaces, as documented in [`triangle_pipeline_verification.md`](../../triangle_pipeline_verification.md); the profile is consistent with that limitation.

For a phase-specific view of the integrated collision detector, the scene's `GpuPipelineBenchmarkController` recorded averages of 224 H→D bytes and 76 D→H bytes per step for its narrow-phase pipeline instrumentation. These small collision-pipeline figures are **not** the total for the full SOFA step: they exclude copies from the rest of SOFA, FEM, constraint response, and setup/teardown. The controller output is in `benchmark/triangle_constraint_tearing_summary.txt` and `benchmark/triangle_constraint_tearing_timings.csv`.

## Raw evidence and reproduction

The metrics-enabled `.nsys-rep` captures are the primary traces; open them in Nsight Systems. Their paired `.sqlite` files are Nsight's exported event databases. The `_metrics_cuda_gpu_kern_sum.csv` and `_metrics_cuda_gpu_mem_size_sum.csv` files are the per-kernel and transfer summaries used for the tables above. The `.log` files record Nsight output; all three metrics-enabled profile commands exited with code 0.

PowerShell capture commands used:

```powershell
$nsys = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.3.2\target-windows-x64\nsys.exe'
& $nsys profile --trace=cuda --cuda-memory-usage=true --gpu-metrics-devices=0 --gpu-metrics-frequency=1000 --sample=none --stats=true --force-overwrite=true --output='validation\integration\results\nsight_20261209\animated_gpu_deformation_metrics' '.\out\build\gpu-fem\bin\runSofa.exe' --noautoload -l SofaCUDA.Core -l SofaCUDA.Component -l SofaGpuCollision -g batch -n 100 '.\validation\penalty-response\scenes\animated_gpu_deformation_penalty.scn'
& $nsys profile --trace=cuda --cuda-memory-usage=true --gpu-metrics-devices=0 --gpu-metrics-frequency=1000 --sample=none --stats=true --force-overwrite=true --output='validation\integration\results\nsight_20261209\contact_100x100_metrics' '.\out\build\gpu-fem\bin\runSofa.exe' --noautoload -l SofaCUDA.Core -l SofaCUDA.Component -l SofaGpuCollision -g batch -n 100 '.\validation\penalty-response\scenes\contact_100x100.scn'
& $nsys profile --trace=cuda --cuda-memory-usage=true --gpu-metrics-devices=0 --gpu-metrics-frequency=1000 --sample=none --stats=true --force-overwrite=true --output='validation\integration\results\nsight_20261209\triangle_gpu_fem_constraint_tearing_metrics' '.\out\build\gpu-fem\bin\runSofa.exe' --noautoload -l SofaCUDA.Core -l SofaCUDA.Component -l SofaCUDA.UpdatedTearing -l SofaGpuCollision -g batch -n 150 '.\validation\integration\results\nsight_20261209\triangle_gpu_fem_constraint_tearing_profile.scn'
```

To regenerate summary reports for a capture:

```powershell
& $nsys stats --force-export=true --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_sum,cuda_kern_exec_sum,cuda_gpu_mem_size_sum,cuda_gpu_mem_time_sum 'validation\integration\results\nsight_20261209\animated_gpu_deformation_metrics.nsys-rep' > 'validation\integration\results\nsight_20261209\animated_gpu_deformation_metrics_stats.txt'
```

Nsight Compute was run with `--set basic` and one launch selected per kernel. For example, the constraint and tearing checks were:

```powershell
$ncu = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.3.1\target\windows-desktop-win7-x64\ncu.exe'
& $ncu --set basic --kernel-name 'regex:.*constraintTiledGaussSeidelKernel.*' --launch-count 1 --target-processes all --csv --log-file 'validation\integration\results\nsight_20261209\ncu_constraint_kernel.csv' '.\out\build\gpu-fem\bin\runSofa.exe' --noautoload -l SofaCUDA.Core -l SofaCUDA.Component -l SofaCUDA.UpdatedTearing -l SofaGpuCollision -g batch -n 150 'validation\integration\results\nsight_20261209\triangle_constraint_ncu.scn'
& $ncu --set basic --kernel-name 'regex:.*crackMarch2Kernel.*' --launch-skip 5 --launch-count 1 --target-processes all --csv --log-file 'validation\integration\results\nsight_20261209\ncu_tear_march_kernel.csv' '.\out\build\gpu-fem\bin\runSofa.exe' --noautoload -l SofaCUDA.Core -l SofaCUDA.Component -l SofaCUDA.UpdatedTearing -l SofaGpuCollision -g batch -n 150 'validation\integration\results\nsight_20261209\triangle_tearing_ncu.scn'
```

These are synthetic validation scenes, with no GUI rendering or haptic device. Their Nsight data proves execution of GPU work for these cases; it does not establish realistic tissue accuracy, full CPU/GPU efficiency, or 60 FPS on a representative surgical scene.
