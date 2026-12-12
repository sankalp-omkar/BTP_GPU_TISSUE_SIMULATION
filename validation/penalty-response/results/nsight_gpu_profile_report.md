# Nsight GPU Profiling Report

> **Scope note:** this 2026-11-06 capture is the earlier standalone 100 x 100 contact/FEM scene. For the 2026-11-17 combined collision + contact + FEM + tearing profile, use [`../../tearing/results/nsight_integrated_tearing_report.md`](../../tearing/results/nsight_integrated_tearing_report.md). The fresh 2026-12-09 profiles for animated deformation, 100×100 contact, and integrated constraint/FEM/tearing are summarized in [`../../integration/results/nsight_20261209/nsight_relevant_scenes_report.md`](../../integration/results/nsight_20261209/nsight_relevant_scenes_report.md). Do not attribute this older capture's counters to the integrated tearing scene.

**Capture date:** 2026-11-06  
**Scope:** One synthetic SOFA contact/FEM scene; this is runtime evidence for the integrated path, not a claim of zero transfers or representative surgical performance.

## Summary

Nsight recorded actual CUDA kernels for broad phase, narrow phase, contact response, FEM force evaluation, FEM force differentials, and CUDA mechanical-vector/solver operations. This proves that the tested run used the RTX 4050 GPU for these operations.

The same trace recorded substantial host/device copies. The configured “keep contacts on device” option did not make the complete timestep transfer-free. The trace does not identify the C++ source call responsible for every copy, so the copies are reported by direction and bytes without assigning their payload to a particular SOFA component.

**The defensible conclusion:** CUDA collision and mechanical kernels execute in this scene, including the GPU penalty force and FEM kernels. CPU orchestration remains, and the captured workload made measurable device-to-host, host-to-device, and device-to-device copies. Whole-GPU utilization for the whole run could not be measured reliably with this Windows/WDDM capture; Nsight Compute did measure utilization counters for individual kernels.

## Machine, build, and workload

| Item | Value |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU, 6,141 MiB reported memory, compute capability 8.9 |
| Driver / CUDA runtime | NVIDIA driver 617.42 / CUDA 13.4 |
| Nsight Systems | 2026.3.2 |
| Nsight Compute | 2026.3.1 |
| SOFA executable | `out/build/gpu-fem/bin/runSofa.exe` |
| Scene | `validation/penalty-response/scenes/contact_100x100.scn` |
| Tissue | 100×100 grid: 10,000 vertices and 19,602 triangles |
| Simulation | 100 batch steps, `dt=0.01`; no GUI rendering or haptics |
| Unprofiled batch result | 100 iterations in 0.228224 s = 438.167 iterations/s (reported by SOFA) |

The unprofiled rate is only a small synthetic batch-scene result. It is not the profiled rate and does not establish 60 FPS with a graphical interface, realistic tissue, haptics, or a representative surgical scene.

## Nsight Systems: observed kernels

The clean `--noautoload` 100-step capture contained 13,500 CUDA kernel launches totaling 37.918 ms of summed GPU kernel execution. Among the named kernels, each of the following ran 100 times—once per simulation step:

| Observed kernel | Launches | Summed GPU time | Mean per launch | What it demonstrates |
|---|---:|---:|---:|---|
| `computeObjectAabbsKernel` | 100 | 0.703 ms | 7.030 µs | GPU broad-phase AABB calculation |
| `generateActiveDenseGridUniqueCandidatePairsKernel` | 100 | 0.287 ms | 2.872 µs | GPU dense-grid candidate generation |
| `featureBasedProximityKernel` | 100 | 0.301 ms | 3.013 µs | GPU narrow-phase feature proximity |
| `accumulateContactPenaltyForcesKernel` | 100 | 0.153 ms | 1.528 µs | GPU penalty-contact force accumulation |
| `TriangularFEMForceFieldOptimCudaVec3_addForce_kernel<float>` | 100 | 1.384 ms | 13.840 µs | GPU FEM internal force calculation |
| `TriangularFEMForceFieldOptimCudaVec3_addDForce_kernel<float>` | 2,100 | 14.939 ms | 7.114 µs | FEM stiffness/differential-force work during the implicit solve |
| `MechanicalObjectCudaVec_vDot_kernel` | 4,100 | 6.238 ms | 1.521 µs | CUDA mechanical-vector operations used by the solve |

The repeated kernel launches in the same trace establish a sequential dataflow across a SOFA step: CUDA collision kernels run, then contact and FEM kernels run in the solver. This is multiple CUDA launches per step; it is not one fused kernel.

## Nsight Systems: memory transfers

CUDA memory-operation summaries for the same 100-step clean capture:

| Direction / operation | Calls | Total | Average per simulation step |
|---|---:|---:|---:|
| Device-to-host copies | 4,403 | 16.095 MB (15.35 MiB) | 160.95 kB; 44.03 copies |
| Host-to-device copies | 112 | 2.991 MB (2.85 MiB) | 29.91 kB; 1.12 copies |
| Device-to-device copies | 307 | 36.480 MB (34.79 MiB) | 364.80 kB; 3.07 copies |
| Device memsets | 4,901 | 509.672 MB cumulative cleared | 4.901 operations |

Nsight also recorded 4,820 `cudaMemcpy` API calls. In the clean capture, their cumulative API duration was 89.16 ms; API durations can include blocking/synchronization and should not be added to GPU kernel time as if they were independent wall-clock phases.

These transfer totals are direct evidence that CPU↔GPU copies happened. They do **not** by themselves say which arrays were copied. In particular, do not claim that all 16.095 MB is contact data, or that contact records were copied to the CPU. The source configuration requests device-resident proximity contacts, and the GPU penalty kernel ran; the trace alone does not map every copy to a C++ call or payload.

## Nsight Compute: per-kernel utilization

Nsight Compute profiled one launch of each target kernel with the `basic` set. These are per-kernel measurements under counter collection, not average utilization of the full simulation or GPU.

| Metric | Contact penalty kernel | CUDA FEM add-force kernel |
|---|---:|---:|
| Profiled duration | 11.872 µs | 16.256 µs |
| Grid / block | 256 blocks × 256 threads | 307 blocks × 64 threads |
| Registers per thread | 48 | 30 |
| Theoretical occupancy | 83.33% | 100% |
| Achieved occupancy | 59.56% | 52.02% |
| Compute (SM) throughput vs peak | 1.90% | 7.87% |
| Memory throughput vs peak | 4.37% | 68.17% |
| DRAM throughput vs peak | 1.59% | 20.39% |

The contact kernel's low throughput is consistent with this tiny test workload and its over-launched grid; it does not show that the GPU was idle. Its 100 executions in Systems establish that it ran each step. The FEM force kernel shows memory traffic is a larger fraction of its peak than compute throughput in this measured launch. Neither kernel measurement predicts performance on larger tissue meshes.

Nsight Compute replays/collects hardware counters and adds overhead. Its per-launch durations differ from Nsight Systems' timeline averages (especially for the small contact kernel); use NCU values for kernel characteristics and Nsight Systems for the application timeline/transfers, not as interchangeable timings.

## Utilization measurement limits

- Nsight Systems recorded GPU metrics samples, but the `GR Active`, `SMs Active`, and compute-in-flight metrics were all zero in that capture despite the confirmed CUDA kernels. Those samples are invalid for claiming whole-run GPU utilization.
- The separate WDDM capture produced **no WDDM context data**, so `wddm_queue_sum` could not calculate queue utilization.
- Nsight Compute supplied valid per-kernel SM, memory, DRAM, occupancy, and duration counters. These prove that the selected kernels executed on the GPU and describe their behavior, but they are not a whole-application utilization percentage.
- `sample=none` was used for Nsight Systems CPU sampling. This report therefore does not claim CPU core utilization or attribute copies to CPU call stacks.

## Separate whole-run utilization measurement

Because the Nsight Systems WDDM GPU-metric stream above was invalid, a separate 5,000-step run was measured using Windows process CPU time and timestamped `nvidia-smi` polling. It reported 84.65% of one logical CPU processor (4.23% normalized across 20 logical processors) for the SOFA process, and 25.48% mean / 53% peak **device-wide** GPU busy time across 108 samples. The GPU number includes other GPU clients and is not per-process attribution. The batch scene reported 5,000 steps in 22.1423 s (225.812 steps/s); this is not interactive GUI FPS. Full method, formulas, raw samples, and limits are in [`utilization_measurement_report.md`](utilization_measurement_report.md).

A later paired idle/CPU/GPU capture using an NVML reinitialization sampler is documented in [`cpu_gpu_comparison_report.md`](cpu_gpu_comparison_report.md). It measured 32.73% mean device-wide GPU busy during the CUDA run against 0% during idle and CPU-only windows, plus a 12.37× scene-level speedup over the CPU counterpart. This is a separate capture; use that paired report for the CPU-vs-GPU comparison.

## Runtime warnings and interpretation

The raw 100-step run completed with exit code 0 and SOFA reported 100 iterations done. With default plugin autoload, the log included “Plugin not found” messages for optional plugins such as `MultiThreading`; required build plugins were then loaded, and the custom GPU collision pipeline initialized with two collision models and valid broad/narrow/intersection components. The `--noautoload` Nsight capture avoids that optional-plugin autoload noise. Its scene initialization still warns that `SofaCUDA.Core` and `SofaCUDA.Component` have no registered scene components; this warning did not prevent CUDA kernel execution, as shown in both Nsys and NCU traces.

The profiler reports should be read with those initialization warnings visible; they do not conceal a kernel failure. The recorded kernel names and counts are direct CUDA activity, independent of the XML booleans.

## Commands used

Run from the repository root. The installed tool paths on this machine were:

```powershell
$nsys = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.3.2\target-windows-x64\nsys.exe'
$ncu = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.3.1\ncu.bat'
```

Systems CUDA timeline and memory-copy profile:

```powershell
& $nsys profile --trace=cuda,nvtx --cuda-memory-usage=true --gpu-metrics-devices=0 --gpu-metrics-frequency=1000 --sample=none --stats=true --force-overwrite=true --output='validation\penalty-response\results\nsys_contact100' '.\out\build\gpu-fem\bin\runSofa.exe' -g batch -n 100 '.\validation\penalty-response\scenes\contact_100x100.scn'
```

Clean plugin-loading 100-step CUDA trace (WDDM queue collection was attempted here but unavailable on this capture):

```powershell
& $nsys profile --trace=cuda,wddm --wddm-memory-trace=true --sample=none --stats=true --force-overwrite=true --output='validation\penalty-response\results\nsys_contact100_wddm' '.\out\build\gpu-fem\bin\runSofa.exe' --noautoload -g batch -n 100 '.\validation\penalty-response\scenes\contact_100x100.scn'
```

The two Nsight Compute commands captured one kernel launch each:

```powershell
& $ncu --set basic --kernel-name 'regex:.*accumulateContactPenaltyForcesKernel.*' --launch-count 1 --target-processes all --csv --log-file 'validation\penalty-response\results\ncu_contact_kernel.csv' '.\out\build\gpu-fem\bin\runSofa.exe' --noautoload -g batch -n 10 '.\validation\penalty-response\scenes\contact_100x100.scn'

& $ncu --set basic --kernel-name 'regex:.*TriangularFEMForceFieldOptimCudaVec3_addForce_kernel.*' --launch-count 1 --target-processes all --csv --log-file 'validation\penalty-response\results\ncu_fem_kernel.csv' '.\out\build\gpu-fem\bin\runSofa.exe' --noautoload -g batch -n 10 '.\validation\penalty-response\scenes\contact_100x100.scn'
```

## Evidence files

- `nsys_contact100.nsys-rep` — Nsight Systems CUDA trace with GPU metrics sampling; open in Nsight Systems GUI.
- `nsys_contact100.sqlite` — exported event database used to count kernels and aggregate transfer directions/bytes.
- `nsys_contact100_console.log` — Systems CUDA API/kernel/memory summaries.
- `nsys_contact100_wddm.nsys-rep` and `.sqlite` — no-autoload trace; WDDM queue context was missing, but CUDA events and transfer counts were captured.
- `nsys_contact100_wddm_console.log` — Systems summary for the no-autoload trace.
- `ncu_contact_kernel.csv` — Nsight Compute metrics for the contact penalty kernel.
- `ncu_fem_kernel.csv` — Nsight Compute metrics for the FEM force kernel.
- `contact100_nsight_raw.log` — non-profiled 100-step run output, including startup warnings and SOFA's batch rate.

## What this establishes—and what remains

**Established:** the selected synthetic scene launched GPU broad-phase, narrow-phase, penalty-response, FEM force, FEM differential-force, and CUDA vector kernels; the integrated GPU components therefore did execute on the RTX 4050 during the same SOFA run. Contact force response was executed as a CUDA kernel, and FEM elastic mechanics were evaluated by CUDA kernels.

**Not established:** zero CPU↔GPU transfers, which data caused every copy, overall GPU busy percentage across the run, CPU core utilization, correctness against Arfin's separate response implementation, representative-tissue accuracy, haptics, GUI frame rate, or 60 FPS on the intended full scene. The transfer totals and missing whole-run utilization counters must be disclosed when presenting this as proof.

To attribute the device-to-host copies to exact SOFA functions, the next profiling pass needs a successful CUDA API backtrace or NVTX instrumentation around transfer sites, followed by checking the extracted copy-call stacks. To measure full-scene utilization, profile a representative graphical surgical scene on a setup where GPU metrics/WDDM queue telemetry are supported and returning non-zero values.
