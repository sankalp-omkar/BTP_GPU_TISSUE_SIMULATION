# Nsight Systems: integrated CUDA FEM + collision + tearing scene

**Capture date:** 2026-11-17  
**Workload:** `validation/tearing/gpu_fem_collision_tearing.scn`, 150 batch steps  
**GPU:** NVIDIA GeForce RTX 4050 Laptop GPU (compute capability 8.9)  
**Nsight Systems:** 2026.3.2  
**RunSofa:** `out/build/gpu-fem/bin/runSofa.exe`

## What this profile proves

The captured execution launched CUDA kernels from the combined collision, contact, FEM, mechanical-state, and tearing paths in one SOFA process. This is runtime evidence that those components execute GPU work in this scene; it is stronger than relying on scene flags alone.

The profile also records H2D, D2H, and D2D transfers. The scene is not transfer-free and not GPU-only. The counters below are run-wide totals, include initialization and the tear/topology update, and do not identify the exact C++ owner or payload of every copy.

## Unprofiled run paired with the capture

The latest unprofiled batch run completed 150 steps in `0.539936 s` (277.811 reported batch steps/s), produced one tear at frame 43, and exited with code 0. It ran with the stage verifier enabled: 630,044 comparisons were checked with zero mismatches; some stages remained `not checked`. Full log: [`numerical_integrated_150.log`](numerical_integrated_150.log). This is a synthetic scene with stage-audit work enabled, so its batch rate is not an interactive or production benchmark.

The Nsight capture is a separate profiled run of the same scene and current build. Profiling changes timings substantially; use the unprofiled log above for the batch rate. Both runs show one tear; the trace demonstrates GPU kernels from collision, contact, FEM, and tearing in the same SOFA process.

This is a synthetic 101×71 single-sheet scene with 14,000 initial triangles, one animated blade, `dt=0.01`, a 40-iteration CG solver, one permitted tear, and no GUI rendering. The rate is not interactive GUI FPS and not representative anatomical performance.

An additional 2026-11-17 batch run with `SOFA_TEARING_STAGE_AUDIT=0` completed 150 steps in `0.492099 s` (`304.817` reported steps/s), exited 0, and produced one tear at frame 43. Its log is [`numerical_integrated_150_production.log`](numerical_integrated_150_production.log). This removes the per-frame host/reference stage audit but not all timing/reporting instrumentation; report it as an audit-off synthetic batch result, not a production guarantee. The audit-enabled run remains the source of the 630,044 comparison / zero mismatch result.

## CUDA kernel evidence

The counts below come from the Nsight Systems `cuda_gpu_kern_sum` report for the 150-step profiled run. Kernel counts are executions in this process; these are not all necessarily one-per-step. Contact/proximity work appears 134 times because the broad-phase pair/contact path is active only on the subset of frames with candidate interactions. FEM force evaluation appears once per step. The implicit solver calls differential-force kernels repeatedly.

| Observed CUDA kernel | Instances | What it demonstrates |
|---|---:|---|
| `computeObjectAabbsKernel` | 150 | GPU computes object bounds from device-position ranges. |
| `broadPhaseCompactKernel` | 150 | GPU compacts/filter object-pair candidates. |
| `generateActiveDenseGridUniqueCandidatePairsKernel` | 134 | GPU dense-grid candidate generation. |
| `featureBasedProximityKernel` | 134 | GPU triangle feature-proximity narrow phase (VF/FV/EE closest-feature tests). |
| `accumulateContactPenaltyForcesKernel` | 134 | GPU penalty contact force accumulation. |
| `accumulateContactPenaltyDForcesKernel` | 4,523 | GPU contact stiffness differential during the implicit solve. |
| `TriangularFEMForceFieldOptimCudaVec3_addForce_kernel<float>` | 150 | CUDA FEM internal force evaluation. |
| `TriangularFEMForceFieldOptimCudaVec3_addDForce_kernel<float>` | 4,557 | CUDA FEM tangent/differential-force work during CG. |
| `MechanicalObjectCudaVec_vDot_kernel` | 8,964 | GPU vector reductions/operations in the iterative solve. |
| `crackMarch2Kernel` | 2 | Tearing crack-walk CUDA kernel. It is a single-thread walk kernel, not a massively parallel walk. |
| `crackSplitKernel` / `crackInciseKernel` | 2 / 2 | CUDA split/incise operations during the tear path and its checking/instrumentation. |

Additional high-cost observation: `insertIndexedTrianglesKernel` launched 268 times and accumulated about 17.79 ms in this trace. It performs indexed-triangle surface preparation and is a significant GPU kernel cost for this workload; further source-level attribution to a host call is not established here.

For the complete kernel table, open `nsys_integrated_tearing_150_console.log` or the `.nsys-rep` in Nsight Systems. Counts demonstrate launches, not physical correctness or parallel speedup. The collision/FEM kernels distribute per-object/primitive/contact/vertex work over CUDA thread grids; the crack march is sequential within one CUDA thread. Topology commit and SOFA component scheduling are host-side.

## CUDA memory transfers observed

Nsight's `cuda_gpu_mem_size_sum` report:

| CUDA operation | Calls | Cumulative amount | Approx. amount / 150 steps |
|---|---:|---:|---:|
| Device-to-host | 9,745 | 33.576 MB (32.02 MiB) | 224 kB/step |
| Host-to-device | 599 | 24.453 MB (23.32 MiB) | 163 kB/step |
| Device-to-device | 464 | 39.875 MB (38.03 MiB) | 266 kB/step |
| Device memset | 10,354 | 1,586.985 MB cumulatively cleared | 10.58 MB cleared/step |

The memset amount is cumulative memory cleared across calls, **not** peak GPU memory use or a transfer. The transfer totals cover the complete profiled process, including the topology-changing tear and initialization. CUDA API duration is not wall time to add to GPU-kernel duration; synchronizations and launch overhead can overlap or block.

### Source-level explanation of expected transfers

- `GpuCollisionBroadPhase::endBroadPhase()` passes CUDA position pointers to the backend for object-AABB generation, then copies the compact model-pair results back because SOFA's narrow-phase dispatch is host-orchestrated.
- `GpuCollisionNarrowPhase::extractCudaIndexedSurface()` obtains dynamic vertex positions via `deviceRead()` and passes the pointer into the CUDA backend. Triangle indices/topology are host metadata and are cached/repacked as needed; workspace/device index data may be uploaded or rebuilt, especially after a topology change.
- With this scene's `copyContactsToHost="false"` and `proximityKeepContactsOnDevice="true"`, feature-proximity contact records are retained in the device workspace and registered through `recordContactHandle()`. Contact counts are not requested for readback by this scene. The penalty kernels read the device contact count and records directly.
- `CudaContactPenaltyForceField::addForce()` and `addDForce()` access state and output vectors through `deviceRead()` / `deviceWrite()`. The normal path avoids downloading complete force and position vectors for the force calculation.
- `refreshContactWeights()` calculates per-vertex rest-area scales on the CPU when topology sizes change, uploads the weights through `hostWrite()` followed by `deviceRead()`, and reuses them until a tear changes vertex/triangle counts.
- `CudaTearingEngine` intentionally synchronizes selected stress/selection/path metadata to the CPU, applies SOFA topology/state edits on the host, invalidates dependent buffers and reuploads/rebuilds topology data. Tear-frame transfers therefore differ from steady-state frames.

These paths explain some copies, but **the Nsight aggregate does not attribute every measured transfer to these functions or identify every copied array**. Do not claim that all 33.576 MB D2H is collision/contact data, or that the profiler proves the complete solver stays resident. The `.sqlite` trace can be inspected for individual operations; source-level CUDA API backtraces/NVTX transfer annotations would be needed to tie every call to an exact C++ stack.

## Nsight Compute snapshots of current-scene kernels

Nsight Compute 2026.3.1 `--set basic` profiled one matching launch per target in separate short runs of this same combined scene. Values are per-kernel launch characteristics under counter collection, not run-wide GPU utilization:

| Kernel | Launch shape | Duration | Theoretical / achieved occupancy | Compute / memory / DRAM throughput | Registers/thread |
|---|---|---:|---:|---:|---:|
| `accumulateContactPenaltyForcesKernel` | 256 blocks × 256 threads = 65,536 launched threads | 1.952 µs | 83.3% / 73.7% | 8.89% / 8.89% / 2.50% | 48 |
| `TriangularFEMForceFieldOptimCudaVec3_addForce_kernel<float>` | 219 blocks × 64 threads = 14,016 launched threads | 11.744 µs | 100% / 40.7% | 7.66% / 66.38% / 20.11% | 30 |

The contact kernel uses a grid-stride loop but the launcher issues a fixed 256×256 grid (see `ContactForces.cuh`). The measured contact launch is short and achieved occupancy is below theoretical occupancy. This is a launch-sizing optimization candidate for the small contact workload, not evidence that force results are incorrect. The FEM snapshot also has lower achieved than theoretical occupancy; one launch is not enough to infer a whole-simulation bottleneck.

These snapshots establish parallel CUDA launches and provide tuning evidence, but they do not prove that using every SM optimally is possible for this small problem. They also do not measure whole-run GPU busy percentage. Raw NCU reports are [`ncu_integrated_contact.csv`](ncu_integrated_contact.csv) and [`ncu_integrated_fem.csv`](ncu_integrated_fem.csv); the contact run used 60 batch steps to reach contact, and the FEM run used 3 steps. Profiling overhead means their durations must not be compared directly with unprofiled frame time or Nsight Systems timings.

## Profiling limits

- This capture used `--trace=cuda,nvtx`, but Nsight reported that no NVTX extension data was present. Use the CUDA kernel/API/memory reports; do not claim NVTX ranges or source-call attribution from this capture.
- CPU sampling and per-process GPU busy metrics were not collected. This report provides no overall GPU-busy percentage, CPU-core utilization, occupancy, or SM-throughput percentage for the combined scene.
- The capture is on Windows/WDDM. Transfer and kernel event evidence is useful, but not a replacement for a full GPU utilization/occupancy study.
- The tearing stage audit can perform host-side reference calculations and comparisons. The unprofiled run's stage parity is correctness-oriented evidence; profile timings and launch counts include whatever verification/audit work was enabled in the inherited environment and should not be used as production performance numbers.
- The current capture was collected after the verifier-total and CUDA Graph timing fixes. Its companion regression reports 630,044 checked comparisons / zero mismatches; unexercised rows are explicitly marked `not checked`.
- Kernel/API totals below are specific to this profiled run. Nsight instrumentation affects timings, so do not compare them directly with the unprofiled batch rate.
- Nsight Systems does not tell whether collision outputs match an independent geometry oracle, whether penalty parameters are physically calibrated, or whether the result is biologically realistic.

## Reproduction command

Run in PowerShell from the repository root. This is the command used for the `.nsys-rep` and `.sqlite` capture (output files are already included beside this report):

```powershell
$nsys = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.3.2\target-windows-x64\nsys.exe'
& $nsys profile --trace=cuda,nvtx --cuda-memory-usage=true --sample=none --stats=true --force-overwrite=true --output='validation\tearing\results\nsys_integrated_tearing_150' '.\out\build\gpu-fem\bin\runSofa.exe' --noautoload -l SofaCUDA.Component -l SofaGpuCollision -g batch -n 150 '.\validation\tearing\gpu_fem_collision_tearing.scn'
```

The two per-kernel Nsight Compute commands were:

```powershell
$ncu = 'C:\Program Files\NVIDIA Corporation\Nsight Compute 2026.3.1\ncu.bat'
& $ncu --set basic --kernel-name 'regex:.*accumulateContactPenaltyForcesKernel.*' --launch-count 1 --target-processes all --csv --log-file 'validation\tearing\results\ncu_integrated_contact.csv' '.\out\build\gpu-fem\bin\runSofa.exe' --noautoload -l SofaCUDA.Component -l SofaGpuCollision -g batch -n 60 '.\validation\tearing\gpu_fem_collision_tearing.scn'
& $ncu --set basic --kernel-name 'regex:.*TriangularFEMForceFieldOptimCudaVec3_addForce_kernel.*' --launch-count 1 --target-processes all --csv --log-file 'validation\tearing\results\ncu_integrated_fem.csv' '.\out\build\gpu-fem\bin\runSofa.exe' --noautoload -l SofaCUDA.Component -l SofaGpuCollision -g batch -n 3 '.\validation\tearing\gpu_fem_collision_tearing.scn'
```

## Evidence files

- [`nsys_integrated_tearing_150.nsys-rep`](nsys_integrated_tearing_150.nsys-rep) — open in Nsight Systems GUI.
- [`nsys_integrated_tearing_150.sqlite`](nsys_integrated_tearing_150.sqlite) — exported event database, 212,021,248 bytes (about 202 MiB on disk).
- [`nsys_integrated_tearing_150_console.log`](nsys_integrated_tearing_150_console.log) — kernel/API/memory-size summaries generated by Nsight.
- [`ncu_integrated_contact.csv`](ncu_integrated_contact.csv) and [`ncu_integrated_fem.csv`](ncu_integrated_fem.csv) — per-kernel counter snapshots for the current combined scene.
- [`numerical_integrated_150.log`](numerical_integrated_150.log) — corresponding unprofiled scene run and tearing-stage report.
