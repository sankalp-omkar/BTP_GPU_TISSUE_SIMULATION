# Source integration review and contact-response comparison

Date: 2026-12-08  
Checkout: SOFA 26.06, Windows, RTX 4050 Laptop GPU (CUDA 13.4)

## Executive result

- **Arfin constraint response:** already present in this checkout. Its core solver files match `gpusofa-main` byte-for-byte; the surrounding collision plugin here is newer in 14 of 41 shared source files. I kept the newer collision pipeline instead of replacing it with older snapshots.
- **Akshit's updated tearing:** added as an optional `SofaCUDA.UpdatedTearing` plug-in. The upstream gravity test remains a tearing-only test, and a second triangular scene now combines the updated tearer, Puru's `TriangularFEMForceFieldOptim<CudaVec3d>`, GPU collision detection, and Arfin's constraint response. The response uses a reduced contact manifold for vertex-face and edge-edge feature types. Post-response FEM stress is refreshed in `AnimateEndEvent` before tear detection for the `optimFEM` stress source.
- **Penalty vs constraint:** constraints provide a stricter unilateral contact model and friction. Penalty response is simpler and was faster in the supplied project's prior whole-poke measurements. Current Windows tests validate the constraint solver against SOFA's CPU constraint solver; they do not compare it directly with penalty response on the same current scene.

## What was reviewed and integrated

### Source-package review scope

`gpusofa-main` contains 265 files: the `SofaGpuCollision` implementation, CUDA kernels, tools, generated scenes, scripts, reports, figures and documentation. I compared all 41 shared collision-plugin source files against this checkout and checked the surrounding build, registration and validation paths. The constraint/tissue solver implementation is already present here; the extra scenes and benchmark code in the supplied project provide reference and validation material, not missing production solver code to overwrite.

`TearingUpdated` contains 896 files, including a 124-file source overlay, 290 scene files, result logs and binary assets. Its manifest targets SOFA 24.12, while this checkout is 26.06. I used the manifest, port notes, certification scene/evidence and engine/support source to identify the tearing component and its actual dependencies. I did not apply its unrelated framework, GUI, CUDA-manager or constraint-solver overlay wholesale. The new plugin contains the updated engine, CUDA kernels, official CPU reference, topology/FEM registration support, profiler and driver under `applications/plugins/SofaCUDA/Component/updated_tearing/`.

### `gpusofa-main` â€” constraint response

The source tree contains the `SofaGpuCollision` plug-in, GPU constraint solver and tissue solver, constraint kernels, scene generators, tests, reports, and run scripts. This checkout already contains the response implementation and a local numerical-check executable.

Hash comparison of the 41 shared `SofaGpuCollision/src/SofaGpuCollision` files:

- 27 are byte-identical.
- 14 differ: `config.h`, `CudaContactPenaltyForceField.{cpp,h}`, `GpuCollisionBackend.{h,Stub.cpp}`, `GpuCollisionBroadPhase.{cpp,h}`, `GpuCollisionNarrowPhase.cpp`, `GpuCollisionPipeline.{cpp,h}`, `init.cpp`, `cuda/detail/BigCellGrid.cuh`, `BroadPhaseLegacy.cuh`, and `ContactForces.cuh`.
- The response and tissue solver core is identical: `GpuContactConstraintSolver.{cpp,h}`, `GpuTissueSolver.{cpp,h}`, `cuda/detail/ContactConstraints.cuh`, and `cuda/detail/TissueSolver.cuh`.

The 14 differing files include newer current-checkout collision and penalty fixes. Replacing them with the supplied older versions would discard those changes, so they were retained. The constraint response remains selectable as a separate scene component from `CudaContactPenaltyForceField`.

The local constraint checker is `out/build/gpu-fem/bin/SofaGpuCollisionConstraintChecks.exe`. Its latest run is recorded in [constraint_checks_verified.log](constraint_checks_verified.log).

### `TearingUpdated` â€” updated tearing

The package manifest says its 124-file source overlay targets SOFA `v24.12.00`; this checkout is SOFA 26.06. Applying that overlay wholesale would overwrite framework, CUDA, GUI, and build-system files from a different SOFA version. Instead, the tearing engine and its support code were ported into a separate plug-in at:

`applications/plugins/SofaCUDA/Component/updated_tearing/src/SofaCUDA/component/tearing/`

The engine is registered as `CudaTearingEngineUpdated<CudaVec3dTypes>`, so it stays separate from the existing float (`CudaVec3f`) tissue/contact path. CMake adds `SofaCUDA.UpdatedTearing` behind `SOFACUDA_BUILD_UPDATED_TEARING=ON`, which requires `SOFACUDA_DOUBLE=ON`; both options are on in the `gpu-fem` user preset. The factory registration now uses SOFA's explicit `registerObjects` entry point and assigns the class to the new plug-in target.

The adapted scene is [updated_tearing_gravity.scn](tearing_updated/updated_tearing_gravity.scn), derived from the package's `SquareTissue_05_circleHole_gravity_GPU_springs.scn`; it uses official FEM stress data, GPU tearing and GPU visualization. It has gravity load onlyâ€”no tool, collision detection, or contact response.

Latest final run: [run_201_final.log](tearing_updated/run_201_final.log). `runSofa` completed 201 steps (exit code 0), reported one tear event, three split operations, and four frames in which the topology changed. The full-frame mean was 0.5030 ms, worst frame 14.3342 ms, and mean of the 30 slowest frames 1.2847 ms. The three split operations took 16.459 ms total (5.4865 ms average; 13.7720 ms worst). These are this scene's engine wall measurements, not an FPS guarantee for the full surgical setup. The package's stage audit is disabled for this production run (`SOFA_TEARING_STAGE_AUDIT=0`), as its README prescribes for production timing. The runtime log has no warning or error lines. A final safety review also initialized the invalid-endpoint payload before it can be copied to the device; this avoids publishing indeterminate host values on a failed fan lookup without changing valid endpoint results.

## Quantitative results

### Constraint-solver checks from this Windows checkout

These use identical synthetic contact-system inputs for the GPU solver and SOFA's CPU `BlockGaussSeidelConstraintSolver`. The values below use the checkerâ€™s fast tolerance (`1e-6`, friction `mu=0.1`) and include the GPU call plus input upload where labeled.

| Contact rows | Contacts | GPU solve only | GPU incl. upload | SOFA CPU solve | GPU speedup incl. upload | Multiplier relative difference | Final violation difference |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,200 | 400 | 20.48 ms | 24.57 ms | 42.58 ms | 1.73Ã— | 4.67e-7 | 6.58e-8 |
| 2,400 | 800 | 46.79 ms | 60.21 ms | 236.72 ms | 3.93Ã— | 7.79e-7 | 8.45e-8 |
| 4,800 | 1,600 | 858.79 ms | 969.24 ms | 4,397.04 ms | 4.54Ã— | 8.09e-7 | 8.16e-8 |

The exact-tolerance runs (`1e-9`) show the cost tradeoff: at 1,200 rows the GPU including upload took 125.47 ms vs 62.50 ms on CPU; at 2,400 rows 465.70 vs 384.86 ms; at 4,800 rows 4,149.40 vs 11,009.40 ms. The GPU is not automatically faster for small systems or very strict tolerances. The checker ended with `CONSTRAINT_CHECKS=PASS`.

These tests compare **constraint solver implementation to constraint solver implementation**. They do not benchmark penalty response.

### Same-problem whole-poke results already in the supplied project

The supplied `gpusofa-main/reports/tissue_poke_20260924.md` and `gpu_constraint_contact_20260924.md` contain measured 820-step tissue-poke results, dated 2026-09-24. They describe the same poke workload and GPU collision path; one response is side-aware GPU penalty and the other is GPU Lagrange constraints with friction. These are separate historical runs, and the package does not include the raw whole-poke logs or enough hardware metadata to reproduce them here. Treat the cross-report comparison below as useful historical evidence, not a controlled A/B on this Windows build.

| Metric | GPU penalty | GPU constraint |
|---|---:|---:|
| Mean whole-step wall time | 242 ms | 307 ms |
| End-of-press peak force | 0.273 N | 0.289 N |
| Tissue depth under tool at peak | 7.8 mm | 7.087 mm |
| Closest tool/tissue gap | 0.46 mm | 0.5025 mm |
| Friction | none | `mu=0.1` |

For those runs, penalty's mean step was about **21% shorter** than constraint's (242 vs 307 ms). The constraint response more closely matched the SOFA CPU constraint run: peak force differed by 0.03% in the GPU-constraint versus same-GPU-contacts CPU-constraint comparison, while the earlier GPU-penalty run was 5â€“7% below the CPU constraint run. The two response laws are intentionally different, so force and deformation differences are expected, not numerical error.

Source reports: [GPU penalty poke](../../../gpusofa-main/reports/tissue_poke_20260924.md) and [GPU constraint contact](../../../gpusofa-main/reports/gpu_constraint_contact_20260924.md). The 21% figure compares their reported whole-step times; it is not a controlled same-binary timing result.

The current Windows 100Ã—100 penalty scene was rerun after the plug-in update: 100 batch steps completed in 0.216827 s (461.2 batch steps/s), exit code 0; see [penalty_existing_verified.log](penalty_existing_verified.log). An earlier run in [penalty_existing_smoke.txt](penalty_existing_smoke.txt) measured 0.202302 s (494.3 batch steps/s). Do not compare either rate to the tetrahedral tissue-poke results above: they use different meshes, materials, solvers, and scene work.

## Which response is better?

There is no universal winner; they serve different contact models.

| Property | Penalty response | Constraint response |
|---|---|---|
| Main operation | Adds a restoring force proportional to penetration depth (plus optional damping). | Solves for normal and tangential Lagrange multipliers, then corrects motion to satisfy contact constraints. |
| Contact behavior | Allows some interpenetration; stiffness controls how much and affects stability. Current implementation has no friction. | Enforces unilateral non-penetration to the solver tolerance and can apply Coulomb friction. |
| Cost | One force evaluation per active contact; simpler and usually lower setup cost. | Builds rows/compliance and iterates; cost grows with contact count, solver tolerance, and compliance work. |
| Evidence here | Faster in the supplied whole-poke result, but contact force was 5â€“7% below the CPU constraint reference. | Numerically tracks SOFA's CPU constraint pipeline; GPU speed wins over CPU at large synthetic workloads with practical tolerance, not every workload. |

For the professor, the careful conclusion is: **constraint response is more faithful when friction and strict non-penetration matter; penalty response was faster in the provided whole-poke benchmark. The current Windows data does not establish which is faster in the integrated 100Ã—100 Puru scene.** The prior poke timings (242/307 ms per step) are also far below the 60-FPS target and used a CPU tissue material, so they are not evidence of real-time performance for the final GPU tissue pipeline.

## Reproduction commands

From the SOFA checkout in PowerShell:

```powershell
# Build the optional updated tearing plugin from an x64 VS 2022 developer shell
cmake --build out/build/gpu-fem --target SofaCUDA.UpdatedTearing --parallel 4

# Constraint numerical comparison (CPU and GPU on identical synthetic inputs)
.\out\build\gpu-fem\bin\SofaGpuCollisionConstraintChecks.exe

# Updated tearing: disable the stage-audit twin for production-mode timing
$env:SOFA_TEARING_STAGE_AUDIT = '0'
.\out\build\gpu-fem\bin\runSofa.exe --noautoload `
  -l SofaCUDA.Core -l SofaCUDA.Component -l SofaCUDA.UpdatedTearing `
  -g batch -n 201 .\validation\integration\tearing_updated\updated_tearing_gravity.scn
Remove-Item Env:SOFA_TEARING_STAGE_AUDIT

# Existing GPU penalty 100x100 smoke test
.\out\build\gpu-fem\bin\runSofa.exe --noautoload `
  -l SofaCUDA.Core -l SofaCUDA.Component -l SofaGpuCollision `
  -g batch -n 100 .\validation\penalty-response\scenes\visual_contact_100x100.scn
```

## Current same-scene integration status and remaining limits

The current same-scene check is `triangle_gpu_fem_constraint_tearing_reduced.scn`. It uses one canonical `CudaVec3d` triangular tissue state for Puru FEM and updated tearing, with a one-to-one `CudaVec3f` collision surface for Arfin's GPU collision detector and constraint solver. The phases execute in this order within a SOFA step: free-motion FEM; GPU broad/narrow collision detection; GPU contact-row solve and correction calculation followed by host-side state correction; `AnimateEndEvent` stress refresh from the corrected tissue positions; tear detection and deferred topology commit.

### Evidence from the latest build and runs

- Build of `SofaGpuCollision`, `SofaCUDA.Component`, and `SofaCUDA.UpdatedTearing` completed with exit code 0. The build log is [build_edge_poststress.log](build_edge_poststress.log).
- With `contactFilter="reduced"`, the initial narrow phase reported 11 edge-edge records. The reducer selected 2 edge-edge contacts, producing 6 frictional constraint rows. The GPU solve converged in 25 sweeps; the CPU reference converged in 48 sweeps. At the next active sample, the scene had vertex-face and edge-edge records and produced 9 rows; its CPU reference also converged.
- In the 60-step no-tear run, 26 samples had active response rows and all 26 CPU-reference solves converged. Maximum GPU residual was 0.910223 of tolerance; maximum GPU/reference correction distance was `3.42029e-5 m`. No tear or solver failure occurred. The run averaged 112.3 batch steps/s on this 651-vertex scene; this is not an interactive FPS or representative tissue benchmark.
- A 10-step verbose run logged ten `[post-response-FEM]` events, from simulation time `0.005 s` to `0.050 s`. The marker is emitted only after `computeStressAtState(x, v)` has refreshed the Optim FEM triangle stress state in `AnimateEndEvent`.
- Nsight Systems captured that same 10-step reduced scene. `TriangularFEMForceFieldOptimCudaVec3_addForce_kernel<double>` ran 20 times: the ordinary FEM force pass and the post-response stress-only refresh each launch it once per step. Whole-process CUDA memory totals were 2.696 MB H2D (181 calls), 2.650 MB D2H (371 calls), 0.285 MB D2D (39 calls), plus 13.993 MB of CUDA memset operations. These include startup and teardown, and are not per-step or per-phase transfer totals.
- The first low-threshold run exposed missing diagonal mass entries after GPU topology edits. `UniformMass::addMToMatrix()` assembles only IDs in `d_indices`; the direct GPU commit bypasses the normal point-creation callback. `CudaTearingEngineUpdated::commitGPUTopologyChange()` now replays that callback's effect for new point IDs and updates total/per-vertex mass according to `preserveTotalMass`.
- After that fix, the 60-step reduced-scene run exited 0, emitted 41 post-response FEM markers and 41 UniformMass point-index replay records. Each replay's matrix index count matched the updated vertex count. The log has zero `Invalid Linear System` messages, zero non-positive-definite/Cholesky failures and zero SOFA `[ERROR]` entries. The response verification file includes a post-update sample at `t=0.010 s` with 2 contacts and 6 rows; the CPU reference reports convergence and the GPU/reference correction error is zero, though the sample's contact impulse is also zero. See [the run log](triangle_gpu_fem_constraint_tearing_reduced_massfix.log), [the rebuilt plugin log](build_post_tear_mass_sync.log), and [the verification CSV](triangle_gpu_constraint_reduced_verify.csv).
- This establishes that the missing-mass-row failure is fixed for the tested `UniformMass<CudaVec3d>` topology updates. In this earlier GPU-topology run, all 41 device-incise diagnostics failed; the follow-up below supersedes its incision result.
- The `inciseOnlyTear` property was declared but unused. I wired it to skip the failing GPU split/incise commit and route the GPU-marched path through SOFA's CPU `InciseAlongEdgeList`, as Akshit's updated implementation does. The chain cleanup now splits at disconnected/grazing sections and terminates out-and-back loops before choosing the longest simple connected walk. Both 60-step scenes exited 0. The main scene [triangle_gpu_fem_constraint_tearing_incise_only.log](triangle_gpu_fem_constraint_tearing_incise_only.log) incised 4 connected edges and duplicated 3 seam vertices; its maximum seam separation reached 0.0317 scene units. Its response CSV [triangle_gpu_constraint_incise_only_verify.csv](triangle_gpu_constraint_incise_only_verify.csv) contains 27 post-cut active-contact samples (`0.055–0.190 s`), 1–4 contacts per sample, positive normal impulse, and converged CPU references in all samples; maximum GPU correction error was 0.897347 of tolerance. The reduced-contact scene [triangle_gpu_fem_constraint_tearing_reduced_incise_only.log](triangle_gpu_fem_constraint_tearing_reduced_incise_only.log) reduced a 30-edge out-and-back input to 15 simple edges and duplicated 14 seam vertices (`reachedBorder=0`). Its max seam separation grew from `0.0323` at sample 1 to `0.6104` at sample 50; its response CSV [triangle_gpu_constraint_reduced_verify.csv](triangle_gpu_constraint_reduced_verify.csv) contains 18 post-cut active-contact samples (`0.065–0.150 s`) with converged CPU references and maximum correction error 0.26791 of tolerance. Neither run showed sparse-matrix warnings, Cholesky failures, SOFA `[ERROR]` lines, or NaN position diagnostics. This verifies topological incision, a growing seam, and active response for these synthetic scenes. GUI appearance, repeated tear growth, and broader robustness still need validation. Build output: [build_incise_only_fix.log](build_incise_only_fix.log).

### Scope of the contact and stress changes

- `contactFilter="reduced"` has selection/Jacobian branches for all three detector feature types (vertex-face, face-vertex, edge-edge) while reducing duplicate contacts to a nonredundant manifold. The captured no-tear run directly showed EE records initially and VF+EE at a later active sample; it did not separately establish a face-vertex record in the run log. It does **not** send every raw narrow-phase record into the constraint matrix. `contactFilter="all"` remains available for diagnosis but the earlier all-record solve did not converge on the initial EE manifold.
- The post-response stress refresh applies to the current scene's `stressSource="optimFEM"` path. The alternate `stressSource="officialFEM"` bridge has not been changed to refresh the regular FEM's stress table after contact response.
- FEM force integration itself is not repeated after contact response in the same step. The added call refreshes the per-triangle stress used by tearing without adding duplicate FEM force to the accumulated force vector. The corrected position becomes the starting state for the next solver force pass.
- The constraint response is not a fully device-resident path for this triangular `CudaVec3d` configuration. `GpuContactConstraintSolver::buildSystem()` obtains free tissue positions and the deformable system matrix through host-side SOFA interfaces, uploads response inputs, and runs contact solving on CUDA. `applyCorrection()` downloads the tissue correction and applies it through the CUDA vector's host view. `computeStressAtState()` then calls `deviceRead()` to make corrected positions current on the GPU for the stress-only kernel. Therefore detection contacts and FEM kernels use GPU data, but state/matrix/correction transfers still occur around constraint response; current Nsight totals do not assign exact bytes to each call.
- For high-threshold validation, the no-tear configuration is [triangle_gpu_constraint_reduced_no_tear.scn](triangle_gpu_constraint_reduced_no_tear.scn). Its 60-step response log and CSV are [triangle_gpu_constraint_reduced_no_tear.log](triangle_gpu_constraint_reduced_no_tear.log) and [triangle_gpu_constraint_reduced_no_tear_verify.csv](triangle_gpu_constraint_reduced_no_tear_verify.csv).
- Post-response order evidence is [triangle_gpu_constraint_reduced_poststress_verbose.log](triangle_gpu_constraint_reduced_poststress_verbose.log). The Nsight report and CLI summary are [triangle_reduced_poststress_10steps.nsys-rep](results/triangle_reduced_poststress_10steps.nsys-rep) and [triangle_reduced_poststress_10steps_stats.txt](results/triangle_reduced_poststress_10steps_stats.txt).

Do not summarize this as fully validated arbitrary contact handling or visually realistic repeated tearing. The current evidence establishes one successful CPU topology incision after GPU crack detection, seam separation increasing from 0.0323 to 0.6104 scene units over 49 steps, and active constraint response after the cut. The reduced manifold's VF/FV/EE code paths have CPU-reference evidence on the no-tear run; `optimFEM` stress is refreshed after contact correction before tear detection; and the post-topology missing-mass-row solver failure is fixed for the tested scene. `contactFilter="all"` remains nonconvergent on the redundant initial EE manifold. GUI inspection and progressive/repeated tearing on other meshes remain to validate.
