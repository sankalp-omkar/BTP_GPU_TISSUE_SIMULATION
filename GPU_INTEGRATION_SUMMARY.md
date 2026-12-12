# GPU FEM, collision, contact and tearing integration

**Original combined-scene audit:** 2026-11-17  
**Original combined scene:** [`validation/tearing/gpu_fem_collision_tearing.scn`](validation/tearing/gpu_fem_collision_tearing.scn)

## Update — 2026-12-08

Arfin's constraint response is integrated in a separate triangular scene with Puru's Optim CUDA FEM and Akshit's updated `SofaCUDA.UpdatedTearing` engine. The earlier penalty scene below remains a separate path using the original `CudaTearingEngine`. The reduced-contact scene has CPU-reference and Nsight evidence. A post-topology missing-mass-row failure was fixed, and the follow-up CPU-incision route now produces one successful connected topological cut followed by active constraint response. GUI appearance, repeated tear growth, and broader robustness remain to be checked.

See [`validation/integration/SOURCE_INTEGRATION_AND_RESPONSE_COMPARISON.md`](validation/integration/SOURCE_INTEGRATION_AND_RESPONSE_COMPARISON.md) and [`validation/integration/triangle_pipeline_verification.md`](validation/integration/triangle_pipeline_verification.md) for the source review, current tests, comparative numbers, and remaining stability gap.

## Verdict

The combined scene runs a connected GPU collision-detection, CUDA penalty-contact, CUDA FEM and tearing path. A fresh 150-step batch run completed with exit code 0, produced one tear at frame 43, and the tearing implementation's enabled stage audit reported all compared GPU/reference stages identical. A fresh Nsight Systems trace of this exact scene observed the corresponding collision, contact and FEM CUDA kernels.

That is evidence that the historical penalty path is operational on the tested synthetic scene. A second integrated constraint scene is described below. Neither proves every algorithm correct for every input or that the SOFA timestep runs only on the GPU. SOFA schedules components on the CPU; solver and scene-graph control are CPU-orchestrated; broad-phase pair metadata and topology are handled on the host; and Nsight measured H2D, D2H, and D2D traffic.

## Additional integrated path: constraint response + updated tearing

[`validation/integration/triangle_gpu_fem_constraint_tearing_reduced.scn`](validation/integration/triangle_gpu_fem_constraint_tearing_reduced.scn) runs the same SOFA timestep with Arfin's GPU collision detection, `GpuContactConstraintSolver`, Puru's `TriangularFEMForceFieldOptim<CudaVec3d>`, and Akshit's `CudaTearingEngineUpdated<CudaVec3d>`. The contact solver uses `contactFilter="reduced"`: it includes vertex-face, face-vertex, and edge-edge feature rows while selecting a reduced, nonredundant manifold. It does not preserve every raw narrow-phase contact.

The no-tear 60-step run had 26 active-contact samples; all 26 CPU-reference solves converged. Maximum residual was 0.910223 of tolerance and maximum GPU/reference correction distance was `3.42029e-5 m`. The 10-step verbose run emitted one post-response FEM stress-refresh marker per step. In its Nsight trace, the Optim FEM CUDA kernel ran 20 times (10 normal force evaluations plus 10 stress-only refreshes); collision kernels ran 10 times each for AABBs, broad compaction and feature proximity; the constraint Gauss-Seidel kernel ran 3 times when active rows existed. Whole-process transfers were 2.696 MB H2D, 2.650 MB D2H, and 0.285 MB D2D, including setup and teardown.

This is not a transfer-free or fully GPU-resident response path. In the triangular `CudaVec3d` mode, `GpuContactConstraintSolver::buildSystem()` reads the free tissue state and deformable matrix through host SOFA interfaces, uploads response inputs, and runs contact-row/iterative-solve kernels on CUDA. `applyCorrection()` downloads the per-vertex correction and applies it through the CUDA vector's host view; the post-response stress kernel then synchronizes corrected positions back with `deviceRead()`. Current Nsight data are whole-process totals, not per-call byte attribution.

The low-threshold GPU-topology run exposed missing UniformMass diagonal entries after new points were added; `UniformMass::d_indices` was not receiving point-creation events because the GPU topology path commits directly. `CudaTearingEngineUpdated::commitGPUTopologyChange()` now appends new point IDs and updates mass bookkeeping. That run fixed matrix assembly but its GPU incision attempts failed. A follow-up wired `inciseOnlyTear` to route the marched chain through SOFA's CPU `InciseAlongEdgeList`, after removing disconnected gaps and out-and-back loops. The main 60-step integrated scene now makes one 4-edge cut (3 duplicated vertices), and its response solver records 27 post-cut active-contact samples with converged CPU references. The reduced-contact variant makes a 15-edge cut (14 duplicated vertices); the maximum seam separation grows from 0.0323 to 0.6104 scene units, and 18 later active-contact samples converge against the CPU reference. Neither run has sparse-matrix/Cholesky failures or SOFA errors. Logs and CSVs: [`triangle_gpu_fem_constraint_tearing_incise_only.log`](validation/integration/triangle_gpu_fem_constraint_tearing_incise_only.log), [`triangle_gpu_constraint_incise_only_verify.csv`](validation/integration/triangle_gpu_constraint_incise_only_verify.csv), [`triangle_gpu_fem_constraint_tearing_reduced_incise_only.log`](validation/integration/triangle_gpu_fem_constraint_tearing_reduced_incise_only.log), and [`triangle_gpu_constraint_reduced_verify.csv`](validation/integration/triangle_gpu_constraint_reduced_verify.csv). This verifies topology incision, seam opening, and active response on these synthetic scenes; it does not establish realistic tissue behavior or repeated-tear stability.

## Timestep in one view

```text
BladeDriver AnimateBegin: update CUDA tool positions
  -> DefaultAnimationLoop collision detection
  -> GpuSubCollisionPipeline: reset, bounding volumes, broad phase, narrow phase
       GPU AABB kernels -> CPU model-pair list
       GPU dense-grid candidates -> GPU feature-proximity contacts in a device buffer
  -> GpuSubCollisionPipeline::computeCollisionResponse(): empty by design
  -> EulerImplicitSolver / CGLinearSolver on SOFA's CPU orchestration
       CudaContactPenaltyForceField::addForce/addDForce: CUDA contact kernels
       TriangularFEMForceFieldOptim<CudaVec3f>::addForce/addDForce: CUDA FEM kernels
       CUDA mechanical-vector and constraint kernels update the state
  -> CudaTearingEngine: GPU stress/selection/path stages; crack walk is a one-thread CUDA kernel
  -> AnimateEnd: host topology/state edits and FEM/visual reinitialization, with GPU topology kernels
  -> rendering / next step
```

For the full call sequence and per-stage memory locations, see [`GPU_CALL_FLOW_DETAILED.md`](GPU_CALL_FLOW_DETAILED.md). The current-scene Nsight summary and raw capture are documented in [`validation/tearing/results/nsight_integrated_tearing_report.md`](validation/tearing/results/nsight_integrated_tearing_report.md).

## What the current run establishes

- `validation/tearing/gpu_fem_collision_tearing.scn` loads both project plugins and instantiates the two CUDA triangle collision models, GPU broad/narrow phase, `CudaContactPenaltyForceField`, `TriangularFEMForceFieldOptim<CudaVec3f>`, and `CudaTearingEngine<CudaVec3f>` in the same scene.
- The latest build of `runSofa`, `SofaCUDA.Component`, and `SofaGpuCollision` completed successfully.
- The latest verified combined batch run completed 150 steps with exit code 0 in `0.539936 s` (277.811 reported batch steps/s) and produced one successful topology tear. Its full log is [`validation/tearing/results/numerical_integrated_150.log`](validation/tearing/results/numerical_integrated_150.log). The stage verifier was enabled, so do not treat that rate as an interactive or production benchmark.
- A separate 150-step run with `SOFA_TEARING_STAGE_AUDIT=0` completed with exit code 0 in `0.492099 s` (304.817 batch steps/s) and also produced one tear at frame 43. This disables the per-frame host/reference audit, but the run still has profiling/reporting and is a synthetic batch result, not interactive FPS. Log: [`validation/tearing/results/numerical_integrated_150_production.log`](validation/tearing/results/numerical_integrated_150_production.log).
- The tearing verifier reported **630,044 checked comparisons and zero mismatches**. This is parity against the implementation's CPU/reference calculations for rows that were actually exercised, not an independent physical oracle. Rows labelled `not checked` remain unvalidated.
- The fresh 2026-11-17 Nsight Systems capture for this exact scene observed, in one SOFA process, the GPU broad-phase AABB/compaction kernels, dense-grid candidate and feature-proximity kernels, CUDA contact force and differential-force kernels, CUDA FEM force and differential-force kernels, and CUDA tearing walk/split/incise kernels. It also measured 33.576 MB D2H, 24.453 MB H2D, and 39.875 MB D2D across the full process. See [`validation/tearing/results/nsight_integrated_tearing_report.md`](validation/tearing/results/nsight_integrated_tearing_report.md) and its raw `.nsys-rep` / `.sqlite` evidence.
- A fresh 2026-11-17 CPU-vs-CUDA benchmark of the separate 100 x 100 contact/FEM scene completed 5,000 steps in 118.428 s CPU versus 10.2371 s CUDA (11.57x scene-level speedup); both child processes exited 0. Whole-device NVML utilization averaged approximately 0.004% in the CPU run and 32.36% in the CUDA run. These are not combined-tearing-scene measurements. Full method, caveats, and raw files: [`validation/penalty-response/results/cpu_gpu_comparison_report.md`](validation/penalty-response/results/cpu_gpu_comparison_report.md).
- The profile demonstrates GPU work from these components in a common simulation run; SOFA still orchestrates the timestep on the CPU, and data transfers and host-side topology edits remain. Tearing's crack walk is a one-thread CUDA kernel, not a highly parallel stage.

## Evidence that all three contributions are called together

The scene file is the integration artifact: it contains the GPU collision pipeline and both collision models, then attaches the CUDA penalty response, CUDA FEM, and CUDA tearing engine to the same moving-blade/tissue simulation. The batch run loads that scene once and advances its shared SOFA animation loop for 150 steps.

| Contribution / stage | Instantiated by the scene | Runtime evidence from this scene |
|---|---|---|
| Arfin's GPU collision detection | `GpuCollisionBroadPhase` and `GpuCollisionNarrowPhase` | Nsight reports `computeObjectAabbsKernel`, `broadPhaseCompactKernel`, `generateActiveDenseGridUniqueCandidatePairsKernel`, and `featureBasedProximityKernel`. |
| Contact force response | `CudaContactPenaltyForceField` | Nsight reports `accumulateContactPenaltyForcesKernel` and `accumulateContactPenaltyDForcesKernel`. This is the integrated penalty response, not Arfin's separate iterative response code. |
| Purushottam's CUDA FEM | `TriangularFEMForceFieldOptim` with `template="CudaVec3f"` | Nsight reports CUDA FEM `addForce` and `addDForce` kernels in this same run. |
| Akshit's tearing integration | `CudaTearingEngine` with `template="CudaVec3f"` | The combined run completed one tear; Nsight reports CUDA tearing walk, split, and incise kernels. The topology/state commit also uses host SOFA code. |

This is direct evidence of **co-use in one scene and process**. It does not assert that every stage executes on every frame, that there are no CPU/GPU transfers, or that all tearing operations are parallelized on the GPU. The profiler kernel counts and detailed limits are in the linked Nsight report.

## Code areas reviewed

- Current scene and test artifacts under `validation/tearing/`.
- Project collision plugin: `GpuCollisionPipeline.cpp`, `GpuCollisionBroadPhase.cpp`, `GpuCollisionNarrowPhase.cpp`, `CudaContactPenaltyForceField.cpp`, backend interfaces, and CUDA kernels under `applications/plugins/SofaGpuCollision/src/SofaGpuCollision/cuda/detail/`.
- CUDA FEM wrappers and kernels: `CudaTriangularFEMForceFieldOptim.{inl,cu}` and the associated SOFA FEM force-field declarations/implementation changed for CUDA integration.
- Tearing integration: `CudaTearingEngine.{h,cpp}`, CUDA kernels and CUDA topology/visual components under `applications/plugins/SofaCUDA/Component/src/SofaCUDA/component/tearing/` and the adjacent CUDA topology/collision/visual code.
- SOFA dispatch path: `DefaultAnimationLoop`, `CollisionVisitor`, `CompositeCollisionPipeline`, `SolveVisitor`, mechanical visitors, `EulerImplicitSolver`, and `CGLinearSolver`.

This is a focused audit of the project-specific integrated code and the SOFA dispatch functions it calls, not a line-by-line review of every untouched upstream SOFA component in the repository.

## What is not established

- General correctness of broad/narrow collision detection against an independent reference across mesh types, orientations, degeneracies, capacity overflow and multiple simultaneous pairs.
- General correctness of the contact law, including friction, haptic forces, stable parameter ranges, and all contact-side/normal edge cases. The repository contains validation helper functions for penalty force math, but a search found no call site that runs those helpers in the normal test suite.
- Long-run CUDA FEM agreement: the separate 100x100 CPU/GPU trajectory comparison in `validation/penalty-response/results/deformation_force_report.md` reports a maximum per-node L2 difference of 0.0493845 scene units by t=0.99. That discrepancy needs analysis before making a broad FEM-equivalence claim.
- Anatomical tissue realism, calibrated material values, representative 3D brain geometry, haptic latency, or 60 FPS on representative meshes.
- Zero data transfer, zero CPU work, or whole-application GPU utilization for this tearing scene.

## Fallback and integration caveats

- The combined scene sets GPU broad/narrow phase on and `allowCPUFallback="false"`. The narrow phase now honors that flag when its GPU-eligible pair count is below `minGPUPairCount`: it finalizes the pass without contacts and emits a one-time warning, rather than silently invoking CPU BVH. Thus a below-threshold or backend-failure frame can miss contacts by design when fallback is disabled. The scene sets `minGPUPairCount="1"`.
- The tearing report now accumulates its totals and identifies unchecked rows. The latest run's `TOTAL 630044 0` means all comparisons counted by that run matched; it does not imply every row or tearing branch was checked.
- CUDA Graph timing events now bracket graph work on the graph stream; the latest run has no `CUDA event timing unavailable` warning. The graph-prefix and K3 timings are reported from correctly ordered events (or zero with a diagnostic if CUDA reports an invalid event sample).
- `computeCollisionResponse()` in `GpuSubCollisionPipeline` is empty. Contact response is supplied by `CudaContactPenaltyForceField` in the solver force pass, with matching CUDA `addDForce` for the implicit solve. This is an intentional alternative to SOFA's generic CPU `ContactManager` response path.
- Tearing is intentionally hybrid. Detection and many topology kernels are CUDA, while crack-path decisions/reference checks, SOFA topology/state edits, and FEM reinitialization include CPU work. This matches the agreed design that topology tearing may remain mostly CPU-side.
- `contactAreaWeighting="true"` introduces a host-side rest-topology area calculation and uploads weights when topology counts change (including after a tear); it does not upload the whole dynamic position or force arrays.

## Existing and new evidence

- Current combined scene + latest run log: [`validation/tearing/results/numerical_integrated_150.log`](validation/tearing/results/numerical_integrated_150.log).
- Current combined scene Nsight Systems `.nsys-rep`, `.sqlite`, and console output: [`validation/tearing/results/nsys_integrated_tearing_150.nsys-rep`](validation/tearing/results/nsys_integrated_tearing_150.nsys-rep), [`validation/tearing/results/nsys_integrated_tearing_150.sqlite`](validation/tearing/results/nsys_integrated_tearing_150.sqlite), and [`validation/tearing/results/nsys_integrated_tearing_150_console.log`](validation/tearing/results/nsys_integrated_tearing_150_console.log).
- Earlier profiling reports under `validation/penalty-response/results/` belong to the older 100x100 penalty/FEM scene. They remain useful for that workload but must not be represented as measurements of the current tearing scene.
