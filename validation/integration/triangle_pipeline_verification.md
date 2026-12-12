# Triangular GPU pipeline integration verification

## Result

The verification scene runs GPU collision detection, GPU constraint response, Puru's CUDA triangular FEM, and Akshit's updated tearing engine in one SOFA timestep. The tissue's FEM and tearing components share one canonical `CudaVec3d` mechanical state and one mutable triangle topology. Collision detection uses a one-to-one mapped `CudaVec3f` representation because the GPU triangle collision model accepts float positions. The mapped surface has the same vertex IDs and triangle connectivity; it is not a second independently simulated tissue.

This is an integrated mixed CPU/GPU timestep, not a claim that every operation or every byte stays on the GPU. In particular, the current direct-matrix constraint-solver route synchronizes state/corrections through host memory, and SOFA performs the final topology edit for the tear fallback on the CPU.

## Latest audit rerun — 2026-12-08

After the source fixes described below, I rebuilt the four relevant targets and reran the combined scene for 150 steps. After the last draw-only correction, `SofaCUDA.UpdatedTearing` was rebuilt and the combined scene was rerun again. The fresh run supersedes the older short-run cut-size numbers in the evidence section: it committed one 7-edge incision at frame 90 and added 6 seam vertices. Two earlier candidates were discarded as short/grazing paths, then a valid connected path succeeded. The log has zero SOFA `[ERROR]` lines and no NaN/non-finite diagnostic.

The matching constraint verification CSV contains 65 active contact samples. All 65 CPU reference solves converged; the largest GPU error/tolerance ratio was `0.888483`, the largest measured overlap was `6.48127e-6 m`, and every active row had positive normal impulse. These values support correctness for this scene/run only; they do not validate every contact feature or all possible meshes.

The corresponding log records 90 `[post-response-FEM]` stress-refresh markers through the incision frame. Sixty of the 65 active response samples are at or after `t=0.45 s`, the tear frame, and all 60 reference solves converge. This shows that contact response remains active after the tested incision; the log does not claim that the stress-refresh/tear callback executes on every one of the 150 requested batch iterations.

I inspected GUI captures from actual `runSofa` windows after the rebuild. The probe and deformed membrane are visible in the deformation capture. In the tearing capture, the probe, rippled sheet, red seam markers, and a small slit at the cut are visible; the close-up is `audit_scenes/gui_tearing_final_audit_crop.png`. The centerline overlay now connects seam points in order, but it does not create or enlarge a physical gap. The full-view opening remains narrow and does not yet match the smooth, large tear in Akshit's reference video.

The latest recheck artifacts are under `audit_scenes/`: `final_all_targets_build.log`, `final_overlay_offset_build.log`, `tearing_final_post_overlay_150.log`, `triangle_gpu_constraint_final_verify.csv`, `gui_deformation_maximized.png`, `gui_tearing_final_audit.png`, and its zoomed `gui_tearing_final_audit_crop.png`.

The GUI/topology fixes made during this audit are in `CudaVisualModel.inl` (invalidate cached GPU connectivity on point and triangle/quad topology edits) and `CudaTearingEngineUpdated.cpp` (publish the CPU-incision crack overlay when requested, even without verbose logging; pair/sort seam center points and submit connected segments; offset the diagnostic overlay toward the camera). These are rendering/state-synchronization fixes; they do not change the FEM constitutive law or make the tear physically wider.

## Files and integration changes

- `triangle_gpu_fem_constraint_tearing.scn`: one 31 x 21 triangular membrane scene, GPU broad/narrow phase, GPU constraint solver, CUDA FEM, updated CUDA tearer, and a driven collision tool.
- `GpuContactConstraintSolver.h/.cpp`: uses the generic direct-matrix contact-constraint route for the triangular `CudaVec3d` tissue. The tetrahedral `GpuTissueSolver` route is not used for this membrane. Contact geometry is supplied through the mapped `CudaVec3f` surface; the constraint correction is solved by CUDA, with host synchronization in this direct-matrix route.
- `CudaTriangularFEMForceFieldOptim.inl`: publishes the correct float or double FEM triangle-stress device pointer after `addForce()`.
- Main `CudaTearingKernels.h/.cu`: exports one shared stress-pointer registry from `SofaCUDA.Component` for both float and double FEM states.
- Updated tearing `CudaTearingKernels.h/.cu`: imports that shared registry. It no longer owns a separate registry that the FEM could not write to.
- `CudaTearingEngineUpdated.cpp`: clears both shared pointer variants when the updated engine is destroyed. On direct GPU topology commits it also replays UniformMass point creation, because normal topology events are bypassed.

The pointer fix was necessary for the double-precision triangular scene: before it, the updated tearer could run its callback but could not access Puru FEM's double stress buffer, so it could not select a tear candidate.

## Reproduce

Build from a Visual Studio 2022 x64 developer environment:

```powershell
cmake --build out/build/gpu-fem --target SofaCUDA.Component SofaCUDA.UpdatedTearing --parallel 4
```

Run 150 batch steps and preserve the logs:

```powershell
$env:SOFA_TEARING_VERBOSE = '1'
.\out\build\gpu-fem\bin\runSofa.exe --noautoload -l SofaCUDA.Core -l SofaCUDA.Component -l SofaCUDA.UpdatedTearing -l SofaGpuCollision -g batch -n 150 .\validation\integration\triangle_gpu_fem_constraint_tearing.scn *> .\validation\integration\triangle_gpu_fem_constraint_tearing_final.log
$LASTEXITCODE
Remove-Item Env:\SOFA_TEARING_VERBOSE
```

Capture a 30-step Nsight Systems trace:

```powershell
$nsys = 'C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.3.2\target-windows-x64\nsys.exe'
& $nsys profile --trace=cuda,nvtx --sample=none --force-overwrite=true --output='validation/integration/results/triangle_integrated_30steps' .\out\build\gpu-fem\bin\runSofa.exe --noautoload -l SofaCUDA.Core -l SofaCUDA.Component -l SofaCUDA.UpdatedTearing -l SofaGpuCollision -g batch -n 30 .\validation\integration\triangle_gpu_fem_constraint_tearing.scn
```

The checked capture and raw summary are `results/triangle_integrated_30steps.nsys-rep` and `results/triangle_integrated_30steps_nsys_stats.txt`.

## Evidence

### Same-step behavior and response correctness

- In each `FreeMotionAnimationLoop` tick (`dt=0.005 s`), SOFA computes free-motion FEM forces, runs GPU collision detection, solves contact constraints on CUDA, downloads the deformable correction and applies it through the state host view, then emits `AnimateEndEvent`. For `stressSource="optimFEM"`, the updated tearing engine now calls `computeStressAtState(x, v)` at AnimateEnd using the corrected mechanical state, then runs tear detection and defers topology edits until the solver has finished that tick. This is sequential work within one timestep, not one fused kernel.
- The CUDA `computeStressAtState` specialization launches the FEM constitutive kernel with a null force-output pointer and `accumulateForces=false`, updating per-triangle stress/frame state without adding a second FEM force contribution. The generic CPU implementation uses a disposable scratch force vector. The corrected position is used by the normal FEM force pass on the next timestep.
- The 60-step reduced-contact no-tear run recorded 26 active response samples. All 26 CPU reference solves converged; the largest GPU residual was 0.910223 of tolerance, and the largest distance from the reference correction was `3.42029e-5 m`. The 651-vertex, 1,200-triangle scene completed all 60 steps without a tear or response-solver failure.
- The initial raw detector set contained 11 edge-edge contacts. `contactFilter="reduced"` retained 2 contacts and built 6 frictional rows; the GPU solve converged in 25 sweeps and its CPU reference converged in 48. At the next active sample, vertex-face and edge-edge features were both present and 3 reduced contacts produced 9 rows; the CPU reference converged there too. The implementation has branches for VF/FV/EE, but the captured run did not separately establish an FV record; reduced mode intentionally removes redundant raw records.
- The low-threshold `ruptureStress="0.08"` run exposed a missing-mass-row bug after a direct topology update: `UniformMass::addMToMatrix()` uses `d_indices`, but the GPU commit bypasses the topology event that normally appends newly created point IDs. `CudaTearingEngineUpdated::commitGPUTopologyChange()` now appends those IDs and updates the configured total/per-vertex mass policy. The final 60-step rerun recorded 41 point-index replays, 41 post-response FEM markers, zero sparse size warnings, zero Cholesky failures, and zero scene errors. All 41 replay records had `matrixMassIndices == newNumVertices`. The log is `triangle_gpu_fem_constraint_tearing_reduced_massfix.log`.
- This confirms the missing-row response-matrix failure is fixed for the tested `UniformMass<CudaVec3d>` topology updates. This earlier GPU-topology run still had all 41 device-incise diagnostics fail; the follow-up CPU-incision run below supersedes that tearing result.
- **Follow-up fix and verification:** `inciseOnlyTear` was declared but unused. It now bypasses the failing GPU split/incise commit and sends the GPU-marched triangle path through SOFA's CPU `InciseAlongEdgeList`, matching the updated Akshit reference route. Before incising, this route splits vertex-graze gaps and repeated-edge/vertex loops, then selects the longest simple connected edge walk.
  - Main integrated scene: [triangle_gpu_fem_constraint_tearing_incise_only.log](triangle_gpu_fem_constraint_tearing_incise_only.log) records exit code 0 over 60 steps and one successful 4-edge cut with 3 duplicated seam vertices. Their maximum separation reaches 0.0317 scene units by the 50th post-cut sample. The response CSV [triangle_gpu_constraint_incise_only_verify.csv](triangle_gpu_constraint_incise_only_verify.csv) has 27 active-contact samples after the cut (`t=0.055–0.190 s`), 1–4 contacts, positive summed normal impulse, converged CPU references in all 27, and maximum GPU correction error/tolerance ratio 0.897347.
  - Reduced-contact scene: [triangle_gpu_fem_constraint_tearing_reduced_incise_only.log](triangle_gpu_fem_constraint_tearing_reduced_incise_only.log) records a 30-edge out-and-back input reduced to 15 simple connected edges; SOFA duplicated 14 seam vertices (`reachedBorder=0`). The measured maximum pair separation grows from 0.0323 scene units at the first post-cut sample to 0.6104 by sample 50. Its response CSV [triangle_gpu_constraint_reduced_verify.csv](triangle_gpu_constraint_reduced_verify.csv) contains 18 active-contact samples (`t=0.065–0.150 s`) with 1–4 contacts, positive normal impulse, all CPU references converged, and maximum GPU correction error/tolerance ratio 0.26791.
  Both runs have no sparse-matrix/Cholesky errors, no SOFA `[ERROR]` lines, and no NaN position diagnostics. This establishes successful topological incision, seam opening under simulation, and active constraint response in these synthetic scenes. It does not establish realistic tissue behavior or repeated-tear robustness. Build log: [build_incise_only_fix.log](build_incise_only_fix.log).

Reproduce the follow-up in PowerShell from the SOFA root (run the build in an x64 Visual Studio developer environment):

```powershell
cmake --build out/build/gpu-fem --target SofaCUDA.UpdatedTearing --parallel 4
$env:SOFA_TEARING_VERBOSE = '1'
.\out\build\gpu-fem\bin\runSofa.exe --noautoload -l SofaCUDA.Core -l SofaCUDA.Component -l SofaCUDA.UpdatedTearing -l SofaGpuCollision -g batch -n 60 .\validation\integration\triangle_gpu_fem_constraint_tearing_reduced.scn *> .\validation\integration\triangle_gpu_fem_constraint_tearing_reduced_incise_only.log
$LASTEXITCODE
Remove-Item Env:\SOFA_TEARING_VERBOSE
```

For the main integrated scene, use `triangle_gpu_fem_constraint_tearing.scn` and write the log to `triangle_gpu_fem_constraint_tearing_incise_only.log` with the same command options. Its scene writes response checks to `triangle_gpu_constraint_incise_only_verify.csv`.
- A separate 10-step verbose run logged 10 `[post-response-FEM]` markers, one per step, from `t=0.005 s` through `t=0.050 s`. The exact log is `triangle_gpu_constraint_reduced_poststress_verbose.log`.
- The `CudaVec3d` constraint route is hybrid at its state boundary. `buildSystem()` reads free positions and the deformable matrix through host SOFA interfaces and uploads response inputs; `applyCorrection()` downloads per-vertex correction and applies it through the CUDA vector's host view. The stress-only FEM call then uses `x.deviceRead()` to sync corrected positions back to the GPU. Thus the integrated phase order is demonstrated, but the stronger “bulk stays on GPU through every phase” goal is not met by this response path yet.

### Earlier reduced-scene Nsight capture (10 steps)

Nsight Systems captured the 10-step `triangle_gpu_constraint_reduced_no_tear.scn` run. The key observation is that `TriangularFEMForceFieldOptimCudaVec3_addForce_kernel<double>` ran 20 times: once for the normal solver force pass and once for the post-response stress refresh on each of the 10 steps. It also recorded 10 `featureBasedProximityKernel` launches, 10 `computeObjectAabbsKernel` launches, 10 `broadPhaseCompactKernel` launches, and 3 `constraintTiledGaussSeidelKernel` launches (only three of the ten steps had active rows).

| Evidence | 10-step capture result |
|---|---:|
| Optim FEM addForce kernel | 20 instances |
| Feature-based narrow-phase kernel | 10 instances |
| Broad-phase AABB kernel | 10 instances |
| Broad-phase compact kernel | 10 instances |
| Constraint tiled solver kernel | 3 instances |
| H2D across the whole process | 2.696 MB / 181 calls |
| D2H across the whole process | 2.650 MB / 371 calls |
| D2D across the whole process | 0.285 MB / 39 calls |
| CUDA memset across the whole process | 13.993 MB / 218 calls |

Transfer totals include startup, scene setup, and teardown; they are not per-step or per-phase values. The raw Nsight report and CLI output are `results/triangle_reduced_poststress_10steps.nsys-rep` and `results/triangle_reduced_poststress_10steps_stats.txt`.

### Latest cross-scene Nsight capture (2026-12-09)

Fresh metrics-enabled profiles now cover animated GPU deformation, the 100×100 penalty/FEM workload, and the 150-step integrated constraint/FEM/tearing scene. Nsight Compute also measured nonzero SM active cycles in selected broad-phase, narrow-phase, penalty-response, FEM, constraint-response, and tearing kernels. Kernel launches, per-phase counts, aggregate transfers, limitations of the sampled GPU counters, and raw artifacts are documented in [`results/nsight_20261209/nsight_relevant_scenes_report.md`](results/nsight_20261209/nsight_relevant_scenes_report.md). Whole-process transfer totals show that the integrated constraint route remains hybrid; the report separates collision-pipeline byte counts from full-process traffic.

### Earlier baseline capture

The previous 30-step capture and 150-step contact-filter scene used the old `vertexFace` selection and the pre-response stress state. Those numbers remain in `results/triangle_integrated_30steps.nsys-rep` and `results/triangle_integrated_30steps_nsys_stats.txt` as historical baseline evidence; they do not include the additional post-response FEM kernel. Its 11 initial EE records were dropped by `vertexFace`, and the all-record `contactFilter="all"` experiment did not converge. The current reduced-contact scene and 10-step Nsight capture supersede those specific limitations.
## Important limitations found during verification

1. In the earlier GPU-topology run, the tearer's stage-7 split attempt did not commit a valid incision. The follow-up verification scene explicitly uses `inciseOnlyTear=true`; GPU stress/path detection feeds SOFA's CPU topology incision. This is consistent with allowing Akshit's CPU topology operation, but it must not be described as a fully GPU tearing commit.
2. The dense-grid narrow-phase path reported a capacity overflow in the 150-step run and fell back to exact all-pairs GPU contacts. That fallback preserves contact correctness but signals that the grid capacity/configuration should be revisited for larger or more severe contact sets.
3. This verifies one small planar triangular membrane (651 vertices, 1,200 triangles), one tool, and one configured tear. It does not establish realistic tissue mechanics, multi-tear robustness, scaling, or 60-FPS performance on representative anatomy.
4. The solver residual is within tolerance but close to it in the worst active sample. Keep the CSV with any claim about response accuracy; do not summarize it as exact equality.
5. `ruptureStress="0.08"` is tuned only to make the test tear after response rows become active. It is not a measured material failure threshold for tissue.
6. The reduced manifold constructs response rows for VF, FV, and EE feature types, but does not preserve every raw EE record; the all-record `contactFilter="all"` configuration still did not converge on the initial EE manifold. The follow-up CPU-incision run proves one successful topological cut and active post-tear response on this scene. The visual appearance of the opening, repeated tears, and broader topology/mass combinations still need validation.

## Artifacts

- 150-step run log: `triangle_gpu_fem_constraint_tearing_final.log`
- Per-contact response verification: `triangle_gpu_constraint_verify.csv` (in this `validation/integration` directory)
- 30-step profiling log: `triangle_integrated_30steps_nsys.log`
- Nsight Systems report: `results/triangle_integrated_30steps.nsys-rep`
- Nsight CLI summaries: `results/triangle_integrated_30steps_nsys_stats.txt`
- Scene timing/controller summary: `results/triangle_constraint_tearing_summary.txt`
- All-contact constraint-filter experiment: `triangle_gpu_fem_constraint_tearing_allcontacts_test.scn`, `triangle_allcontacts_test.log`, and `triangle_allcontacts_verify.csv` (failed convergence check; not the validation configuration).

- Reduced-feature scene: `triangle_gpu_fem_constraint_tearing_reduced.scn` (response + tear enabled).
- Post-topology mass synchronization rerun: `triangle_gpu_fem_constraint_tearing_reduced_massfix.log`; matching build output: `build_post_tear_mass_sync.log`.
- Stable no-tear response run: `triangle_gpu_constraint_reduced_no_tear.scn`, `triangle_gpu_constraint_reduced_no_tear.log`, and `triangle_gpu_constraint_reduced_no_tear_verify.csv`.
- Post-response run log: `triangle_gpu_constraint_reduced_poststress_verbose.log`.
- Updated Nsight report: `results/triangle_reduced_poststress_10steps.nsys-rep` and `results/triangle_reduced_poststress_10steps_stats.txt`.
