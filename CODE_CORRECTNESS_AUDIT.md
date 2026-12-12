# GPU Integration Correctness Audit

Initial audit date: 2026-11-17  
Scope: the custom CUDA FEM, collision/contact, and tearing integration in this checkout. This is a targeted source and runtime audit, not a proof that every possible scene or mesh is bug-free.

## Follow-up audit — 2026-12-08

This follow-up rechecked the integrated plugin sources and the two GUI demo paths in this checkout. It does not constitute a line-by-line audit of upstream SOFA or exhaustive validation of every custom-plugin branch.

### Additional issues corrected

1. **CUDA visual topology cache invalidation** — `CudaVisualModel::handleTopologyChange()` now marks cached connectivity dirty for point-index changes, point additions/removals/renumbering, and triangle/quad additions, removals, moves, swaps, and renumbering. Previously several topology edits could leave the visual model using stale GPU connectivity.
2. **CPU incision crack visualization** — the updated tearer's `inciseOnlyTear` success path now prepares `showFracturePath` state even when verbose logging is off. The seam points are paired with their original vertices, reduced to seam-center points, sorted along the seam, and expanded into adjacent line segments. This corrects the misuse of SOFA `DrawTool::drawLines()` as a polyline API. The camera-facing overlay is diagnostic; it does not widen the physical opening.
3. **Misleading unused helper** — removed the unused `legacyMarchSemantics()` helper that produced warning C4505. The actual `SOFA_LEGACY_MARCH` behavior remains in the CUDA kernel call sites.
4. **Zero tangent contract** — both custom tear force-field classes explicitly implement an empty `addKToMatrix()` because they contribute no mechanical force or stiffness; they only update tear detection/topology. This makes the implicit-solver contract explicit.

### Fresh validation

- Rebuilt `runSofa`, `SofaCUDA.Component`, `SofaCUDA.UpdatedTearing`, and `SofaGpuCollision` in the existing Windows x64 Ninja build (exit code 0), rebuilt `SofaCUDA.UpdatedTearing` after the overlay correction (exit code 0), then rechecked all four targets (exit code 0, Ninja reported no work). Conversion and SOFA deprecation warnings remain in the updated tearing implementation and template-instantiated SOFA code; see `validation/integration/audit_scenes/final_all_targets_build.log`, `final_build.log`, and `final_overlay_offset_build.log`.
- Reran the integrated 651-vertex / 1,200-triangle scene for 150 steps after the final overlay change. Exit code 0, one successful CPU `InciseAlongEdgeList` cut at frame 90 (7-edge chain, 6 duplicate seam vertices), and two earlier short/grazing candidates safely skipped. No SOFA `[ERROR]` lines or NaN/non-finite diagnostics. Log: `validation/integration/audit_scenes/tearing_final_post_overlay_150.log`.
- The matching run generated 65 active GPU constraint-response verification rows. All 65 CPU reference solves converged; maximum GPU error / tolerance was 0.888483, maximum measured overlap was `6.48127e-6 m`, and every active row had positive normal impulse. CSV: `validation/integration/audit_scenes/triangle_gpu_constraint_final_verify.csv`.
- The same log contains 90 `[post-response-FEM]` refresh markers through the tear frame. Of the 65 active response rows, 60 occur at or after `t=0.45 s` (the single-incision frame) and all 60 CPU references converge. This supports the tested post-incision contact-response path; it is not evidence that every solver/tearing branch runs on every one of the 150 requested iterations.
- Reran the deformation scene for 100 batch steps and exported 12 mesh snapshots. All 2,623 positions remained finite; peak displacement was 0.4358 scene units and final mean displacement was 0.0342. The batch log had no `[ERROR]` line: `deformation_recheck_100.log`; snapshots: `deformation_recheck_state*.vtu`.
- Opened and inspected actual GUI captures: `validation/integration/audit_scenes/gui_deformation_maximized.png` and `gui_tearing_final_audit.png`. The deformation scene shows the moving probe and deformation. The tearing scene shows the tool, deformed membrane, seam markers, and small slit regions under magnification. The opening remains narrow and the membrane develops pronounced ripples; these are functional synthetic demonstrations, not visually or mechanically validated surgical tissue.

### Current limits that remain

- The triangular constraint-solver state/correction path synchronizes through host memory. The CPU also performs seed/path selection and SOFA's `InciseAlongEdgeList` topology mutation. Therefore the pipeline is integrated within a timestep, but not fully GPU-resident.
- The integrated tearing scene is a single thin 2-D membrane with zero gravity, a driven 3-D tool, one allowed tear, a tuned demonstration threshold, and no bending model. It proves the exercised path; it does not prove calibrated tissue mechanics, progressive/repeated-tear behavior, robustness across meshes/contact types, or 60 FPS on representative tissue.
- The GUI captures are not evidence of a wide physical gap. The overlay makes the cut location visible; actual post-cut opening remains small in this scene.
- Remaining compiler warnings should be cleaned up before moving to a newer SOFA release. In particular, `computeTriangleBarycoefs` is deprecated and several `double`/`size_t` to `float`/`int` conversions remain. They did not fail this build, but they have not been proven harmless for all inputs.

## Defects corrected

1. **Narrow-phase fallback policy** — `GpuCollisionNarrowPhase::endNarrowPhase()` had a low-pair-count branch that always submitted pairs to SOFA's CPU `BVHNarrowPhase`, even when `allowCPUFallback="false"`. It now follows the setting. With fallback disabled, it finalizes an empty base pass and emits a one-time warning that the frame has no narrow-phase contacts. With fallback enabled, the prior CPU behavior remains.
2. **Tearing verification totals** — `printStageVerifyReport()` printed `TOTAL 0 0 / ALL STAGES IDENTICAL` because it never accumulated per-stage values. It now sums checked/mismatched counts and distinguishes unchecked stages from checked stages that match.
3. **CUDA Graph timing events** — the tearing detect prefix was timed with events crossing the legacy and graph streams, and unchecked timing errors could put invalid values in the report. Graph timing now brackets graph work on the graph stream; K3 is bracketed on its own stream after the seed readback. Failed/non-finite/negative event samples report zero and produce one diagnostic instead of propagating invalid numbers. Graph-prefix and K3 timings are summed for the reported total.
4. **Host-latched endpoint initialization** — six endpoint locals could be read before assignment when the host endpoint search failed. They now start at the seed position; the existing `ok=false` indicates that the endpoints are invalid and prevents their use as a valid fracture path.
5. **Split failure diagnostic format** — the format string expected more values than were passed, which could print bogus values on an error path. It now matches the values supplied.
6. **CPU pick/direction microbenchmark** — the compiler could remove the direction calculation because its result was never observed. Its checksum is now reported outside the timed loop, keeping the measured work observable.

## Validation performed

- Built `runSofa`, `SofaCUDA.Component`, and `SofaGpuCollision` with the existing `out/build/gpu-fem` Ninja build.
- Ran `validation/tearing/gpu_fem_collision_tearing.scn` for 150 batch steps with `SOFA_TEARING_STAGE_VERIFY=1`: exit code 0, 150 steps completed, one tear event, no split error, no CUDA event timing warning, and 630,044 checked comparisons with zero mismatches. Full log: [`validation/tearing/results/fix_audit_integrated_150.log`](validation/tearing/results/fix_audit_integrated_150.log).
- Ran `validation/penalty-response/scenes/contact_100x100_stats.scn` for 100 steps: exit code 0; the log reported CUDA response batches of 624, 46, and 0 contacts/active contacts as the tool moved through and away from contact. Full log: [`validation/penalty-response/results/fix_audit_contact_100x100.log`](validation/penalty-response/results/fix_audit_contact_100x100.log).
- Rebuilt the current targets (Ninja reported no work required), then reran the 150-step combined collision/contact/FEM/tearing scene on 2026-11-17: exit code 0, one tear at frame 43, and 630,044 checked stage comparisons with zero mismatches; some verifier rows were not checked. See [`validation/tearing/results/numerical_integrated_150.log`](validation/tearing/results/numerical_integrated_150.log).
- Repeated the combined scene with the per-frame stage audit disabled: exit code 0, one tear at frame 43, and 304.817 batch steps/s. This run retains other reporting/limited checks and is still a batch synthetic workload, not interactive performance. See [`validation/tearing/results/numerical_integrated_150_production.log`](validation/tearing/results/numerical_integrated_150_production.log).
- Captured fresh Nsight Systems and Nsight Compute data for the combined scene on 2026-11-17. The Nsight Systems trace contains CUDA work from collision, contact response, FEM, mechanical-vector, and tearing kernels plus H2D/D2H/D2D copies. Nsight Compute snapshots record one contact-force and one FEM-force launch's geometry/occupancy/throughput. See [`validation/tearing/results/nsight_integrated_tearing_report.md`](validation/tearing/results/nsight_integrated_tearing_report.md).
- Reran the separate 100 x 100 CPU/GPU benchmark for 5,000 steps. Both processes exited 0; the measured scene-level rates were 42.2199 CPU and 488.422 CUDA steps/s (11.57x), with NVML device-wide utilization averaging 0.004% and 32.36%, respectively. This is a separate synthetic benchmark, not the combined tearing scene. See [`validation/penalty-response/results/cpu_gpu_comparison_report.md`](validation/penalty-response/results/cpu_gpu_comparison_report.md).

## Limits of this result

- The tearing verification run checks the comparison gates that were exercised by this scene. The log marks some stages “not checked” because that run did not execute their verification path. The `630,044` total is therefore **not** a claim that every tearing stage and all inputs were exhaustively compared.
- These runs do not establish numerical validity for all mesh sizes, degenerate triangles, simultaneous/multiple contacts, repeated tears, out-of-memory conditions, or arbitrary CUDA failures. Nor do they establish realistic tissue material accuracy or 60 FPS on representative surgical scenes.
- Full correctness still needs a parameterized regression suite (contact/no-contact, fallback enabled/disabled and below/above GPU threshold, degenerate geometry, multiple/repeated tears, CPU-vs-GPU force/state comparisons, and varied mesh sizes), plus memory/race checking under Compute Sanitizer. This audit fixes the concrete defects found and records the current evidence; it does not certify every branch in the entire SOFA framework.
