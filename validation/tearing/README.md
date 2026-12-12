# Combined CUDA FEM, collision, and tearing scene

This scene connects the existing BTP CUDA FEM and `SofaGpuCollision` pipeline
to Akshit's CUDA tearing implementation:

1. `BladeDriver` moves the CUDA knife state each animation step.
2. `GpuCollisionPipeline` runs the configured broad and narrow phases for the
   knife and tissue collision models.
3. `CudaContactPenaltyForceField` consumes the device contact data. It is
   attached inside `Tissue` so the tissue solver includes its contact forces.
4. `TriangularFEMForceFieldOptim<CudaVec3f>` computes elastic forces and
   publishes its device triangle-stress buffer.
5. `CudaTearingEngine` reads that stress buffer, detects a tear, computes a
   crack path, and updates the tissue topology. The FEM is reinitialized for
   the changed topology.

The solver and topology commit still involve SOFA host-side orchestration and
data synchronization. Rendering uses `CudaVisualModel` for the CUDA mechanical
states, following the CUDA-GL path used by Akshit's plugin. This integration
does not claim that every operation in the full time step stays on the GPU.

## Build

Run this in PowerShell from the SOFA checkout. It activates the x64 MSVC
environment and builds all three relevant targets:

```powershell
cmd.exe /d /s /c 'call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=amd64 -host_arch=amd64 && cmake --build out/build/gpu-fem --target runSofa SofaCUDA.Component SofaGpuCollision --parallel 4'
```

The build must use the same x64 Visual Studio environment used to configure
`out/build/gpu-fem`.

## Run with the GUI

```powershell
.\out\build\gpu-fem\bin\runSofa.exe --noautoload -l SofaGLFW -l SofaImGui -l SofaCUDA.Component -l SofaGpuCollision -g imgui .\validation\tearing\gpu_fem_collision_tearing.scn
```

`glfw` is the bare GLFW viewer and does not show playback controls. `SofaImGui`
provides the dockable GUI, including the play/pause, single-step, reset, and
simulation-time controls. In the SOFA window, use the play button to start the
knife trajectory; the scene opens paused with the tissue and tool visible. The
blade starts with its mesh tip at `y=8` (no initial jump), moves down to `y=5`,
then remains embedded at `y=5` to hold the cut open. The sheet has 101x71
vertices, uses one optimized CUDA FEM (`youngModulus=50000`), GPU penalty
stiffness `50000`, contact-area weighting for split vertices, and tear threshold
`10`. The full upper edge is anchored. Its CG solver uses 40 iterations with
`1e-5` tolerance and threshold for a more responsive interactive run.
The engine's `showFracturePath` overlay marks the cut after it is made. The scene
is capped at one successful tear so it remains easy to inspect.

The broad phase pads each object's AABB by `0.3`, matching the narrow-phase
contact distance `0.3`, so it does not cull a pair that is still within the
configured contact margin.

## Batch verification

```powershell
.\out\build\gpu-fem\bin\runSofa.exe --noautoload -l SofaCUDA.Component -l SofaGpuCollision -g batch -n 150 .\validation\tearing\gpu_fem_collision_tearing.scn *> .\validation\tearing\results\gpu_fem_collision_tearing_final_check.log
$LASTEXITCODE
```

The scene's per-frame host/reference stage audit is on by default. To reproduce
the audited correctness run (which checked 630,044 comparisons in this capture),
explicitly enable the full verifier:

```powershell
$env:SOFA_TEARING_STAGE_VERIFY = '1'
.\out\build\gpu-fem\bin\runSofa.exe --noautoload -l SofaCUDA.Component -l SofaGpuCollision -g batch -n 150 .\validation\tearing\gpu_fem_collision_tearing.scn *> .\validation\tearing\results\numerical_integrated_150.log
$code = $LASTEXITCODE
Remove-Item Env:\SOFA_TEARING_STAGE_VERIFY -ErrorAction SilentlyContinue
$code
```

To reproduce the separate batch-rate run without the per-frame audit:

```powershell
$env:SOFA_TEARING_STAGE_AUDIT = '0'
$env:SOFA_TEARING_STAGE_AUDIT_CALL = '0'
$env:SOFA_TEARING_STAGE_VERIFY = '0'
.\out\build\gpu-fem\bin\runSofa.exe --noautoload -l SofaCUDA.Component -l SofaGpuCollision -g batch -n 150 .\validation\tearing\gpu_fem_collision_tearing.scn *> .\validation\tearing\results\numerical_integrated_150_production.log
$code = $LASTEXITCODE
Remove-Item Env:\SOFA_TEARING_STAGE_AUDIT,Env:\SOFA_TEARING_STAGE_AUDIT_CALL,Env:\SOFA_TEARING_STAGE_VERIFY -ErrorAction SilentlyContinue
$code
```

The latest audited run on 2026-11-17 returned exit code `0`, completed 150
frames in `0.539936 s` (`277.811` batch steps/s), produced one tear at frame
43, and recorded 630,044 checked tearing-stage comparisons with zero
mismatches. Some verification rows were not checked. A separate run with the
per-frame stage audit disabled also exited `0`, produced one tear at frame 43,
and reported `304.817` batch steps/s (`0.492099 s`). Neither is interactive
GUI FPS or representative-tissue performance. See
[audited run](results/numerical_integrated_150.log),
[audit-off run](results/numerical_integrated_150_production.log), and the
[combined-scene Nsight report](results/nsight_integrated_tearing_report.md).

## Akshit-style visual comparison

To see the side-by-side CPU/GPU layout from Akshit's video, run:

```powershell
.\out\build\gpu-fem\bin\runSofa.exe --noautoload -l SofaGLFW -l SofaImGui -l SofaCUDA.Component -l SofaGpuCollision -g imgui .\validation\tearing\akshit_style_tearing.scn
```

This scene uses the CPU and CUDA sphere-contact fields from the supplied
tearing plugin and the same mirrored tissue/tool arrangement as its
`knife_compare.scn`. A 150-step batch run produced one tear on each side with
no FEM errors; see [akshit_style_tearing_check.log](results/akshit_style_tearing_check.log).
For interactive speed, both linear solvers are set to 40 iterations with
`1e-5` tolerance and threshold, and behavior-model wireframes are hidden. The
an earlier batch run measured 48.8 steps/s with one tear on each side and no
errors. Treat this as an older, separate visual-comparison scene result; its
rate is not the performance of the current single-sheet combined pipeline.
This is the visual comparison path; the single-sheet scene above retains the
project's `GpuCollisionPipeline` and `CudaContactPenaltyForceField` path.

## Repeated horizontal knife sweep

To see the blade descend into the sheet and then move smoothly back and forth
along X while the stress-driven tear detector remains enabled, run:

```powershell
.\out\build\gpu-fem\bin\runSofa.exe --noautoload -l SofaGLFW -l SofaImGui -l SofaCUDA.Component -l SofaGpuCollision -g imgui .\validation\tearing\gpu_fem_collision_tearing_horizontal.scn
```

`BladeDriver` starts the X sweep at 0.45 s with a 3-unit amplitude and a 3.6 s
period. The scene allows up to 10 successful tear events (`tearStepModulo=1`);
this is a safety cap for topology stability, while the tool keeps oscillating.
Compared with the one-event vertical baseline, this setup can extend the cut
over successive stress detections.

The checked 1000-step batch run exited `0` with 2 tear events and no `[ERROR]`,
`[FATAL]`, or NaN output. The post-tear topology had 14,009 triangles and 7,184
vertices, up from 14,000 triangles and 7,171 vertices. This confirms multiple
committed cuts in the scene; it does not establish tissue realism or the
60-FPS target. See [batch output](results/horizontal_sweep_batch.log).

## Vertical-in-view progressive incision

`gpu_fem_collision_tearing_vertical_growth.scn` is the vertical-only first
step before attempting another sweep. The blade stays upright in the viewport
and moves downward along world Y from `8` to `-3`; it has no X sweep. The tissue
is an XY sheet, so this path is in the sheet plane. That matches the supplied
Akshit `knife_demo_200x200.scn`, whose `BladeDriver` also moves the knife down
Y from `8` to `0`. A separate Z-normal press was tested; it contacts the sheet,
but does not advance the incision the way the reference scene does.

The scene fixes the **bottom** edge, as Akshit's reference does; the former
version fixed the top edge and could not start a cut at the free top border.
Its 201x141 grid keeps 0.1-unit spacing for a finer incision than the earlier
101x71 test mesh. The knife travels straight down world Y from 8 to -3 at
2.5 units/s, with no sideways sweep. It allows up to 100 tear events and
freezes tearing after the stroke and 0.5-second hold. `ruptureStress=25` is a
scene-specific tuning value; it is not Akshit's threshold or a tissue-material
calibration. The oblique camera makes out-of-plane motion visible, and the
engine's fracture-path overlay marks the most recent cut where the actual
opening is too narrow to see at this scale. The GPU broad/narrow collision
pipeline and `CudaContactPenaltyForceField` remain enabled. Run the visual scene
with:

```powershell
.\out\build\gpu-fem\bin\runSofa.exe --noautoload -l SofaGLFW -l SofaImGui -l SofaCUDA.Component -l SofaGpuCollision -g imgui .\validation\tearing\gpu_fem_collision_tearing_vertical_growth.scn
```

Two exact-scene 550-step batch runs before enabling the visual overlay exited
`0`, logged the straight Y path
from `8` to `-3`, and had no `[ERROR]` or `[FATAL]` lines. Both showed active
GPU contacts throughout (519 and 520 contact-stat samples; peak active contacts
2,378 and 2,339). Both increased topology from 56,000 triangles / 28,341
vertices: run 1 ended at 56,004 / 28,348 with 1 committed tear event; run 2
ended at 56,004 / 28,348 with 2 events. The number of events varies between
runs, so these results verify that the cut occurs and the mesh changes, but do
not establish deterministic or visually smooth growth. Logs:
[run 1](results/vertical_growth_final_1.log) and
[run 2](results/vertical_growth_final_2.log). The overlay/camera changes are
render-only; the same two logs validate the scene's physics parameters.

The tearing code can detect a device/host stage-11 path mismatch and latch its
host fallback; one of the two runs did so. That fallback kept the run alive,
but means this does not prove every tearing substage stayed on the GPU. Batch
verification checks trajectory, active contacts, topology growth, process
exit and error output; it cannot establish how the cut looks in the interactive
GUI. The final GUI result still needs visual confirmation.

## Parameters and limits

- `ruptureStress="10"` and `maxTearFrames="1"` are demonstration settings
  that produce one tear in this scene. The threshold has not been calibrated to
  brain tissue.
- The mesh is a regular sheet, not representative ventricular tissue.
- This run confirms the integrated collision-force-FEM-tearing path and a
  successful topology change. It does not establish tissue realism, robust
  tearing across scenes, Nsight transfer behavior, or the 60 FPS target.
- The contact field's `reportStats` is off in the GUI scene to avoid a line of
  console output on every contact-count change. Set it to `true` when diagnosing
  contact generation.
