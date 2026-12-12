# Claude Code Context Handover: SOFA GPU Simulation BTP

**Workspace:** `D:\OneDrive\Documents\SEM7\BTP\sofa`  
**Date refreshed:** 17 November 2026  
**Audience:** Claude Code taking over this repository and project discussion.

## 1. Project Overview & Tech Stack

The B.Tech project is about real-time GPU simulation of deformable tissue in SOFA for endoscopic neurosurgery practice, within project-definition section **1.1 GPU-based simulation**. This handover was prepared before Akshit's tearing plugin was integrated, so its statements that tearing is out of scope and the 100x100 contact path is the only integration are historical. Current authoritative code audit, combined-scene results, memory-flow analysis, and Nsight evidence are in [`GPU_INTEGRATION_SUMMARY.md`](GPU_INTEGRATION_SUMMARY.md), [`GPU_CALL_FLOW_DETAILED.md`](GPU_CALL_FLOW_DETAILED.md), and [`validation/tearing/results/nsight_integrated_tearing_report.md`](validation/tearing/results/nsight_integrated_tearing_report.md).

The repository is a SOFA source checkout identifying as version `26.06.99` (development line). It uses C++/CUDA, CMake/Ninja, Visual Studio 2022 x64, CUDA Toolkit 13.4, SOFA's `SofaCUDA`, and a custom in-tree `SofaGpuCollision` plugin. The configured target is CUDA architecture 89; the machine used in prior benchmark notes has an NVIDIA GeForce RTX 4050 Laptop GPU. The active CMake preset is `gpu-fem` in `CMakeUserPresets.json`.

The project goal is to combine CUDA FEM, GPU collision detection, contact response, and state update so bulk mesh/state data can remain on the GPU through a simulation step. SOFA still schedules and orchestrates components on the CPU. Do not describe the system as having no CPU work or proven zero CPU-GPU transfers.

## 2. Current Goal

The current user request is to refresh documentation and numerical evidence after integrating Akshit's CUDA tearing plugin. `BTP_GPU_Integration_Explanation.md` is the professor-facing technical overview; this handover describes the current code, evidence, constraints, and remaining validation.

The demonstrated milestone is: one SOFA scene combines GPU broad/narrow collision detection, CUDA penalty contact response, CUDA FEM, and Akshit's CUDA tearing engine. The 150-step run produced one tear and the Nsight Systems trace observed the corresponding CUDA kernels and H2D/D2H/D2D traffic. SOFA still orchestrates on the CPU, topology edits are host-assisted, and the measured run is not transfer-free.

Critical scope distinction: the active validation path computes **penalty response** itself from GPU proximity contacts. It does **not** consume force values or multipliers from Arfin's separate iterative response implementation. That force handoff is still outstanding if the agreed project interface must use Arfin's output. Confirm with the professor/Arfin whether penalty response is acceptable for the integration milestone.

## 3. What Has Been Done So Far

Chronological summary:

- Built the SOFA checkout on Windows with VS 2022 x64, Ninja, CUDA 13.4, and `CMAKE_CUDA_ARCHITECTURES=89`. Earlier CMake issues included Eigen path, Ninja/compiler environment, x86/x64 developer prompt mismatch, and CUDA's MSVC preprocessor requirement; the working preset now includes the needed setup.
- Integrated an in-tree `SofaGpuCollision` plugin and registered it through `applications/plugins/CMakeLists.txt` after SofaCUDA.
- Wrapped SOFA's collision lifecycle with `GpuCollisionPipeline`. It dispatches broad phase followed by narrow phase. `computeCollisionResponse()` is empty by design: response is computed by `CudaContactPenaltyForceField::addForce()` during SOFA's solver force pass, not through SOFA's generic host-side ContactManager path.
- Broad phase reads CUDA model positions and runs object AABB reduction/overlap on GPU. The compact possible-model-pair metadata is returned for SOFA's CPU model graph.
- Narrow phase uses the CUDA dense-grid/feature-proximity backend. In the integrated scenes it takes direct device positions, retains contact records on the GPU, and does not publish a full host contact array.
- Added `CudaContactPenaltyForceField`, which consumes GPU contacts and scatters equal-and-opposite contact forces directly into CUDA force vectors. It also supplies an implicit contact stiffness derivative in `addDForce()`.
- Reused Purushottam's `TriangularFEMForceFieldOptim` CUDA `addForce()` / `addDForce()` implementation. Guarded its optional full force-vector debug readback under `SOFA_CUDA_FEM_FORCE_DEBUG_DUMP`; normal integrated builds leave that host transfer disabled.
- Added synthetic validation scenes, controlled contact cases, a visual animated probe scene, and measurements. The detailed numbers are in `validation/penalty-response/results/deformation_force_report.md`.
- Built SofaImGui from the public SofaGLFW `release-v26.06` tag to get an ImGui-based GUI. The old CMake cache kept `SOFAGLFW_GIT_TAG=master`, so it needed a one-time explicit override. The tracked GUI CMake file now pins the matching release and removes the obsolete `addCameraIfRequired()` call from fetched SofaImGui source; the scene supplies an `InteractiveCamera`.
- Integrated Akshit's CUDA tearing implementation into the same scene as the project collision pipeline, CUDA penalty response, and Purushottam's CUDA FEM. The GUI scene has been run with playback controls; the latest user-provided recording showed the previous flicker was gone.
- Refreshed combined-scene validation and Nsight profiling on 2026-11-17: one tear at frame 43; 630,044 checked tearing-stage comparisons with zero mismatches (some rows not checked); GPU kernels from collision, response, FEM, mechanical vectors, and tearing plus measurable transfers.
- Refreshed the separate CPU/GPU 100 x 100 benchmark for 5,000 steps: both children exited 0; 42.2199 CPU vs 488.422 CUDA steps/s (11.57x scene-level speedup). NVML device-wide utilization averaged 0.004% for CPU and 32.36% for CUDA.
- The 150-step combined scene also completed with per-frame stage audit disabled: exit 0, one tear, 304.817 batch steps/s. The audited run's 277.811 steps/s is retained separately as verification evidence; neither rate is interactive FPS.
- Created `BTP_GPU_Integration_Explanation.md` for the professor-facing technical explanation.

### Files changed or added

Tracked source edits:

- `applications/plugins/CMakeLists.txt` — adds `SofaGpuCollision` after `SofaCUDA`.
- `applications/plugins/SofaCUDA/Component/src/SofaCUDA/component/solidmechanics/fem/elastic/CudaTriangularFEMForceFieldOptim.inl` — makes the force-vector CPU debug dump optional and off by default.
- `applications/guis/CMakeLists.txt` — pins SofaGLFW to `release-v26.06` and patches the obsolete camera-helper call in fetched SofaImGui source.

New plugin tree (currently untracked in Git):

- `applications/plugins/SofaGpuCollision/CMakeLists.txt`
- `applications/plugins/SofaGpuCollision/src/SofaGpuCollision/` including `GpuCollisionPipeline.{h,cpp}`, `GpuCollisionBroadPhase.{h,cpp}`, `GpuCollisionNarrowPhase.{h,cpp}`, `CudaContactPenaltyForceField.{h,cpp}`, `GpuPipelineProfiling.{h,cpp}`, `GpuCollisionBackend.h`, `cuda/GpuCollisionBackend.cu`, and `cuda/detail/*.cuh`.
- `applications/plugins/SofaGpuCollision/src/SofaGpuCollision/init.cpp` registers the four active components listed below.

Scenes, test/diagnostic artifacts, documents, and build output are also untracked. Relevant project artifacts include:

- `applications/plugins/SofaCUDA/scenes/benchmarks/less_triangles_gpu_collision.scn`
- `validation/penalty-response/scenes/` (including `animated_gpu_deformation.scn`, 50x50/100x100/200x200 scaling scenes, contact controls, and tool geometry variants)
- `validation/penalty-response/run_validation.ps1`, `README.md`, and `results/`
- `GPU_INTEGRATION_SUMMARY.md`, `BTP_Midterm_Presentation.md`, `BTP_GPU_Integration_Explanation.md`
- `out/` build tree, including `out/build/gpu-fem/sofaimgui-build.log`

Do not `git clean`, reset, overwrite, or delete the untracked files: this workspace has substantial user/project work and build artifacts. No commit has been created.

## 4. Current Working Code/State

### Active built plugin components

`applications/plugins/SofaGpuCollision/CMakeLists.txt` compiles these active implementation files:

```cmake
${SOFAGPUCOLLISION_SOURCE_DIR}/init.cpp
${SOFAGPUCOLLISION_SOURCE_DIR}/GpuCollisionBroadPhase.cpp
${SOFAGPUCOLLISION_SOURCE_DIR}/GpuCollisionNarrowPhase.cpp
${SOFAGPUCOLLISION_SOURCE_DIR}/GpuCollisionPipeline.cpp
${SOFAGPUCOLLISION_SOURCE_DIR}/GpuPipelineProfiling.cpp
${SOFAGPUCOLLISION_SOURCE_DIR}/CudaContactPenaltyForceField.cpp
${SOFAGPUCOLLISION_SOURCE_DIR}/cuda/GpuCollisionBackend.cu
```

`init.cpp` registers:

```cpp
registerGpuCollisionBroadPhase(factory);
registerGpuCollisionNarrowPhase(factory);
registerGpuCollisionPipeline(factory);
registerCudaContactPenaltyForceField(factory);
```

The animated scene's key collision settings are:

```xml
<GpuCollisionPipeline skipGpuBoundingTrees="true" />
<GpuCollisionBroadPhase enableGPU="true" allowCPUFallback="false"
                        useObjectAabbCulling="true" testGpuModelBoxes="false" />
<GpuCollisionNarrowPhase enableGPU="true" allowCPUFallback="false"
                         useDenseGrid="true" useDirectDevicePositions="true"
                         minGPUPairCount="1" useFeatureBasedProximity="true"
                         contactDistance="0.05" copyContactsToHost="false"
                         proximityKeepContactsOnDevice="true" />
```

The current `validation/penalty-response/scenes/animated_gpu_deformation.scn` uses `FreeMotionAnimationLoop` and the GPU constraint response:

```xml
<GpuContactConstraintSolver name="gpuConstraints" response="gpu"
    deformableCudaState="@Tissue/dofs"
    deformableSurface="@Tissue/CollisionSurface/dofs"
    deformableLinearSolver="@Tissue/linearsolver"
    deformableOdeSolver="@Tissue/odesolver"
    rigidState="@Tool/rigid" rigidSurface="@Tool/Surface/dofs"
    rigidLinearSolver="@Tool/linearsolver" rigidOdeSolver="@Tool/odesolver"
    friction="0.15" contactDistance="0.05" contactFilter="reduced" />
```

The previous penalty version is preserved as `animated_gpu_deformation_penalty.scn`; it contains `CudaContactPenaltyForceField` and is not the scene to use when demonstrating constraint response.

In that preserved penalty scene, `CudaContactPenaltyForceField::addForce()` obtains device pointers and calls the penalty backend without host vector accessors:

```cpp
const void* devicePositions1 = x1.getValue().deviceRead();
const void* devicePositions2 = x2.getValue().deviceRead();
void* deviceForce1 = force1.deviceWrite();
void* deviceForce2 = force2.deviceWrite();
backend::accumulateContactPenaltyForces(
    config, firstId, secondId,
    deviceForce1, deviceForce2,
    deviceVel1, deviceVel2,
    devicePositions1, devicePositions2,
    d_reportStats.getValue() ? &stats : nullptr,
    diagnostic);
```

For the preserved penalty scene, the law in `cuda/detail/ContactForces.cuh` is, for depth \(\delta=d_c-d\):

\[
F=\max(0,k\delta-cv_n),\quad \mathbf F_1=-F\mathbf n,\quad \mathbf F_2=+F\mathbf n.
\]

The contact feature's barycentric weights distribute this force to triangle vertices. The force is summed with FEM and other force contributions; it is not a separate post-FEM position displacement.

The CUDA FEM implementation in `CudaTriangularFEMForceFieldOptim.inl` uses device memory for its force and tangent calls:

```cpp
TriangularFEMForceFieldOptimCuda3f_addForce(
    x.size(), f.deviceWrite(), x.deviceRead(), v.deviceRead(), triState.deviceWrite(),
    triInfo.deviceRead(), nbTriangles, gpuTriangleInfo.deviceRead(), gamma, mu);
```

The CUDA mechanical-object implementation includes device vector operations and integration kernels. In the current constraint deformation scene, SOFA's CPU-side animation loop and ODE/linear-solver components orchestrate free motion; `GpuContactConstraintSolver` computes contact constraints/response with its GPU backend. Do not claim the whole timestep or all constraint data are GPU-resident: the triangular `CudaVec3d` constraint route stages matrix/state/correction through host interfaces.

### Additional code present but NOT active/built as plugin components

Files including `GpuTissueSolver.cpp`, `GpuContactConstraintSolver.cpp`, `GpuResidencyChecker.cpp`, `GpuRigidMapping.cpp`, `GpuKinematicRigidController.cpp`, `GpuPipelineBenchmarkController.cpp`, and `TetrahedronCutter.cpp` are present under the plugin tree. They are not listed in `SofaGpuCollision/CMakeLists.txt`'s `SOURCE_FILES` and are not registered in `init.cpp`; no current validation scene instantiates them. Do not claim these components run in the validated pipeline.

### SofaImGui build state

`applications/guis/CMakeLists.txt` now contains `GIT_REF release-v26.06`; the CMake cache is set to `SOFAGLFW_GIT_TAG=release-v26.06`. Configure needed the explicit PowerShell argument below once because the existing cache held `master`:

```powershell
cmake --preset gpu-fem '-DSOFAGLFW_GIT_TAG:STRING=release-v26.06'
```

The build completed and `out/build/gpu-fem/bin/SofaImGui.dll` and `runSofa.exe` exist. The build log contains warnings (including an initial `vswhere.exe` warning from `VsDevCmd.bat`) but the last build linked SofaImGui successfully. The combined tearing scene was subsequently launched with ImGui playback controls and visible simulation output.

```powershell
.\out\build\gpu-fem\bin\runSofa.exe --noautoload -l SofaGLFW -l SofaImGui -l SofaCUDA.Component -l SofaGpuCollision -g imgui .\validation\tearing\gpu_fem_collision_tearing.scn
```

## 5. Next Immediate Steps

Prioritized:

1. **Confirm response-interface scope:** current scene uses CUDA penalty response and does not consume Arfin's separate iterative response output. Resolve with the supervisor/Arfin if that exact handoff is required.
2. **Expand correctness coverage:** test varied collision geometry, fallback threshold branches, repeated/multiple tears, degenerate inputs, solver stability, and CUDA memory/race behavior (Compute Sanitizer).
3. **Investigate FEM drift:** the prior 100-step CPU/GPU position comparison diverges; establish causes/tolerance before claiming long-run numerical equivalence.
4. **Use representative geometry/materials and workload:** test anatomical tissue/tool geometry, sustained contacts, GUI rendering, and haptics if available. Current rates are synthetic batch throughput only.
5. **Optimize measured costs:** the current Nsight reports show measurable transfers and a relatively costly indexed-triangle preparation kernel. Profile the normal interactive workload and optimize after correctness checks.

To rebuild from an x64 Visual Studio Developer PowerShell in the repo root:

```powershell
cmake --preset gpu-fem
cmake --build out/build/gpu-fem --target runSofa SofaCUDA.Component SofaGpuCollision --parallel 4
```

The validation bundle also builds its requested targets and runs three controlled 100-step contact cases:

```powershell
powershell -ExecutionPolicy Bypass -File .\validation\penalty-response\run_validation.ps1
```

Or skip compilation after targets are built:

```powershell
powershell -ExecutionPolicy Bypass -File .\validation\penalty-response\run_validation.ps1 -SkipBuild
```

The script uses the VS 2022 `Community` developer command path configured on this machine. Adjust that path only if the local VS installation differs.

## 6. Known Edge Cases/Constraints

- **Penalty versus iterative constraints:** different contact-response methods. Current validated scene is penalty-based. No Arfin response output is consumed.
- **CPU still participates:** SOFA scheduling, collision-model references/pair metadata, iterative solver control, selected tearing decisions, and topology commits use the CPU. Nsight confirms H2D/D2H/D2D traffic for the combined run; it does not attribute every copy to an exact source call.
- **One timestep is multiple kernels:** GPU broad phase, narrow phase, contact force, FEM force/tangent, and vector/update operations are multiple launches in a SOFA timestep, not a single fused CUDA kernel.
- **Fallback flags:** tested scenes set GPU enabled and CPU fallback disabled; mixed/non-CUDA models or other scene settings can take different paths. Preserve and inspect runtime backend logs.
- **Diagnostics change the path:** contact counters, `WriteState`, `hostRead()` FEM dump, and CPU/GPU comparisons read back or synchronize. They validate behavior but should not support normal-path FPS claims.
- **Model limitations:** flat triangular membrane, no explicit bending stiffness, no anatomical material/geometry reference, and no validated haptic loop. Tearing is integrated but one tear and checked stages are demonstrated; it is not exhaustively validated.
- **Performance claim:** the latest separate 10,000-vertex / 19,602-triangle benchmark ran at 488.422 CUDA batch steps/s for 5,000 steps (42.2199 CPU steps/s). This is an 11.57x scene-level comparison, not proof of 60 FPS on realistic anatomy or an interactive/haptic setup.
- **Numerical discrepancy:** reported 100-step CPU/GPU FEM comparison reached max per-node L2 position error 0.0493845 scene units (RMS component error 0.000793858). Needs investigation; CPU/GPU agreement itself is not physical validation.
- **Validation evidence:** the 17 Nov refreshed active-contact vs zero-stiffness position comparison gives node 0 z=-0.00673984 vs -0.000995889 at t=0.04 and a max per-node L2 difference of 0.01288535 at t=0.09. The FEM force-increment table in `deformation_force_report.md` is from an earlier temporary instrumentation run, not this refresh. The current 5,000-step CPU/GPU benchmark records both process exit codes as 0.
- **Build tree is local state:** `out/` is untracked and contains dependencies/build outputs. Avoid cleaning it unless explicitly necessary; current CMake cache already has the `release-v26.06` SofaGLFW tag.
- **Git state:** there are uncommitted source changes and many untracked project/build artifacts. Preserve them; do not reset/clean. Review `git status --short` before edits.

## Related documents

- Professor explanation: `BTP_GPU_Integration_Explanation.md`
- Prior integration summary: `GPU_INTEGRATION_SUMMARY.md`
- Midterm slide outline: `BTP_Midterm_Presentation.md`
- Validation report: `validation/penalty-response/results/deformation_force_report.md`
- Latest CPU/GPU benchmark: `validation/penalty-response/results/cpu_gpu_comparison_report.md`
- Latest combined-scene Nsight report: `validation/tearing/results/nsight_integrated_tearing_report.md`
- Latest source/runtime correctness audit: `CODE_CORRECTNESS_AUDIT.md`
- Validation instructions: `validation/penalty-response/README.md`
