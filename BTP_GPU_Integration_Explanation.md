# GPU Simulation Integration: Project Explanation

**Prepared:** 5 November 2026; status and numerical evidence refreshed 17 November 2026  
**Project scope:** Project definition section 1.1, GPU-based simulation. This explanation began as documentation of the GPU FEM + collision/contact work and includes measurements from the separate 100×100 scene. Tearing was integrated later. The current combined-scene status is in [`GPU_INTEGRATION_SUMMARY.md`](GPU_INTEGRATION_SUMMARY.md), the tearing call-flow extension is in section 11 of [`GPU_CALL_FLOW_DETAILED.md`](GPU_CALL_FLOW_DETAILED.md), and the combined-scene profile is in [`validation/tearing/results/nsight_integrated_tearing_report.md`](validation/tearing/results/nsight_integrated_tearing_report.md). Do not treat the 100×100 measurements below as measurements of the combined tearing scene.

## 1. Short summary

The project combines three simulation jobs in one SOFA timestep:

1. Detect possible tool–tissue contacts using GPU broad and narrow phases.
2. Turn detected contacts into contact forces on the GPU using a penalty law.
3. Add these forces to the tissue's CUDA FEM forces, solve for motion, and update the CUDA mechanical state.

The demonstrated scene uses CUDA-resident tissue and tool states. The expensive per-vertex work—collision geometry processing, FEM force/tangent evaluation, contact-force accumulation, and CUDA mechanical-vector operations—is dispatched to the GPU. SOFA still runs the timestep and solver control flow on the CPU, and small amounts of metadata or scalar results may be exchanged with the host. Therefore describe this as **an end-to-end GPU simulation path with CPU orchestration and device-resident bulk state**, not as a system with no CPU work or absolutely no CPU–GPU transfers.

The response currently used by the validated scene is **GPU penalty response**. It calculates a penalty force from the GPU contact records; it does not take force values or Lagrange multipliers from Arfin's separate iterative response implementation. That implementation is not wired into the validated scene.

## 2. Physics in the simulation

### 2.1 Tissue as a deformable mesh

The tissue is represented by mesh vertices and triangles. Each vertex has position \(\mathbf{x}_i\), velocity \(\mathbf{v}_i\), and mass. The triangular FEM model calculates internal elastic forces when the mesh is displaced from its rest shape. In continuum notation, the internal force is the derivative of the elastic energy \(W\):

\[
\mathbf{f}_{\mathrm{int}} = -\frac{\partial W}{\partial \mathbf{x}}.
\]

For the whole mesh, the motion equation is:

\[
M\ddot{\mathbf{x}} = \mathbf{f}_{\mathrm{int}} + \mathbf{f}_{\mathrm{contact}} + \mathbf{f}_{\mathrm{external}}.
\]

Here \(M\) is the mass matrix. In the scene, the tool is moved by a prescribed kinematic trajectory, while the tissue responds dynamically. During a force evaluation, SOFA accumulates the FEM, contact, and other force contributions into the system force. The FEM does not wait for a separate “contact deformation” stage: it evaluates the current deformed state as part of the same solver step.

The solver is implicit Euler with a conjugate-gradient linear solver. In simplified form, it solves for the next velocity using the current forces and the linearized stiffness, then advances position:

\[
\mathbf{v}_{n+1} \approx \mathbf{v}_n + \Delta t\,\mathbf{a}_{n+1}, \qquad
\mathbf{x}_{n+1} = \mathbf{x}_n + \Delta t\,\mathbf{v}_{n+1}.
\]

For the selected `CudaVec3f` mechanical state, SOFA's CUDA mechanical-object implementation provides device vector operations and integration kernels. The CPU still controls the SOFA solver loop and convergence decisions; the dot-product/reduction results used by iterative solvers are scalar values, rather than full mesh arrays.

**Model limit:** `TriangularFEMForceFieldOptim` here is a triangular membrane formulation. This validation scene is not a validated 3D brain model and does not establish realistic tissue bending mechanics.

### 2.2 Collision detection: broad phase then narrow phase

**Broad phase** cheaply filters object pairs. For each CUDA collision model, the implementation can reduce its device-resident vertex positions to an axis-aligned bounding box (AABB). GPU overlap tests reject pairs whose boxes cannot touch. The result is a short list of possible SOFA collision-model pairs. The CPU-side SOFA layer still holds the model objects and pair metadata.

**Narrow phase** examines the actual triangle surfaces for those possible pairs. In the demonstrated scene, the GPU dense-grid path and feature-based proximity tests look for vertex–face and edge–edge closest features within the contact distance. It writes contact records—including feature indices, closest-point weights, normal and separation—to a GPU buffer.

This is geometric detection: it answers **where the surfaces are close or overlapping**. It does not, by itself, deform the tissue.

### 2.3 Contact response: penalty forces

The active scene uses a penalty method. Let \(d\) be the signed separation along the contact direction and \(d_c\) the contact distance. Contact is active when \(d < d_c\). The penetration/proximity depth is:

\[
\delta = d_c - d.
\]

With stiffness \(k\), damping \(c\), contact normal \(\mathbf{n}\), and relative normal velocity \(v_n=(\mathbf{v}_2-\mathbf{v}_1)\cdot\mathbf{n}\), the implemented magnitude is:

\[
F = \max\left(0,\; k\delta - c v_n\right), \qquad
\mathbf{F}_1=-F\mathbf{n},\quad \mathbf{F}_2=+F\mathbf{n}.
\]

The pair forces are equal and opposite. Barycentric/contact-feature weights distribute each force to the triangle vertices that own the contact point. The scene enables surface-normal-aware side handling so a crossed surface is pushed back out instead of being pushed farther through. The implicit force derivative (`addDForce`) is also computed from the active contact set for the solver's stiffness linearization.

Penalty response and constraint response are separate algorithms. The older validated scene uses `CudaContactPenaltyForceField`; the newer integrated constraint scene uses Arfin's `GpuContactConstraintSolver`, which builds contact rows, solves for multipliers/impulses, and corrects motion. The constraint solver does not feed forces into the penalty field; each scene selects one response path.

## 3. One SOFA timestep, from start to next state

This is a sequence of multiple CUDA kernel launches within a single SOFA timestep, not one monolithic CUDA kernel.

```mermaid
flowchart TD
    A[SOFA animation loop begins timestep] --> B[Update kinematic tool trajectory]
    B --> C[SOFA collision pipeline gathers model references on CPU]
    C --> D[GPU broad phase: device positions to AABBs, overlap to candidate pairs]
    D --> E[Small candidate model-pair metadata returned to SOFA]
    E --> F[GPU narrow phase: triangle proximity and contact records]
    F --> G[Contact records remain in GPU buffer]
    G --> H[Solver force pass]
    H --> I[CUDA contact kernel adds penalty forces to CUDA force arrays]
    H --> J[CUDA FEM kernels add internal forces and tangent products]
    I --> K[Implicit Euler / CG solver orchestration]
    J --> K
    K --> L[CUDA mechanical-vector kernels update velocity and position]
    L --> M[Next timestep; optional rendering/diagnostic readback]
```

More detail:

1. `GpuCollisionPipeline::init()` collects the SOFA collision models and links the selected intersection, broad-phase, and narrow-phase components. `GpuSubCollisionPipeline::computeCollisionDetection()` runs the phases in order.
2. `GpuCollisionBroadPhase::endBroadPhase()` passes device-position pointers to `computeBroadPhasePairsFromDevicePositions()`. The CUDA backend computes object bounds and pair overlaps. SOFA receives the compact potential model-pair list so its CPU-side component graph can continue processing.
3. `GpuCollisionNarrowPhase::endNarrowPhase()` extracts CUDA surface/topology handles, selects the configured GPU proximity path, and leaves proximity contacts in the device buffer when `proximityKeepContactsOnDevice="true"` and `copyContactsToHost="false"`.
4. During SOFA's force evaluation, `CudaContactPenaltyForceField::addForce()` resolves the matching surface IDs and passes device pointers for positions, force vectors, and (when enabled) velocities to `accumulateContactPenaltyForces()`. It does not fetch the full contact list to the CPU.
5. `TriangularFEMForceFieldOptim<CudaVec3f>::addForce()` computes elastic internal forces through CUDA. In the implicit solve, its `addDForce()` supplies the stiffness-times-displacement contribution. The contact field's `addDForce()` supplies the contact stiffness contribution.
6. The CUDA mechanical-object kernels provide vector operations and state integration; `MechanicalObjectCudaVec3f_vIntegrate()` is the CUDA integration entry point. The CPU directs the solver iterations and receives scalar convergence values.

The net solver force is the sum of contributions:

\[
\mathbf{f}_{\mathrm{net}} = \mathbf{f}_{\mathrm{int}} + \mathbf{f}_{\mathrm{contact}} + \mathbf{f}_{\mathrm{external}}.
\]

The solver uses this force and the corresponding tangent contributions to calculate the next state. This is the relationship between collision response and Purushottam's FEM: contact force changes the net load; the FEM and solver convert the deformed configuration and net load into a new tissue state.

## 4. Main files and functions

| File | Role in the demonstrated path |
|---|---|
| `validation/penalty-response/scenes/animated_gpu_deformation.scn` | Visual synthetic demo: CUDA FEM tissue, moving 3D probe, GPU collision detection, and `GpuContactConstraintSolver` with `response="gpu"`. |
| `validation/penalty-response/scenes/animated_gpu_deformation_penalty.scn` | Preserved penalty-response version of the same visual demo, for comparison and reproducing the older penalty-path Nsight capture. |
| `applications/plugins/SofaGpuCollision/src/SofaGpuCollision/GpuCollisionPipeline.cpp` | SOFA integration point. `GpuSubCollisionPipeline::computeCollisionDetection()` invokes broad then narrow phase; `computeCollisionResponse()` is intentionally empty. The penalty scene responds in its force pass, while the current constraint scene uses `FreeMotionAnimationLoop` and `GpuContactConstraintSolver`. |
| `.../GpuCollisionBroadPhase.cpp` | `GpuCollisionBroadPhase::endBroadPhase()` prepares collision-model entries, calls the device-position broad-phase backend, and maps returned pair indices back to SOFA model references. |
| `.../cuda/detail/BroadPhaseLegacy.cuh` | CUDA AABB reduction and overlap kernels, including `computeObjectAabbsKernel`, `broadPhaseCompactKernel`, and `computeBroadPhasePairsFromDevicePositions()`. |
| `.../GpuCollisionNarrowPhase.cpp` | `GpuCollisionNarrowPhase::endNarrowPhase()` selects the narrow-phase backend and retains GPU contacts under the scene's settings. |
| `.../cuda/detail/DenseGrid.cuh` | CUDA dense-grid construction and feature-based proximity/contact generation kernels. |
| `.../CudaContactPenaltyForceField.cpp` | Penalty-scene component: `addForce()` consumes device contacts and accumulates contact force; `addDForce()` contributes the contact stiffness derivative to the implicit solve. |
| `.../cuda/detail/ContactForces.cuh` | Penalty-scene kernels: one thread per contact evaluates the penalty law and scatters equal/opposite force to triangle vertices; also contains contact tangent kernels. |
| `applications/plugins/SofaCUDA/Component/src/SofaCUDA/component/solidmechanics/fem/elastic/CudaTriangularFEMForceFieldOptim.inl` | CUDA `addForce()` and `addDForce()` entry points for Purushottam's optimized triangular FEM implementation. They use `deviceRead()`/`deviceWrite()` for the working arrays. |
| `applications/plugins/SofaCUDA/Component/src/SofaCUDA/component/statecontainer/CudaMechanicalObject.cu` | CUDA vector kernels, including `MechanicalObjectCudaVec3f_vIntegrate()` for state integration. |
| `applications/plugins/SofaGpuCollision/CMakeLists.txt`, `.../init.cpp` | Build source list and register the components that can actually be instantiated in the demonstrated plugin. |

The `GpuCollisionPipeline::computeCollisionResponse()` being empty does **not** mean a scene using `GpuContactConstraintSolver` has no response. The GPU constraint solver is invoked through `FreeMotionAnimationLoop` after free motion and collision detection; it builds contact constraints, solves for multipliers, and applies corrections. The separate penalty scene instead gets response from `CudaContactPenaltyForceField::addForce()` during the force pass.

## 5. What work is part of this integration

### Prior component work

- **Purushottam:** CUDA triangular FEM force and differential-force implementation. In the demonstrated scene, it computes internal force and the elastic tangent contribution; it does not detect tool–tissue contact.
- **Arfin:** GPU collision-detection work and the integrated `GpuContactConstraintSolver` constraint-response path used by the current deformation scene. The CUDA penalty force field remains a separate response method in the preserved penalty scene.

### Penalty path and constraint path

- Connected SOFA's animation/collision lifecycle to the GPU broad- and narrow-phase components.
- Configured collision detection to use CUDA positions directly, retain proximity contacts on the device, and avoid the normal per-frame full contact/mesh readback path.
- The preserved `animated_gpu_deformation_penalty.scn` uses a CUDA penalty force field that consumes device contacts and writes forces into CUDA mechanical force vectors; the solver combines these with FEM forces.
- The current `animated_gpu_deformation.scn` uses `FreeMotionAnimationLoop` plus `GpuContactConstraintSolver response="gpu"`. The solver consumes the retained GPU contacts, solves normal/friction constraints, and applies the contact correction to the tool/tissue state alongside CUDA FEM free motion.
- Added diagnostic scenes and measurements that show active contact affects motion, and that FEM internal forces become nonzero after deformation.

### Scope boundary to say clearly

The penalty version remains a separate response method and is not an adapter for Arfin's iterative response output. The current deformation scene now selects the integrated `GpuContactConstraintSolver` route. Its code path and transfer limitations are described in the integration documentation; do not present the historical penalty-scene measurements as measurements of the current constraint scene.

**Update (2026-12-08):** `GpuTissueSolver` and `GpuContactConstraintSolver` are included in `SofaGpuCollision` and registered. The new scene [`validation/integration/triangle_gpu_fem_constraint_tearing_reduced.scn`](validation/integration/triangle_gpu_fem_constraint_tearing_reduced.scn) runs triangular CUDA FEM, GPU collision detection, Arfin's constraint response, post-response Optim FEM stress refresh, and Akshit's updated `CudaVec3d` tearer together. `contactFilter="reduced"` has VF/FV/EE code paths; the captured no-tear run records EE and VF+EE cases, not a separate FV record. All 26 active no-tear response samples converged against the CPU reference. The low-threshold direct-GPU-topology run exposed and fixed a UniformMass point-index issue but its device incision attempts failed. A follow-up wired the previously unused `inciseOnlyTear` route to use SOFA's CPU `InciseAlongEdgeList`, as in Akshit's updated path, after removing disconnected and out-and-back sections. In a 60-step run, one 15-edge connected incision duplicated 14 seam vertices; the seam gap increased from 0.0323 to 0.6104 scene units over 49 steps. Eighteen later active-contact samples had converged CPU references and positive normal impulse. There were no sparse-matrix/Cholesky errors or SOFA errors. This proves one topological cut that opens over time, followed by active response in the synthetic scene; GUI review and repeated tearing remain to validate. The response route stages state/matrix/correction through host interfaces, so it is not fully device-resident. See [`validation/integration/SOURCE_INTEGRATION_AND_RESPONSE_COMPARISON.md`](validation/integration/SOURCE_INTEGRATION_AND_RESPONSE_COMPARISON.md) and [`validation/integration/triangle_pipeline_verification.md`](validation/integration/triangle_pipeline_verification.md) for details.

## 6. Evidence and what it proves

### Code-path evidence

In the validated scenes, the narrow phase sets `useDirectDevicePositions="true"`, `copyContactsToHost="false"`, and `proximityKeepContactsOnDevice="true"`; broad phase has `enableGPU="true"` and `allowCPUFallback="false"`. FEM and response use CUDA mechanical states and device accessors. This demonstrates the intended no-bulk-mesh-readback path in the source/configuration for those CUDA model pairs.

The C++ pipeline still uses the CPU to schedule SOFA components, maintain model-pair references, and run the generic solver's iteration/convergence control. Small pair metadata and scalar reductions can cross the CPU–GPU boundary. The older 100×100 scene was not traced for transfers in this document. A later Nsight Systems capture of the combined tearing scene records H2D, D2H, and D2D activity; see its profile report. Neither source inspection nor that aggregate profile proves every copied payload or zero transfers.

### Behavioral evidence

`validation/penalty-response/results/deformation_force_report.md` records a 10-step active-contact vs zero-stiffness position comparison, regenerated on 17 November. At \(t=0.04\), node 0's z position was `-0.00673984` with contact stiffness 1000 and `-0.000995889` with stiffness 0 (an additional `-0.00574395` scene units in the active-contact case). By \(t=0.09\), the maximum per-node L2 difference between runs was `0.01288535` scene units. This supports that contact response changes tissue motion. The report also contains an older, temporary FEM force-increment diagnostic: its instrumented force measurements were not re-collected in this latest run. Gravity and the small setup also contribute to deformation.

### Throughput evidence

The latest separate CPU/GPU comparison used the synthetic `100 x 100` tissue grid (10,000 vertices, about 19,602 triangles) and 5,000 batch steps on an NVIDIA GeForce RTX 4050 Laptop GPU. CPU SOFA reported 118.428 s (42.2199 steps/s); the CUDA scene reported 10.2371 s (488.422 steps/s), an 11.57x scene-level speedup. Both child processes exited 0. NVML whole-device utilization averaged 0.004% (CPU run) and 32.36% (CUDA run). These are not measurements of the combined tearing scene, and batch steps/s do not equal interactive FPS. Full results and caveats: [`cpu_gpu_comparison_report.md`](validation/penalty-response/results/cpu_gpu_comparison_report.md).

### Numerical comparison and limits

The earlier 100-step CPU/GPU FEM trajectory comparison reached a maximum per-node L2 position difference of `0.0493845` scene units (global RMS component error `0.000793858`). This is a consistency check against the CPU implementation, not a tissue-accuracy measurement. The combined tearing scene now has a separate Nsight Systems trace; the trace records both GPU kernels and measurable host/device transfers. Neither result establishes anatomical accuracy or 60 FPS on a representative interactive workload.

## 7. Current progress and remaining project work

**Two runnable combined scenes:** the earlier penalty scene instantiates GPU collision detection, CUDA penalty response, CUDA FEM, and the original `CudaTearingEngine`; it completed 150 batch steps and produced one tear. The updated constraint scene instantiates GPU collision detection, Arfin's constraint response, Puru's triangular CUDA FEM, post-response stress refresh, and Akshit's updated tearer. Its 60-step no-tear run converged against the CPU reference for all 26 active-contact samples; Nsight Systems shows the detection, response, and FEM kernels in that run. The follow-up `inciseOnlyTear` run completed 60 steps, incised a 15-edge connected path (14 duplicated seam vertices), and had 18 active post-tear contact samples with converged CPU references. The 100 x 100 benchmark measures the earlier collision/contact/FEM configuration, not tearing.

**Update (2026-12-08):** Arfin's `GpuContactConstraintSolver`, Puru's `CudaVec3d` triangular FEM, and Akshit's updated `SofaCUDA.UpdatedTearing` co-run in the integrated constraint scene. The 10-step Nsight capture records 20 Optim FEM force-kernel launches (10 normal force passes and 10 stress-only refreshes), 10 feature-proximity launches, 10 AABB and 10 broad-phase compaction launches, and 3 constraint Gauss-Seidel launches. Whole-process transfers are 2.696 MB H2D, 2.650 MB D2H, and 0.285 MB D2D; these totals include setup/teardown, not per-phase data. The reduced contact path has VF/FV/EE code paths, but does not retain every raw contact. The follow-up `inciseOnlyTear` route now proves one successful 15-edge CPU incision and 18 post-tear active-contact samples with converged CPU references. GUI opening quality and repeated tearing still need validation. See [`validation/integration/SOURCE_INTEGRATION_AND_RESPONSE_COMPARISON.md`](validation/integration/SOURCE_INTEGRATION_AND_RESPONSE_COMPARISON.md) for evidence and bounds.

**Still needed for a stronger project result:**

- Confirm with the supervisor whether CUDA penalty response is acceptable for this milestone; the current scene does not consume Arfin's separate iterative-response output.
- Run on representative tissue geometry/material parameters and measure sustained interactive performance, including rendering and haptics if available.
- Investigate the long-run CPU/GPU FEM drift and validate the mechanical model against a suitable reference.
- Expand tearing validation to repeated tears, varied meshes, and degenerate/failure cases; the current single-tear scene is not exhaustive.
- Interpret Nsight transfer totals cautiously: the combined-scene profile includes initialization and a topology-changing tear, and does not attribute every transfer to a source function.

## 8. Suggested explanation to the professor

> “I have two integrated synthetic paths. The earlier scene uses CUDA penalty contact. The newer scene combines GPU broad/narrow detection, Arfin's constraint response, Puru's triangular CUDA FEM, and Akshit's updated tearer. Its no-tear validation converges against the CPU reference for the reduced feature manifold, and post-response FEM stress is refreshed before tear detection. I fixed the mass-row issue after topology changes and wired `inciseOnlyTear` to call SOFA's CPU `InciseAlongEdgeList` on a cleaned GPU-marched path. The 60-step test produced one 15-edge incision with 14 duplicated seam vertices; their separation grew to 0.6104 scene units after 50 steps. The following 18 active-contact samples had converged CPU reference solves. Nsight confirms GPU kernels and whole-process transfers. The response path uses host staging, and visual realism and repeated tearing still need validation.”

If asked whether Arfin's constraint response is active, answer: **“It is active in the newer `triangle_gpu_fem_constraint_tearing_reduced.scn`; the older profiled penalty scene still uses `CudaContactPenaltyForceField`. The follow-up run made one successful CPU topology incision and then recorded 18 active-contact samples with converged CPU reference solves. I still need GUI review of the opening and repeated-tear validation.”**

## Files used for the reported evidence

- Visual demo: `validation/penalty-response/scenes/animated_gpu_deformation.scn`
- Controlled response/deformation measurements and throughput/CPU-GPU comparison: `validation/penalty-response/results/deformation_force_report.md`
- Validation instructions and controlled contact cases: `validation/penalty-response/README.md`, `validation/penalty-response/run_validation.ps1`
- Existing integration summary: `GPU_INTEGRATION_SUMMARY.md`
