# Mid-term project presentation: GPU-based tissue simulation in SOFA

**8-minute deck | 9 slides | about 45–60 seconds per slide**

> **Status refresh (2026-11-17):** this outline was drafted before Akshit's tearing plugin was integrated. Scope, progress, and plan slides are updated here; use `GPU_INTEGRATION_SUMMARY.md` and its linked Nsight report for current run evidence.

> Replace bracketed items on Slide 1 with the correct course and supervisor details before presenting. The repository and notes available here do not verify those names/details.

---

## Slide 1 — Project and team

### GPU-based integration of FEM and collision detection for real-time tissue simulation

- **Course:** [course code and title]
- **Student:** [your name, roll number]
- **Faculty supervisor:** [name]
- **Mentor / collaborator:** [name(s), if applicable]
- **Framework:** SOFA; CUDA implementation
- **Scope:** GPU simulation integration (project brief section 1.1), including integration of the supplied CUDA tearing component

**Talk track:** The project aims to support endoscopic neurosurgery training by simulating deformable brain tissue and tool interaction in SOFA. My part focuses on integrating the existing GPU FEM and collision components into a coherent per-step simulation path.

---

## Slide 2 — Problem statement

- CPU-based simulation stages and repeated CPU↔GPU copies limit real-time performance.
- Existing student work provides GPU elastic-force computation (Purushottam) and GPU collision detection (Arfin), developed and tested as separate components.
- **Project problem:** connect these stages so bulk mesh state and force/contact data can stay on the GPU through simulation steps.
- **Target:** physically plausible tissue deformation and tool contact at interactive rates; 60 FPS is the project goal, not yet demonstrated.

**Talk track:** A useful integration must do more than enable two CUDA components independently: data should pass from deformation through collision processing and contact-force computation without bulk state being copied to the CPU between those stages.

---

## Slide 3 — Starting point: existing GPU components

- **GPU FEM (Purushottam):** `TriangularFEMForceFieldOptim` computes internal elastic forces and their differential (`addForce()` / `addDForce()`) for the solver.
- **GPU collision work (Arfin):** GPU collision-detection components provide candidate/contact computation.
- These components had been exercised separately; this project’s first task was to connect them in a SOFA scene and simulation loop.
- The FEM forces are internal material forces; they are not contact response.

**Suggested visual:** two separate boxes labeled “GPU FEM” and “GPU collision”, both feeding into “integration work”.

**Talk track:** The similarly named `addForce()` methods belong to different force fields. Purushottam’s FEM force field models tissue elasticity. The separate contact penalty force field computes forces caused by tool–tissue contact.

---

## Slide 4 — What one integrated simulation step does

1. SOFA advances the animation loop and solver on the CPU.
2. FEM evaluates tissue internal elastic forces on CUDA.
3. GPU broad phase uses device positions to find potentially interacting model pairs from their padded axis-aligned bounds.
4. GPU narrow phase checks surface features and produces contact data on the device.
5. CUDA contact penalty force field adds contact forces; the solver assembles FEM, contact, and other force contributions and updates motion.

**Key distinction:** CPU orchestration remains; bulk mesh positions, contact data, and force accumulation use GPU-resident data in the configured path. Small model-pair metadata may cross stages on the CPU.

**Talk track:** Broad phase cheaply rejects model pairs whose bounds cannot meet. Narrow phase checks likely surface contacts. Contact response then contributes a separate force term to the solver, alongside FEM internal forces.

---

## Slide 5 — Progress: GPU-resident collision path

- Added GPU object-AABB computation from live device position buffers.
- Broad phase tests the bounds on the GPU and uses configurable padding matched to contact distance.
- Configured direct-device positions and feature-based proximity for narrow phase.
- Contact buffers remain on the GPU for the configured path (`copyContactsToHost=false`, `proximityKeepContactsOnDevice=true`).
- Kept explicit CPU fallback for mixed/non-CUDA collision models; the demonstration scene disables fallback.

**Talk track:** The broad phase works on object-level bounds to limit work. The narrow phase uses surface-feature proximity to determine contacts. This avoids routinely copying full position arrays and contact lists back to the CPU in this scene’s CUDA path.

---

## Slide 6 — Progress: contact response and FEM integration

- Wired `CudaContactPenaltyForceField` to the CUDA tissue and tool mechanical states.
- It consumes device contact data and accumulates equal-and-opposite penalty forces into the CUDA force vectors.
- Its `addDForce()` provides the contact-force differential used by the implicit solver.
- `GpuCollisionPipeline::computeCollisionResponse()` is intentionally empty: it bypasses SOFA’s generic CPU ContactManager response path. The separate CUDA force field supplies the response during solver force assembly.
- Guarded FEM’s debug force `hostRead()` behind `SOFA_CUDA_FEM_FORCE_DEBUG_DUMP`; normal runs no longer perform that debug readback each step.

**Talk track:** Contact response is present. The empty pipeline hook means the generic CPU response path is skipped, not that collisions have no effect. FEM stiffness and contact penalty are distinct force contributions assembled for solving motion.

---

## Slide 7 — Progress: combined GPU scene and evidence

- Added `validation/tearing/gpu_fem_collision_tearing.scn` to run GPU collision detection, CUDA penalty response, CUDA FEM, and Akshit's CUDA tearing engine together.
- Built `runSofa`, `SofaCUDA`, and `SofaGpuCollision` with Visual Studio 2022 x64 and CUDA 13.4.
- The combined scene completed 150 batch steps, made one tear at frame 43, and the enabled tearing-stage audit reported 630,044 checked comparisons with zero mismatches (some stages were not checked).
- With the per-frame stage audit disabled, the same scene completed 150 steps at 304.8 reported batch steps/s and still produced one tear; this is not GUI FPS.
- Fresh Nsight Systems trace observed broad/narrow collision, contact response, FEM, mechanical-state, and tearing CUDA kernels in the same process; it also recorded H2D, D2H, and D2D transfers.
- Separate 100 x 100 CPU/GPU benchmark: 5,000 steps in 118.43 s CPU vs 10.24 s CUDA (11.57x scene-level speedup); both processes exited 0.

**Talk track:** The combined scene and profiler show co-use of the components; the audit checks exercised tearing stages against its reference calculations. The separate CPU/GPU benchmark measures a different scene. Neither establishes accuracy for surgical tissue, haptic feedback, or the 60 FPS target on a representative interactive workload.

---

## Slide 8 — End-of-semester deliverable

- A reproducible SOFA/CUDA simulation path combining GPU FEM, broad/narrow collision, penalty contact response, and the integrated tearing engine for deformable tissue–tool interaction.
- Bulk simulation arrays kept GPU-resident across these stages where supported; CPU remains responsible for SOFA scheduling and limited orchestration/metadata.
- Demonstrated correctness and measured performance on documented representative scenes, with transfer and timing costs reported.
- Target: stable interactive performance, aiming for at least 60 FPS on a representative workload.
- **Outside current scope:** haptic-device integration unless added to the agreed project scope.

**Talk track:** The final deliverable is an integrated and measured simulation, not just a successful build. The 60 FPS number is an objective to validate and optimize against realistic scene sizes.

---

## Slide 9 — Plan to completion

1. Validate on representative tissue/tool geometry and material parameters; the current sheet and tear threshold are demonstration settings.
2. Expand collision and tearing regressions to varied geometry, sustained/multiple contacts, repeated tears, and degenerate/failure cases; run Compute Sanitizer.
3. Investigate CPU/GPU FEM trajectory drift and validate mechanics against independent reference data.
4. Profile and optimize the measured costs and transfers on realistic scenes; test GUI rendering and haptics if available.
5. Report performance, numerical behavior, and limitations with reproducible scenes and hardware/software details.

**Talk track:** The main remaining work is validation and performance characterization on representative workloads, then optimization based on profiling. The smoke test is not enough to claim the target has been met.

---

## Accuracy notes for Q&A

- **Is integration complete?** The combined smoke-scene path exists and runs. Validation and performance work on realistic meshes remain; therefore, the project is not fully complete.
- **Is all computation on the GPU?** No. CUDA performs the configured FEM, broad/narrow collision, and penalty-force work on GPU-resident arrays. SOFA’s animation/solver orchestration remains CPU-side, with limited metadata exchange and possible synchronization. Do not claim zero CPU↔GPU transfers across the entire SOFA loop without profiling evidence.
- **Is contact response present?** Yes, through `CudaContactPenaltyForceField`. Its force contribution is separate from FEM’s internal elastic force contribution.
- **Is 60 FPS achieved?** Not established for a representative interactive workload. The 100 x 100 batch comparison is not GUI FPS; the combined tearing-scene profiled/unprofiled numbers are synthetic and audit-instrumented.
- **What is left?** Representative-mesh validation, broader correctness testing, FEM drift investigation, and performance work. Tearing is integrated and demonstrated, but not exhaustively validated.
