# 10-Minute BTP Presentation: Slidewise Explanation and Talk Track

The talk tracks below match the speaker notes embedded in the PowerPoint. The explanation under each slide is preparation context, not extra speech. The allotted times add up to exactly 10 minutes; rehearse the spoken section and keep the explanation for questions.

## Slide 1: Project and scope (0:30)

### What this slide means

Introduce the BTP, course, supervisor, and collaborators. Define your work as integrating CUDA FEM, GPU collision/contact, and tearing in SOFA. The small flow graphic is a topic map, not a literal ordering of kernels.

### What to say

Good morning. I’m Sankalp Omkar, presenting my BTP for COD492, supervised by Prof. Rahul Narain, with Purushottam, Arfin, and Akshit as technical collaborators. After mid-sem, my work focused on connecting CUDA finite-element forces, GPU collision and contact, and the tearing plugin within one SOFA simulation. I’ll show the control flow, the memory handoffs, the profiler evidence, and what remains.

**Transition:** First, the integration problem.

## Slide 2: Problem statement (0:50)

### What this slide means

GPU FEM and GPU collision previously existed as separate components. The project needed a connected timestep where the output of detection feeds contact response and deformation, while limiting avoidable bulk-data round trips. Sixty FPS remains a target, not an established result.

### What to say

The target is real-time, physically plausible tissue deformation and tearing in SOFA. At the start, GPU FEM and GPU collision had been tested as separate components. If each component copies the mesh to the GPU, computes, and copies it all back before the next stage, data movement can erase the benefit. The integration goal is to connect detection, contact loading, elastic forces, solver updates, and tearing in one SOFA timestep. The 60 FPS target has not yet been established on a representative interactive tissue scene.

**Transition:** At mid-sem, I was still reading the starting code.

## Slide 3: Mid-sem starting point (0:50)

### What this slide means

Your work began after mid-sem. Before then, you had mainly read Purushottam’s CUDA FEM. After mid-sem, you integrated GPU collision, FEM, response, and Akshit’s updated tearing path. Distinguish the older penalty scene from the newer constraint-response scene. A missing-mass-row failure after topology updates is fixed and the reduced scene now completes 60 steps without matrix/Cholesky errors; visible progressive tearing with sustained contact still needs validation.

### What to say

At mid-sem, I had mainly read Purushottam’s CUDA FEM code; my implementation work began afterward. Purushottam’s component supplies triangular FEM force and tangent calculations. Arfin’s work supplies GPU broad- and narrow-phase collision detection, and his constraint solver supplies a separate response method. Akshit’s updated plugin supplies stress-driven tear selection and mesh splitting. I connected these in a new triangular scene using a reduced VF/FV/EE contact manifold. The older penalty scene remains available as a separate response path.

**Transition:** Here is the full timestep at a high level.

## Slide 4: Integrated timestep (0:50)

### What this slide means

SOFA controls animation, collision-model dispatch, implicit-solver iterations, and topology. CUDA kernels compute bounds, narrow contacts, forces, FEM terms, vector operations, and tearing stages. Pair-list dispatch and topology edits create explicit host/device boundaries; this is a hybrid connected path, not one kernel or a transfer-free path.

### What to say

SOFA begins the timestep on the CPU, updates the tool pose, and dispatches collision models. CUDA computes bounds and broad-phase candidates. The compact model-pair list returns to SOFA for dispatch, then GPU narrow phase evaluates surface features and creates contact data. During the implicit solve, CPU code controls the iterations while CUDA computes contact and FEM force terms and operates on solver vectors. Tearing consumes FEM stress and runs device stages; SOFA then commits the changed topology on the host. So the components are connected within one timestep, but CPU orchestration and synchronization remain part of the design.

**Transition:** The next slide spells out the CPU and GPU responsibility phase by phase.

## Slide 5: Qualitative control-flow evidence (0:45)

### What this slide means

Use the table row by row: host model-pair dispatch after GPU broad phase; GPU feature contacts kept device-side in this scene; CPU solver control with CUDA force/tangent/vector kernels; and CUDA tearing stages followed by SOFA’s host topology commit. It shows how stage outputs reach the next stage, while preserving the actual handoffs.

### What to say

This table makes the integration qualitative. In broad phase, SOFA supplies model objects, CUDA computes bounds and candidate pairs, and the compact pair IDs return for host dispatch. In narrow phase, CUDA tests the selected indexed surfaces and keeps detailed contacts on the device in this scene. The CPU controls the implicit solver, while CUDA contact, FEM, and vector kernels calculate the force and tangent work. For tearing, CUDA processes stress and split buffers, but SOFA owns the topology commit and rebuild. The result is one connected flow with specific host handoffs, not independent demos.

**Transition:** The next slide shows which data live in which memory and what the profiler counted.

## Slide 6: GPU memory residency and transfers (0:45)

### What this slide means

Bulk CUDA arrays use device global memory; kernels use shared memory or registers/local storage only for temporary work. The source passes device pointers between CUDA operations where configured, including device-resident detailed contacts. The combined 150-step Nsight trace recorded 33.576 MB D2H, 24.453 MB H2D, and 39.875 MB D2D across startup, steps, and the topology-changing tear. These totals are not phase- or payload-attributed and do not isolate copy time, so they confirm transfers occurred but do not by themselves establish their runtime cost.

### What to say

The mesh state, collision workspaces, contact records, FEM stress, and tearing buffers use GPU global memory for their CUDA operations. Shared memory and registers are temporary kernel scratch, not storage for the whole tissue. Source code passes device pointers between GPU phases where supported, and this scene keeps detailed contacts on the device. Nsight still recorded about 33.6 megabytes device-to-host, 24.5 host-to-device, and 39.9 device-to-device for the complete run, including setup and the tear. The trace does not assign every copy to a phase or payload, or isolate its time. So I can say the configured CUDA stages reuse device data without deliberate full-mesh staging between them; the measured totals alone do not show whether copies dominate runtime.

**Transition:** With that dataflow established, I’ll explain how contact becomes tissue deformation.

## Slide 7: Contact response, FEM, and solver (1:10)

### What this slide means

Narrow phase produces feature IDs, interpolation weights, a normal, and a gap. Penalty contact turns penetration into a repulsive force. FEM adds elastic restoring forces: stretching pulls back toward rest shape; compression resists shortening. The implicit solver combines forces. During CG, addDForce(dx) estimates tangent force changes for trial displacements; it does not itself move the tissue. The current contact response is penalty-based.

### What to say

Detection produces a contact record, not a force. It identifies the surface features, their interpolation weights, a normal, and the gap. The CUDA penalty field applies a repulsive load when the gap is smaller than the contact distance; the load increases with penetration and acts oppositely on the two surfaces. FEM adds internal elastic force. Stretching pulls the deformed mesh toward its rest shape; compression resists shortening and pushes outward. The implicit solver combines contact, internal, and external forces. During conjugate gradient, trial displacement dx is used by addDForce to estimate a force change for the linearized solve. Once the solver converges, state kernels update positions and velocities. This scene uses penalty response; Arfin’s constraint response remains future work.

**Transition:** The FEM stress from that deformation feeds the tearing path.

## Slide 8: Tearing integration (0:55)

### What this slide means

The stress-driven path selects a seed using threshold and K1–K5, traces neighboring triangles, splits/incises the mesh, then commits topology through SOFA. One tear occurred at frame 43 in a 150-step combined run. That proves the tearing path was invoked with collision and FEM, but not robust growth or visual stability. The crack walk is sequential, and topology mutation is host-side.

### What to say

Tearing follows FEM stress calculation. The plugin applies its threshold and K1–K5 selection stages, then traces adjacent triangles to form a crack path. Split and incise stages alter the mesh, after which SOFA commits the new topology and updates dependent components. In the combined synthetic scene, one tear occurred at frame 43 of 150 steps. This shows Akshit’s tearing path ran with GPU collision and FEM in one scene. It does not establish smooth progressive growth, repeatability, or post-tear visual stability. Also, the crack walk is sequential rather than massively parallel, and the topology commit is on the host.

**Transition:** Nsight provides independent evidence that the GPU kernels launched.

## Slide 9: Nsight kernel evidence (1:00)

### What this slide means

The 17 November Nsight Systems trace counted kernels in broad and narrow phase, penalty response, FEM, solver vectors, and tearing. Launch counts are workload observations, not one-per-frame measures; CG differential-force kernels repeat. Nsight Compute occupancy and launched-thread counts refer to sampled launches, not whole-run utilization or simultaneous threads. The numerical audit checked 630,044 comparisons with zero mismatches, but some stages were not checked. The capture predates later code changes.

### What to say

These counts come from Nsight Systems for the combined 150-step synthetic run. It observed CUDA launches in broad phase, narrow phase, contact response, FEM, solver vectors, and tearing. They are execution counts, not one launch per phase per frame: contact ran only when pairs were active, while differential-force kernels repeated during solver iterations. Nsight Compute profiled individual contact and FEM launches; its thread counts and occupancy are not whole-run GPU utilization. The companion audit reported 630,044 checked comparisons with zero mismatches, although some stages were not checked. This is runtime evidence for GPU use and limited parity checks, not proof of complete physical correctness. The capture is from 17 November, so the latest code needs a fresh profile.

**Transition:** I separately checked the legacy CPU deformation scene and a different batch benchmark.

## Slide 10: Visual and numerical cross-checks (0:55)

### What this slide means

The legacy sofa_og test is CPU Vec3 FEM with stock penalty contact; its peak displacement near 0.169 scene units at 1.2 s verifies that the old CPU scene deforms, not that CUDA FEM ran there. The 11.57× result is a separate 100×100 CPU/CUDA batch test over 5,000 steps, not GUI FPS or the combined tearing scene. The legacy build was Debug.

### What to say

I also created a CPU-only deformation scene in the original SOFA checkout. The tissue moved under tool contact, reaching about 0.169 scene units of maximum displacement at 1.2 seconds before relaxing as the tool retracted. That validates the legacy CPU scene, not Purushottam’s CUDA FEM. The 11.57-times speedup is from a separate 100 by 100 batch benchmark over 5,000 steps. It is not GUI frame rate and not a benchmark of the combined tearing pipeline. The old checkout test used a Debug build. These checks support specific claims about deformation and batch performance, but not the 60 FPS target or tissue realism.

**Transition:** Taken together, here is the current status against the deliverable.

## Slide 11: Deliverable status (0:45)

### What this slide means

The integrated synthetic paths are demonstrated separately: an earlier scene uses CUDA penalty response, while the newer triangular scene combines GPU collision detection, Arfin’s constraint response, Purushottam’s CUDA FEM, post-response stress refresh, and Akshit’s updated tearer. The post-topology mass-row issue is fixed. The follow-up CPU-incision route now produces one 15-edge connected cut with 14 duplicated seam vertices. The seam gap grows to 0.6104 scene units by 50 steps after the cut, and 18 active-contact samples after incision have converged CPU reference solves. GUI appearance and repeated tear growth, representative tissue/material calibration, and interactive performance remain open.

### What to say

Two synthetic paths are demonstrated. The older scene combines GPU collision, CUDA penalty response, CUDA FEM, and the earlier tearer. The newer constraint scene combines GPU collision detection, GPU constraint response, Puru’s CUDA FEM, post-response stress refresh, and Akshit’s updated tearer; Nsight sees the relevant kernels, and the 60-step no-tear run converges against its CPU reference. I fixed the missing-mass-row failure and wired the CPU incision route to use a cleaned connected crack path. In the latest 60-step run, SOFA duplicated 14 seam vertices and their measured separation grew to 0.6104 scene units; the constraint solver then recorded 18 active-contact samples with converged CPU references. I still need to review the appearance in the GUI and validate repeated tearing, representative tissue, calibrated mechanics, and interactive 60 FPS.

**Transition:** I’ll close with the order of the remaining work.

## Slide 12: Plan to completion (0:45)

### What this slide means

Prioritize correctness: validate successful incisions and sustained contact response after topology changes; broaden VF/FV/EE and solver regression, compare the constraint and penalty paths on matched scenes, and run memory/race checks. Finally test representative tissue, profile the latest code, and optimize measured bottlenecks.

### What to say

I have three workstreams left. First, inspect the cut opening in the GUI and test whether it grows smoothly over repeated tool motion. Second, broaden contact-feature and solver regression, and compare constraint and penalty response on matched scenes. Third, validate representative tissue, capture a fresh Nsight trace, and optimize measured bottlenecks. One successful cut followed by active response is now verified on the synthetic scene; stable repeated tearing and measured performance on representative tissue remain. Thank you.

**Transition:** End here and take questions.
