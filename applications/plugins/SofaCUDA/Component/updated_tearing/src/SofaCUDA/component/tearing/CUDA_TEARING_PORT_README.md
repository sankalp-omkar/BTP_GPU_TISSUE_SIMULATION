# CUDA Tearing Port — README

This file is **explicitly about the GPU tearing port in this directory** (`component/tearing/`).
It is the complete guide for merging this code into another repository: what to copy,
what to patch, how to wire the build, and how to verify the port.

The port is a full GPU implementation of the 13-stage InfinyTech3D CPU tearing plugin
(detection K1–K5 → crack march → path adaptation → SplitAlongPath → InciseAlongEdgeList),
producing **bit-identical topology and vertex output** to the official CPU plugin,
plus a verbatim copy of the official source compiled in as the CPU baseline.

---

## 1. File manifest (what to copy)

Everything below lives in this directory unless stated otherwise. Copy the whole
`component/tearing/` folder — there are no files here that are not part of the port.

### Core port files (the GPU implementation)

| File | Role |
|---|---|
| `init.{h,cpp}` | Plugin/component registration (`CudaTearingEngine`, `BladeDriver`, FEM class). |
| `CudaTearingEngine.{h,cpp}` | The engine: GPU detection (K1–K5), device crack march, host A/B reference, GPU split+incise, topology commit, all self-tests and diagnostics. |
| `CudaTearingKernels.{h,cu}` | All CUDA kernels + host launchers (detection, march, split, incise, adjacency rebuild) and the `TearingBuffers` state. |
| `TearingProfile.h` | Per-frame cost accumulators (addForce/detect/solve/walk/split). |
| `TearingBenchSummary.h` | End-of-run summary block (tear counts, stage timings, gates used). |
| `CpuTearingReference.h` | CPU test-double of the march — the Phase-1 (K1–K5) baseline. |
| `BladeDriver.{h,cpp}` | Drives the two knife blades of the CPU/GPU comparison scenes along one shared bit-identical trajectory. |
| `TriangularFEMForceFieldCuda.cpp` | Instantiates the **official** `TriangularFEMForceField` force law for `CudaVec3fTypes` (so the GPU sheet's mechanics run the same law as the official sheet; the optim FEM stays only as the stress detector). |

### Official baseline (verbatim InfinyTech3D v25.12 copy)

| File | Role |
|---|---|
| `official/Tearing/config.h` | Plugin config for the verbatim copy. |
| `official/Tearing/TearingAlgorithms.{h,inl}` | Official path adaptation / splitting algorithms (used directly by `stage11SelfTest`). |
| `official/Tearing/BaseTearingEngine.{h,inl}` | Official detection stages (the CPU baseline engine). |
| `official/Tearing/TearingEngine.{h,inl}` | Official split/incise driver (the CPU baseline). |
| `official/Tearing/StageProfiler.h` | Official per-stage chronos (read for the CPU-vs-GPU audit column). |
| `official/OfficialTearingRegistration.cpp` | Registration wrapper + the two documented 24.12 shims. This is the ONLY file in `official/` that differs from upstream (besides `Tearing24Compat.h`). |
| `official/Tearing24Compat.h` | SOFA 24.12→25.12 compatibility shims for the verbatim copy. |

Only two files under `official/` are ours (`OfficialTearingRegistration.cpp`,
`Tearing24Compat.h`); everything in `official/Tearing/` is the unmodified upstream
source — do not edit it, and re-diff it when upgrading the baseline.

### Required SOFA-source patch (outside this directory)

`TriangleSetTopologyContainer.{h,cpp}` in
`Sofa/Component/Topology/Container/Dynamic/src/sofa/component/topology/container/dynamic/`
carries one addition: **`rebuildAdjacencyFast()`** (marked `OPT-6` in both files).

- It is a byte-identical-but-faster replacement for `initTopology()` used by the
  GPU topology commit path (flat-hash rebuild instead of `std::multimap`;
  ~20 ms vs ~105 ms per rebuild at 80K triangles).
- It **falls back to `initTopology()` internally** on any input inconsistency, so
  `initTopology()`'s behaviour remains the contract. `SOFA_TEARING_TOPO_AB=1`
  proves both paths byte-equal per call.
- Without this patch the plugin does NOT build: `CudaTearingEngine.cpp` calls
  `m_triangleTopology->rebuildAdjacencyFast()`. Either port the patch or change
  that one call site to `initTopology()` (then also delete the
  `SOFA_TEARING_TOPO_FAST` branch — see §5 for the cost).

### Scenes

The `scenes/` folder of the SofaCUDA plugin holds the demo/comparison scenes the
battery uses (`knife_demo_200x200.scn`, `knife_compare_200x200.scn`,
`tearing_one_tear_each.scn`, ...). `PROVENANCE.md` in this directory documents
where each artifact came from and what was certified.

---

## 2. Build requirements

- SOFA (this tree: v25.12) with the **SofaCUDA plugin** — the engine links against
  `CudaTriangularFEMForceFieldOptim` (detection stress source), `CudaVisualModel`,
  `mycuda`, and the SofaCUDA CUDA buffer utilities. Merging into a repo **without**
  SofaCUDA means porting those dependencies too (see §4).
- CUDA toolchain (nvcc) for `CudaTearingKernels.cu`.
- MSVC with `/EHa` on `CudaTearingEngine.cpp` (see §3) and
  `-D_MSVC_TRADITIONAL=0 -Xcompiler=/Zc:preprocessor` +
  `CCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING=1` for the .cu (cccl headers).
- The official plugin headers must be includable as `<Tearing/...>` (include dir
  `component/tearing/official`).

---

## 3. CMake wiring

Three places wire the port into the SofaCUDA plugin (`applications/plugins/SofaCUDA/CMakeLists.txt`):

```cmake
# HDRS (lines 94-96):
### Tearing
${SOFACUDA_SOURCE_DIR}/component/tearing/CudaTearingEngine.h
${SOFACUDA_SOURCE_DIR}/component/tearing/CudaTearingKernels.h

# SRCS (lines 170-176):
### Tearing
${SOFACUDA_SOURCE_DIR}/component/tearing/init.cpp
${SOFACUDA_SOURCE_DIR}/component/tearing/CudaTearingEngine.cpp
${SOFACUDA_SOURCE_DIR}/component/tearing/TriangularFEMForceFieldCuda.cpp
${SOFACUDA_SOURCE_DIR}/component/tearing/BladeDriver.cpp
### Tearing: the OFFICIAL InfinyTech3D plugin source (verbatim v25.12 copy) - THE CPU BASELINE
${SOFACUDA_SOURCE_DIR}/component/tearing/official/OfficialTearingRegistration.cpp

# CUDA SRCS (lines 246-247):
### Tearing
${SOFACUDA_SOURCE_DIR}/component/tearing/CudaTearingKernels.cu
```

Plus four build rules that are easy to miss when merging:

```cmake
# .cu include dir for <Tearing/StageProfiler.h> (line 429):
cuda_include_directories("${CMAKE_CURRENT_SOURCE_DIR}/src/SofaCUDA/component/tearing/official")

# cccl / MSVC traditional-preprocessor flags, BEFORE cuda_add_library (line 432):
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -DCCCL_IGNORE_MSVC_TRADITIONAL_PREPROCESSOR_WARNING=1 -D_MSVC_TRADITIONAL=0 -Xcompiler=/Zc:preprocessor -DCCCL_IGNORE_DEPRECATED_CPP_DIALECT=1")

# /EHa on the engine TU (lines 454-456): the official plugin uses throw-for-flow-control
# inside literalOfficialFracture; /EHa makes catch(...) catch SEH so the survival
# semantics match the official build.
set_source_files_properties(
    ${SOFACUDA_SOURCE_DIR}/component/tearing/CudaTearingEngine.cpp
    PROPERTIES COMPILE_OPTIONS "/EHa")

# Public include dir for <Tearing/...> (line 465):
"$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src/SofaCUDA/component/tearing/official>"
```

The directory also has its own `CMakeLists.txt`
(`sofa_create_component(CudaTearingEngine ...)` listing `init.cpp`,
`CudaTearingEngine.cpp`, `CudaTearingKernels.cu`,
`official/OfficialTearingRegistration.cpp` + all headers, define
`SOFA_COMPONENT_TEARING_EXPORTS`, include dir `official/`). When merging into a
SofaCUDA-less repo, use that file as the component template; when merging into a
SofaCUDA-like plugin, follow the parent-plugin wiring above (that is what actually
builds here).

---

## 4. Runtime dependencies (components the engine binds to)

- `CudaTriangularFEMForceFieldOptim` (SofaCUDA) — the stress detector whose device
  `TriangleState` buffer is read directly (K1).
- The official `TriangularFEMForceField` (SOFA CPU FEM Elastic) — instantiated for
  `CudaVec3fTypes` by `TriangularFEMForceFieldCuda.cpp`.
- `TriangleSetTopologyContainer` (with the §1 patch).
- `CudaVisualModel` / `MechanicalObject<CudaVec3fTypes>` — mstate device buffers
  (positions/velocities/rests are written in-place on device during split/incise).
- A blade-contact ForceField with `setVertexContactWeight()` is optional — the
  engine only hands it a per-vertex weight pointer when one is found in the context.

---

## 5. Environment-variable reference

All diagnostics are **off by default**; setting them changes logging/verification
only, never the simulated output (exceptions noted).

### Verification gates (behavior-affecting only in that they add A/B checks that latch a fallback)

| Variable | Effect |
|---|---|
| `SOFA_TEARING_DET_CHECK=1` | Per-frame per-stage determinism hash vs a certified file (`detdiff.ps1` battery). |
| `SOFA_TEARING_COMMIT_TRACE=1` | S/T commit trace lines (battery: compare normalized lines vs certified). |
| `SOFA_TEARING_STAGE_AUDIT=1` / `..._AUDIT_EVERY=N` / `..._AUDIT_CALL` | Per-stage GPU-vs-host differential audit (every frame / every N / production-only). |
| `SOFA_TEARING_STAGE_AUDIT_INTERVAL` / `..._AUDIT_DUMP` | Audit sampling interval / dump control. |
| `SOFA_TEARING_STAGE_VERIFY=1` | Full STAGE-VERIFY gate (all detection stages bit-compared). |
| `SOFA_TEARING_STAGE11_TEST=1` | Stage-11 dummy differential (shared `assembleStage11Path` vs official `pathAdaptationObject`). Read-only. |
| `SOFA_TEARING_STAGE12_TEST=1` | Stage-12 dummy differential (GPU fused split vs official 12+13). MUTATES the mesh — use a throwaway scene. |
| `SOFA_TEARING_STAGE13_TEST=1` | Stage-13 dummy differential (shared `runIncise13OnDevice` vs official `InciseAlongEdgeList`). Destructive like s12. |
| `SOFA_TEARING_TOPO_AB=1` | Each `rebuildAdjacencyFast()` call also runs `initTopology()` and compares byte-for-byte. |
| `SOFA_TEARING_TOPO_FAST` | `=0` restores the reference `initTopology()` in the GPU commit (default: fast path ON). |
| `SOFA_TEARING_KERNEL_VERIFY=1` | Kernel-level verify probes. |
| `SOFA_CUDA_MARCH_VERIFY=1` / `SOFA_CUDA_PICKVERIFY=1` / `SOFA_CUDA_ENDPOINTSVERIFY=1` | Force the A/B host reference for the march / pick / endpoints stages permanently. |

### Probes / traces (logging only)

`SOFA_TEARING_CM_PROBE`, `SOFA_TEARING_SPLIT_PROBE`, `SOFA_TEARING_COMMIT_PROBE`,
`SOFA_TEARING_ADJ_KPROBE`, `SOFA_TEARING_SYNC_PROBE`, `SOFA_TEARING_ALLOC_TRACE`,
`SOFA_TEARING_VERBOSE`, `SOFA_TEARING_PROFILE_EVERY_FRAME`, `SOFA_TEARING_KBENCH`,
`SOFA_CUDA_MARCHTRACE`, `SOFA_CUDA_MARCHCHAIN_DUMP`, `SOFA_CUDA_PICKDIAG`,
`SOFA_CUDA_SPLIT_TRACE`, and the `SOFA_CUDA_*_HOST=1` family
(`SOFA_CUDA_PICK_HOST`, `SOFA_CUDA_ENDPOINTS_HOST`, `SOFA_CUDA_MARCHCHAIN_HOST`,
`SOFA_CUDA_CHAINADAPT_HOST` — force the host implementation of that stage).

### Official-side benchmarks

`SOFA_OFFICIAL_TEARING_BENCH`, `SOFA_OFFICIAL_ONE_TEAR` — drive the verbatim CPU
baseline engine for comparison runs.

---

## 6. Verification battery (how to prove the port after merging)

One `runSofa` at a time (the plugin DLL is locked while a scene runs; parallel
runs break builds). All runs: `-g batch -n <N> <scene>`, env vars set in the same
shell invocation.

1. **Determinism check** — `SOFA_TEARING_DET_CHECK=1`, `knife_demo_200x200.scn`, 30 f;
   diff the per-(frame,stage) hashes against `det_certified.txt` → 46/46 byte-identical.
2. **Commit trace** — `SOFA_TEARING_COMMIT_TRACE=1`, `knife_demo_200x200.scn`, 50 f;
   compare the first 50 normalized S/T lines (strip `ms*=` timings) vs
   `trace_certified.txt` → identical, no C-lines.
3. **STAGE-VERIFY** — `SOFA_TEARING_STAGE_AUDIT_EVERY=1`, `knife_demo_200x200.scn`, 60 f;
   all stage rows `identical`, 4 tear events, 0 divergences.
4. **Stage-11 self-test** — `SOFA_TEARING_STAGE11_TEST=1`, `knife_demo_200x200.scn`, 30 f;
   verdict `10/10 cases identical; bary coefs 173/174 bit-exact, worst |diff| = 5.96e-08`.
5. **Stage-12 self-test** — `SOFA_TEARING_STAGE12_TEST=1`, the certified 21×21
   (800-tri/441-pt) scene `zz_s12_21x21.scn` (reconstructed config, kept at
   `%TEMP%\opencode\zz_s12_21x21.scn`), 30 f; verdict: 9 new points, 10 new
   triangles, connectivity multiset YES, new-position multiset YES.
6. **Stage-13 self-test** — `SOFA_TEARING_STAGE13_TEST=1`, the same 21×21 scene, 30 f;
   verdict `9/11 case variants identical` (C5a rmFirst / C5c rmFirst+rmLast are the
   two known official-side mismatches, certified). NOTE: on an 80K mesh the case
   set reports 11/11 — the verdict is mesh-dependent; use the 21×21 scene to
   compare against the certified 9/11.
7. **one_tear_each** — `tearing_one_tear_each.scn`, 60 f; 1 fracture event, 1 tear event.

Scenes/results that the certified numbers above come from are tracked in
`PROVENANCE.md` (this directory) and `optimisations.md` (repo root).

---

## 7. Performance summary (80K-triangle scene, RTX GPU)

- Non-tear frame engine cost: **0.07 ms**; steady state after the verified tears:
  0.2–0.7 ms/frame.
- Tear-frame GPU topology commit: **53–66 ms** (2.1–3.3× faster than the
  `initTopology()`-based reference commit; OPT-6's `rebuildAdjacencyFast()` is
  ~20 ms vs ~105 ms for the adjacency rebuild alone at 80K triangles).
- SOFA's own FEM assembly (35–42 ms) + linear solve (9–15 ms) are outside the
  tearing engine's scope.
- Optimization history and rationale: see `optimisations.md` at the repo root
  (OPT-1…OPT-6, all output-preserving and re-certified after each round).
