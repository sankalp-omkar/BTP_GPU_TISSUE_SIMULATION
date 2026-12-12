# PROVENANCE: InfinyTech3D Tearing plugin code used in this project

Literal map of every file taken from the official InfinyTech3D Tearing plugin,
where it lives in this repo, and how you can verify it yourself.

## Source repository

- **GitHub**: https://github.com/InfinyTech3D/Tearing
- **Exact commit the copies come from**: `3a97c8dd49e2c05a9ed0ac698c6ec4e6b5074d73`
  (tag `v25.12.00`, branch `v25.12`, author epernod / Erik Pernod, Jan 15 2026)
- **Local copy of that release**: `C:\study\sem7\btp\v25.12.00\plugins\Tearing\`
  (its `git-info.txt` records the commit hash above)

## The verbatim copies (compiled into SofaCUDA.dll as the CPU baseline)

Everything under
`applications/plugins/SofaCUDA/src/SofaCUDA/component/tearing/official/Tearing/`
is a copy of the official plugin's `src/Tearing/` (the GitHub layout) =
`include/Tearing/` (the installed-plugin layout), with 24.12 compile shims.

| Our file (sofa-cuda-gpu) | Taken from (GitHub, tag v25.12) | Status verified this session |
|---|---|---|
| `official/Tearing/TearingEngine.inl` | https://github.com/InfinyTech3D/Tearing/blob/v25.12/src/Tearing/TearingEngine.inl | **BYTE-IDENTICAL** (7089 chars, byte-compared against the GitHub raw file) |
| `official/Tearing/BaseTearingEngine.h` | https://github.com/InfinyTech3D/Tearing/blob/v25.12/src/Tearing/BaseTearingEngine.h | **BYTE-IDENTICAL** |
| `official/Tearing/TearingEngine.h` | https://github.com/InfinyTech3D/Tearing/blob/v25.12/src/Tearing/TearingEngine.h | differs ONLY by the documented shim (extern-template declaration removed) |
| `official/Tearing/TearingAlgorithms.h` | https://github.com/InfinyTech3D/Tearing/blob/v25.12/src/Tearing/TearingAlgorithms.h | differs ONLY by shims (TriangleSubdividers.h include stripped — unused; TriangleID/PointID/EdgeID/InvalidID aliases; PointToAdd stub struct; Vec<3,double> → template Vec3) |
| `official/Tearing/TearingAlgorithms.inl` | https://github.com/InfinyTech3D/Tearing/blob/v25.12/src/Tearing/TearingAlgorithms.inl | differs ONLY by shims (computeSegmentTriangleIntersectionInPlane redirected to the 24.12 back-port in Tearing24Compat.h — the ONE functional shim; vector<double> → vector<Real>, identical arithmetic for Vec3d) |
| `official/Tearing/BaseTearingEngine.inl` | https://github.com/InfinyTech3D/Tearing/blob/v25.12/src/Tearing/BaseTearingEngine.inl | differs ONLY by shims (initData Real() exact-type, same values; draw() diagnostic float conversion — draw-only) |
| `official/Tearing/config.h` | (build-generated in the official plugin — `config.h.in`) | replaced by a stub exporting an empty TEARING_API (compiled into SofaCUDA.dll; no DLL export needed) |
| `official/Tearing24Compat.h` | NOT from the plugin — OUR back-port of the one v25.12-only API | the substitute has the same semantics (segment-vs-3-edges, coplanar) |

**Algorithm verdict: the tearing algorithm (the 9-stage pipeline: stress update →
threshold → vertex selection → fracture direction → endpoints → segment-mesh march →
path adaptation → SplitAlongPath → InciseAlongEdgeList) is the official InfinyTech3D
code, algorithm-for-algorithm.** Every difference is a compile shim or a draw-only
conversion. To re-verify: byte-compare any file against the GitHub raw URL above
(remove `\r` for line endings; the two "BYTE-IDENTICAL" files compare exactly).

## WHERE the CPU profiling uses this code

1. **`official/OfficialTearingRegistration.cpp`** — registers `InstrumentedTearingEngine`
   (the official `TearingEngine` + per-stage benchmark instrumentation) under the scene
   names `TearingEngine` / `OfficialTearingEngine`, **Vec3d only** (v24.12's topology DLL
   instantiates the geometry algorithms for Vec3d only). Its overrides wrap EXACTLY two
   entry points of the official engine and time them:
   - `handleEvent` → the official `doUpdate` = their stages 1-3 (stress update + threshold
     + vertex selection) — printed as `[official] AnimateEnd: X ms (their stages 1-3 ...)`.
   - `algoFracturePath` → their stages 4-9 (endpoints + march + path adaptation +
     SplitAlongPath + InciseAlongEdgeList) — printed as `[official] fracture #N: X ms`.
   Enable with the environment variable `SOFA_OFFICIAL_TEARING_BENCH=1`.

2. **`scenes/tearing_official_baseline.scn`** — the official engine as THE CPU baseline:
   their demo configuration (SquareTissue_01_gravity.scn replicated: fixed upper border,
   gravity -10, DiagonalMass 2.0, TriangularFEMForceField + TriangularBendingSprings,
   stressThreshold=6.0, step=30, nbFractureMax=40, fractureMaxLength=1.0).
   The engine element in that scene IS the official InfinyTech3D TearingEngine.

3. **`scenes/tearing_official_vs_gpu.scn`** — both engines in one run (their CPU pipeline
   vs our GPU pipeline on identical 21x21 grids) for the direct comparison.

4. **The engine's own CPU reference** (`CpuTearingReference.h`) — a simplified CPU
   test-double of the march (same purpose and output contract; NOT a port of the
   official algorithm — verified against `TearingAlgorithms.inl:420-529`); the official
   source above is the primary baseline, this test-double the secondary per-stage-timed reference.

## What is OURS (not from InfinyTech3D)

- The GPU kernels (K1-K5a: closed-form 2x2 eigensolver, two-pass threshold+argmax,
  atomicAdd vertex scores, fused pick+direction) — original CUDA code in
  `CudaTearingKernels.h/.cu`, following the official ALGORITHM structure.
- The GPU crack walk (`crackMarch2Kernel`) — OUR OWN simplified sequential ray-vs-edge
  walk (same purpose and output contract as the official march; NOT a port of it): a
  single GPU thread over precomputed adjacency (the supervisor's brief: sequential logic
  on the GPU, parallel preprocessing).
- `CudaTearingEngine` (the ForceField integration, the knife interaction, the deferred
  split, the profiling instrumentation) — our component.
- The FEM fork fixes (the 72-byte TriangleInfo layout, the bounds checks) — ours.
