# Build & Debug Notes — TriangularFEMForceFieldOptim CPU/GPU comparison

---

## Bug fixes (root cause analysis + corrections)

### Bug 1 — `TriangleInfo` struct size mismatch *(primary bug)*

**File:** `applications/plugins/SofaCUDA/Component/src/SofaCUDA/component/solidmechanics/fem/elastic/CudaTriangularFEMForceFieldOptim.cu`

The GPU-side `TriangleInfo<real>` struct was missing four tail fields that exist
in the CPU-side `TriangularFEMForceFieldOptim::TriangleInfo` class:

| Field | CPU type | Bytes (float) |
|---|---|---|
| `stress` | `Real` | 4 |
| `stressVector` | `Deriv` = `Vec<3,Real>` | 12 |
| `stress2` | `Real` | 4 |
| `stressVector2` | `Deriv` = `Vec<3,Real>` | 12 |

These fields are written by `computePrincipalStress()` on the CPU and are never
read by the GPU kernels, so their absence went unnoticed. However, their absence
made the GPU struct 40 bytes while the CPU class was 72 bytes — a **32-byte gap
per element**.

Because the kernel receives the device buffer as a raw `void*` and casts it to
`const TriangleInfo<real>*`, C++ pointer arithmetic stepped in 40-byte strides
through memory that is laid out in 72-byte strides. Triangle 0 was correct (both
start at byte 0). Every subsequent triangle `i` was read from byte offset
`i × 40` instead of the correct `i × 72`, picking up scrambled values for
`bx`, `cx`, `cy`, and `ss_factor` — the four scalar inputs that drive the entire
strain/stress/force computation.

**Effect observed:** MAE of ~15 000 at step 0 (forces non-zero at rest when they
should be zero), GPU simulation reaching a different equilibrium from the CPU,
and divergence/blowup in larger meshes where the wrong forces exceeded the
stability region of the implicit integrator.

**Fix:** The four missing fields were added to `TriangleInfo<real>` in the `.cu`
file with matching types (`real` and `CudaVec3<real>`), restoring
`sizeof(TriangleInfo<float>) == 72` to match the CPU class.

---

### Bug 2 — Hardcoded `float` literals in templated kernels *(minor, double-precision only)*

**File:** same `.cu` file

The kernels are templated on `real` but used `float` for several intermediate
variables:

```cpp
// addForce kernel — before fix:
float dbx = ti.bx - dot(frame_x, ab);
float dcx = ti.cx - dot(frame_x, ac);
float dcy = ti.cy - dot(frame_y, ac);
const float gammaXY = (strain.x + strain.y) * gamma;

// addDForce kernel — before fix:
(float)(0.5) * mu * dstrain.z
```

For `CudaVec3f` (`real = float`) this is harmless. For `CudaVec3d`
(`real = double`, enabled with `SOFA_GPU_CUDA_DOUBLE`) the intermediate values
would be silently truncated to single precision before being promoted back,
losing the benefit of the double-precision build.

**Fix:** All five occurrences replaced with the template parameter `real` /
`(real)(0.5)`.

---

## Instrumentation changes (debug logging)

Three additional source files were modified earlier to add per-step force-vector
logging to disk. These remain in place for verification after the fix.

| File | Change |
|------|--------|
| `Sofa/Component/SolidMechanics/FEM/Elastic/src/.../TriangularFEMForceFieldOptim.h` | Added `int m_debugStep = 0` member (protected) |
| `Sofa/Component/SolidMechanics/FEM/Elastic/src/.../TriangularFEMForceFieldOptim.inl` | Added `<filesystem>` + `<fstream>`; force-dump block in CPU `addForce` |
| `applications/plugins/SofaCUDA/Component/src/.../CudaTriangularFEMForceFieldOptim.inl` | Added `<filesystem>` + `<fstream>`; force-dump block after GPU kernel in both `CudaVec3f` and `CudaVec3d` `addForce` specialisations |

---

## Building with CMakeGUI + Visual Studio

The only target that changed for the bug fix is:

- **`SofaCUDA.Component`** — the only file edited is `CudaTriangularFEMForceFieldOptim.cu`

The CPU target (`Sofa.Component.SolidMechanics.FEM.Elastic`) does not need to be
rebuilt unless you are iterating on the instrumentation changes.

No new CMake options are required. No CMakeLists.txt changes were made.

> **MSVC + `<filesystem>`** — requires `/std:c++17` or later, which is already
> set by the SOFA CMake infrastructure. If you see a linker error about
> `std::filesystem`, add `target_link_libraries(<target> PRIVATE stdc++fs)` to
> the relevant `CMakeLists.txt`. Not needed with VS 2019 16.x or newer.

---

## Verifying the fix

After rebuilding, run the same comparison workflow as before:

```
# small scene first — 4 triangles, fast to iterate
runSofa -g batch -n 10 \
    applications/plugins/SofaCUDA/scenes/benchmarks/less_triangles.scn

runSofa -g batch -n 10 \
    applications/plugins/SofaCUDA/scenes/benchmarks/less_triangles_cpu.scn

python compare_forces.py --debug-dir ./build/bin/Release/debug --per-node
```

**Expected after fix:**
- Step 0 MAE should be near zero (forces at rest ≈ 0 for both CPU and GPU)
- MAE should remain small and stable across all steps (no divergence)
- Remaining non-zero MAE is expected to be at the level of float rounding
  (~1e-6 relative error) due to GPU atomic accumulation order vs CPU serial loop

If step 0 MAE is still large, re-check that the `SofaCUDA.Component` target was
fully recompiled (the `.cu` file must be re-run through `nvcc`).

---

## Notes on `addForce` call count

`addForce` is called **once per time step** by `EulerImplicitSolver` to build
the right-hand side. `addDForce` (not logged) is called once per CG iteration.
The step files correspond 1-to-1 with simulation time steps.

If a Newton solver is added later, `addForce` may be called more than once per
step; the step counter increments accordingly and files will not align 1-to-1
with wall-clock time steps, but `compare_forces.py` remains correct (it pairs
by file index, not by time).
