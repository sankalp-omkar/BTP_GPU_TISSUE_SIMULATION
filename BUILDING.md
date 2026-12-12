# Building this fork of SOFA

This document describes how to configure, build, and run this fork so that the
`TriangularFEMForceFieldOptim` CPU/GPU comparison work in `BUILD.md` and
`compare_forces.py` can be reproduced.

The pre-built `build/` directory is intentionally **not** committed (large
CMake / Visual Studio artefacts, generator files, and CUDA object output).
Every developer regenerates it locally using the steps below.

---

## 1. Environment used to produce this fork

| Component | Version / path used here |
|---|---|
| OS | Windows 11 (build performed from Visual Studio; source lives under WSL) |
| Compiler | MSVC v143 (Visual Studio 2022, `msvc2022_64` toolchain) |
| CMake | ≥ 3.22 |
| Qt | 6.10.2 (`msvc2022_64` build), installed at `C:/Users/<you>/Downloads/Qt/6.10.2/msvc2022_64` |
| CUDA Toolkit | 12.x — `nvcc` in `PATH` |
| GPU architecture | Compute capability `75` (Turing, e.g. RTX 2000 / GTX 16 series). Change with `-DCMAKE_CUDA_ARCHITECTURES=<sm>` if your card is different. |
| Python | 3.10+ (only needed to run `compare_forces.py`) |

Any equivalent toolchain (later VS, later Qt 6.x, other CUDA-supported GPU)
should work — only the paths change.

---

## 2. Clone

```bash
git clone https://git.iitd.ac.in/cs5221635/sofa.git
cd sofa
```

The fork tracks upstream `sofa-framework/sofa` master; sub-modules are not
required (external deps are fetched at configure time).

---

## 3. Configure CMake

From the repo root, out-of-source build in `build/`:

```powershell
cmake -S . -B build ^
      -G "Visual Studio 17 2022" -A x64 ^
      -DCMAKE_BUILD_TYPE=Release ^
      -DCMAKE_PREFIX_PATH="C:/Users/<you>/Downloads/Qt/6.10.2/msvc2022_64" ^
      -DPLUGIN_SOFACUDA=ON ^
      -DPLUGIN_SOFACUDA_GUI=ON ^
      -DPLUGIN_SOFAGUIQT=ON ^
      -DSOFA_FETCH_SOFA_QT=ON ^
      -DSOFA_WITH_OPENGL=ON ^
      -DCMAKE_CUDA_ARCHITECTURES=75
```

The Linux/WSL equivalent uses `-G "Ninja"` (or `"Unix Makefiles"`) and forward
slashes. Ninja is generally faster and matches the `minimal` / `defaultGUI`
presets in `CMakePresets.json`.

If Qt is not found, set `Qt6_DIR` explicitly:
`-DQt6_DIR="<qt-prefix>/lib/cmake/Qt6"`.

---

## 4. Build

Visual Studio:

```powershell
cmake --build build --config Release --target ALL_BUILD -- /m
```

Ninja / Makefiles:

```bash
cmake --build build -j
```

Key targets (build individually if you only want the modified code):

* `Sofa.Component.SolidMechanics.FEM.Elastic` — CPU-side
  `TriangularFEMForceFieldOptim` (contains the debug force-dump instrumentation)
* `SofaCUDA` — GPU-side `CudaTriangularFEMForceFieldOptim` (contains the
  struct-size bug fix, the missing kernel bounds check, the `float→real`
  correction and the debug force-dump instrumentation)
* `runSofa` — the GUI executable used to load the benchmark scenes

---

## 5. Run a benchmark scene

The comparison scenes live in `applications/plugins/SofaCUDA/scenes/benchmarks/`:

| Scene | Purpose |
|---|---|
| `TriangularFEMForceFieldOptim_tissue100x100_gpu.scn` | 100×100 tissue, GPU FEM |
| `less_triangles.scn` | Smaller GPU mesh for quick sanity checks |
| `less_triangles_cpu.scn` | CPU counterpart of `less_triangles.scn` |
| `collision_free.scn` | GPU FEM scene with collisions disabled |

Launch with `runSofa`. From the build tree:

```powershell
build\bin\Release\runSofa.exe applications\plugins\SofaCUDA\scenes\benchmarks\TriangularFEMForceFieldOptim_tissue100x100_gpu.scn
```

The instrumented `addForce()` writes one text file per simulation step:

```
debug/cpu/step_000000.txt   debug/cpu/step_000001.txt   ...
debug/cuda/step_000000.txt  debug/cuda/step_000001.txt  ...
```

Each file has one line per node: `fx fy fz`.

The `debug/` directory is created in the **current working directory** of
`runSofa`, so run the CPU scene and the GPU scene from the same working dir
(or move the outputs) before comparing.

---

## 6. Compare CPU vs GPU forces

```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/WSL:
source venv/bin/activate

pip install numpy

python compare_forces.py                # compare everything in ./debug
python compare_forces.py --max-steps 5  # only first 5 step pairs
python compare_forces.py --per-node     # also dump per-node MAE for step 0
python compare_forces.py --debug-dir /path/to/other/debug
```

The script prints the per-step and overall Mean Absolute Error between the CPU
and GPU force vectors. See `BUILD.md` for the expected MAE before and after
the bug fixes.

---

## 7. What is intentionally not in the repository

* `build/` — regenerate with the CMake command in §3.
* `venv/` — recreate with `python -m venv venv` (only `numpy` is required for
  `compare_forces.py`).
* `debug/` — populated at run time by the instrumented `addForce()`.

All three are listed in `.gitignore`.
