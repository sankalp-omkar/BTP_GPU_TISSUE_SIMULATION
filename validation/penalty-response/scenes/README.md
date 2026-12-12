# GPU contact validation scenes

These scenes are derived from the existing `less_triangles_gpu_collision.scn`. They are synthetic validation workloads, not anatomical tissue models. The repository contains no brain mesh or measured deformation reference data; the liver example refers to mesh files that are not present in this checkout.

## Scene matrix

| Scene | Tissue grid | Tool geometry | Purpose |
|---|---:|---|---|
| `contact_50x50.scn` | 2,500 vertices; 4,802 triangles | One triangle | Mesh-size scaling baseline |
| `contact_100x100.scn` | 10,000 vertices; 19,602 triangles | One triangle | Existing 100x100 scale benchmark with integrated response |
| `contact_200x200.scn` | 40,000 vertices; 79,202 triangles | One triangle | Larger mesh throughput/scaling check |
| `contact_100x100_8tri_tool.scn` | 10,000 vertices; 19,602 triangles | Eight-triangle disk-shaped tip | Tests more than one tool collision triangle |
| `no_contact_100x100.scn` | 10,000 vertices; 19,602 triangles | One triangle, moved out of range | False-positive/no-response control |
| `contact_100x100_8tri_tool_stats.scn` | 10,000 vertices; 19,602 triangles | Eight-triangle disk-shaped tip | Confirms contacts with the multi-triangle tool; diagnostic readback |
| `cpu_contact_100x100.scn` | 10,000 vertices; 19,602 triangles | One triangle | CPU counterpart for the 100×100 CUDA integration scene |
| `no_contact_100x100_stats.scn` | 10,000 vertices; 19,602 triangles | One triangle, moved out of range | Confirms zero active response in the separated control |
| `contact_100x100_stats.scn` | 10,000 vertices; 19,602 triangles | One triangle | Contact/active-force count diagnostic; stats read back from GPU and reduce throughput |

The tissue remains a flat regular grid. The eight-triangle tool is a simple synthetic disk, not an endoscope model. These fixtures test mesh scaling and contact-path behavior; they cannot establish biological tissue accuracy or bending physics.

## Run the whole suite

From the SOFA repository root in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\validation\penalty-response\scenes\run_mesh_suite.ps1
```

Use a shorter smoke run or a longer performance run with:

```powershell
powershell -ExecutionPolicy Bypass -File .\validation\penalty-response\scenes\run_mesh_suite.ps1 -Steps 10
powershell -ExecutionPolicy Bypass -File .\validation\penalty-response\scenes\run_mesh_suite.ps1 -Steps 500
```

The runner builds the needed targets, executes each scene in batch mode, and saves logs and a CSV summary in `validation/penalty-response/scenes/results/`. Exclude the `contact_100x100_stats` result from FPS comparisons because `reportStats` synchronizes counters to the CPU.

## Run a single scene

```powershell
.\out\build\gpu-fem\bin\runSofa.exe -g batch -n 100 .\validation\penalty-response\scenes\contact_100x100.scn
```

For visual inspection, omit `-g batch -n 100`.

## CPU vs CUDA comparison

From the repository root, run the paired CPU/GPU benchmark and idle GPU sampler with:

```powershell
powershell -ExecutionPolicy Bypass -File .\validation\penalty-response\results\compare_cpu_gpu_100x100.ps1
```

This runs 5,000 steps in each scene and writes its timing, process CPU, and GPU utilization data under `validation/penalty-response/results/`. See `results/cpu_gpu_comparison_report.md` for the measured result and comparison limits.

## Scope limits

- For physical validation, replace the synthetic grid with an agreed, licensed tissue surface/volume mesh and compare against experimental or otherwise validated reference data.
- `TriangularFEMForceFieldOptim` is a corotational membrane element; it has no explicit curvature/bending stiffness. No `.scn` can validate robust bending with this force field. That requires a bending-capable model or a clearly revised scope.
- Report GPU model, scene, vertex/triangle counts, simulation step count, throughput, contact counts, and any solver instability when sharing results.
