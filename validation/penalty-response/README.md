# Penalty-response validation bundle

This bundle runs three controlled versions of the existing small GPU integration scene. It builds the existing targets unless `-SkipBuild` is supplied, creates scene variants under `results`, runs each in batch mode, and saves logs and a CSV summary. It does not edit plugin code or the original smoke scene.

## Run it

Open PowerShell in the SOFA repository root:

```powershell
cd "D:\OneDrive\Documents\SEM7\BTP\sofa"
```

The script loads the Visual Studio 2022 x64 environment and builds `runSofa`, `Sofa.Component.ODESolver.Forward`, `SofaCUDA`, and `SofaGpuCollision`, then runs all three 100-step cases. It captures stdout and stderr to each case's log without letting PowerShell abort on SOFA diagnostic lines:

```powershell
powershell -ExecutionPolicy Bypass -File .\validation\penalty-response\run_validation.ps1
```

To run more steps:

```powershell
powershell -ExecutionPolicy Bypass -File .\validation\penalty-response\run_validation.ps1 -Steps 500
```

If the build has already succeeded and you only want to repeat the scene runs:

```powershell
powershell -ExecutionPolicy Bypass -File .\validation\penalty-response\run_validation.ps1 -SkipBuild
```

## Cases

| Case | Change from smoke scene | What to check |
|---|---|---|
| `contact_active` | Existing tool placement and stiffness 1000; enables `reportStats` | Successful exit and log shows active contacts at some step |
| `tool_separated` | Moves the tool to z=0.5; enables `reportStats` | Successful exit and zero active contacts |
| `zero_stiffness` | Sets contact stiffness to zero; enables `reportStats` | Detection still reports contacts, but the penalty force is disabled |

`reportStats` is diagnostic and synchronizes a small count from the GPU. Do not use these runs for FPS claims. The script writes:

- `results/contact_active.scn`, `tool_separated.scn`, `zero_stiffness.scn`
- A `.log` file for each run
- `results/summary.csv` with exit codes and whether an active-contact log line appeared

## Visual comparison

For visual inspection, run the generated scenes without batch mode, one at a time:

```powershell
& .\out\build\gpu-fem\bin\runSofa.exe .\validation\penalty-response\results\contact_active.scn
& .\out\build\gpu-fem\bin\runSofa.exe .\validation\penalty-response\results\tool_separated.scn
& .\out\build\gpu-fem\bin\runSofa.exe .\validation\penalty-response\results\zero_stiffness.scn
```

Compare tissue motion between `contact_active` and `zero_stiffness` with the same initial setup. The batch logs confirm that the scenes ran and whether contacts were active. A separate 10-frame `WriteState` diagnostic now records positions and compares them numerically; see [`results/deformation_force_report.md`](results/deformation_force_report.md), [`results/active_zero_position_comparison.csv`](results/active_zero_position_comparison.csv), and [`results/compare_active_zero_positions.py`](results/compare_active_zero_positions.py). The position diagnostic is quantitative for the small test fixture only, not realistic tissue validation.

## What to send back

Send the three rows from `results/summary.csv` and, if any case fails or reports unexpected contact counts, paste the corresponding `.log`. Also include whether the visual runs showed the tool/tissue interaction you expected. The current scene is deliberately tiny; these tests do not establish accuracy on realistic tissue meshes or achievement of 60 FPS.
