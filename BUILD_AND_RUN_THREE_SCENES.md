# Build and Run the Three GPU Tissue Scenes

This guide builds the SOFA project and launches these three GUI scenes:

1. GPU deformation with the animated probe: `validation/penalty-response/scenes/animated_gpu_deformation.scn`
2. Face approach with horizontal probe motion and tearing: `validation/tearing/gpu_fem_constraint_tearing_horizontal.scn`
3. Vertical probe motion and tearing: `validation/tearing/gpu_fem_constraint_tearing.scn`

The commands below are for Windows PowerShell and a Visual Studio 2022 x64 build. They keep generated build files outside the Git checkout.

## 1. Prerequisites

Install or have available:

- Visual Studio 2022 with **Desktop development with C++**, the MSVC x64 toolchain, and a Windows SDK.
- CMake 3.22 or newer.
- NVIDIA CUDA Toolkit and a compatible NVIDIA driver. `nvidia-smi` is useful for monitoring, but is not required to configure, build, or launch the scenes.
- A vcpkg installation containing the x64 Eigen and Boost packages used by this project.
- Internet access during the first configure if CMake needs to fetch SOFA dependencies such as SofaGLFW.

Both the RTX 4050 Laptop GPU and RTX 4080 use CUDA architecture **89**. For a different GPU, find its compute capability and change `CMAKE_CUDA_ARCHITECTURES` accordingly.

Open **Developer PowerShell for VS 2022 (x64)**, then go to the repository root. For example:

```powershell
Set-Location 'C:\BTP\BTP_GPU_TISSUE_SIMULATION'
```

Confirm that this is the repository root and that the x64 compiler is active:

```powershell
git rev-parse --show-toplevel
where.exe cl
cmake --version
nvcc --version
```

The `cl.exe` path should contain `Hostx64\x64`, not `Hostx86\x86`.

## 2. Set paths and configure

Set `$repo` to the checkout you are building. The vcpkg lookup checks the two locations used on the project PCs; if yours is elsewhere, set `$vcpkgRoot` to your `installed\x64-windows` directory.

```powershell
$repo = (git rev-parse --show-toplevel).Trim()
$buildDir = Join-Path (Split-Path $repo -Parent) 'BTP-GPU-build'

$vcpkgCandidates = @(
    'C:\dev\vcpkg\installed\x64-windows',
    (Join-Path $env:USERPROFILE 'dev\vcpkg\installed\x64-windows')
)
$vcpkgRoot = $vcpkgCandidates |
    Where-Object { Test-Path (Join-Path $_ 'include\eigen3\Eigen\Core') } |
    Select-Object -First 1

if (-not $vcpkgRoot) {
    throw 'Set $vcpkgRoot to your vcpkg installed\x64-windows directory.'
}
$eigenInclude = Join-Path $vcpkgRoot 'include\eigen3'

"Repository: $repo"
"Build directory: $buildDir"
"vcpkg: $vcpkgRoot"
```

Configure the project with the GUI, CUDA FEM, collision pipeline, and updated tearing plugin enabled:

```powershell
cmake -S $repo -B $buildDir `
  -G 'Visual Studio 17 2022' -A x64 `
  -DCMAKE_CUDA_ARCHITECTURES=89 `
  '-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:preprocessor' `
  "-DBOOST_ROOT=$vcpkgRoot" `
  "-DEIGEN3_INCLUDE_DIR=$eigenInclude" `
  -DSOFA_FLOATING_POINT_TYPE=double `
  -DPLUGIN_MULTITHREADING=ON `
  -DAPPLICATION_RUNSOFA=ON `
  -DAPPLICATION_SCENECHECKING=ON `
  -DSOFA_WITH_OPENGL=ON `
  -DSOFA_FETCH_SOFAGLFW=ON `
  -DPLUGIN_SOFAGLFW=ON `
  -DPLUGIN_SOFAIMGUI=ON `
  -DPLUGIN_SOFACUDA=ON `
  -DPLUGIN_SOFAGPUCOLLISION=ON `
  -DSOFAGPUCOLLISION_ENABLE_CUDA=ON `
  -DSOFACUDA_DOUBLE=ON `
  -DSOFACUDA_BUILD_UPDATED_TEARING=ON `
  -DSOFA_ALLOW_FETCH_DEPENDENCIES=ON

$configureExit = $LASTEXITCODE
"CMake configure exit code: $configureExit"
if ($configureExit -ne 0) { throw 'CMake configure failed; inspect the preceding CMake error.' }
```

The first configure can take several minutes while it downloads dependencies. Let it finish. If a fetch is interrupted by a network change, rerun the same configure command after the connection is stable.

## 3. Build the executable and scene plugins

These are the SOFA component plugins required by the three scenes, plus the GUI, CUDA, collision, and tearing plugins:

```powershell
$targets = @(
  'runSofa', 'SofaGLFW', 'SofaImGui',
  'Sofa.Component.AnimationLoop',
  'Sofa.Component.Collision.Detection.Algorithm',
  'Sofa.Component.Collision.Detection.Intersection',
  'Sofa.Component.Collision.Geometry',
  'Sofa.Component.Constraint.Lagrangian.Solver',
  'Sofa.Component.Constraint.Projective',
  'Sofa.Component.Engine.Select',
  'Sofa.Component.IO.Mesh',
  'Sofa.Component.LinearSolver.Direct',
  'Sofa.Component.LinearSolver.Iterative',
  'Sofa.Component.Mapping.Linear',
  'Sofa.Component.Mapping.NonLinear',
  'Sofa.Component.Mass',
  'Sofa.Component.ODESolver.Backward',
  'Sofa.Component.SolidMechanics.FEM.Elastic',
  'Sofa.Component.StateContainer',
  'Sofa.Component.Topology.Container.Constant',
  'Sofa.Component.Topology.Container.Dynamic',
  'Sofa.Component.Topology.Container.Grid',
  'Sofa.Component.Visual',
  'Sofa.GL.Component.Rendering3D',
  'SofaCUDA.Core', 'SofaCUDA.Component', 'SofaCUDA.UpdatedTearing',
  'SofaGpuCollision'
)

cmake --build $buildDir --config Release --target $targets --parallel 4
$buildExit = $LASTEXITCODE
"Build exit code: $buildExit"
if ($buildExit -ne 0) { throw 'Build failed; inspect the first compiler or linker error.' }
```

If CMake reports that a target does not exist, recheck that configure completed successfully and that the corresponding project option above is enabled. Do not treat compiler warnings alone as a failed build; check the build exit code.

## 4. Prepare the GUI launch environment

Visual Studio builds usually put the executable in `bin\Release`; a single-configuration build may put it in `bin`. This selects the existing output directory, sets DLL search paths, and changes the working directory so the executable can find its plugins and runtime libraries.

```powershell
$releaseBin = Join-Path $buildDir 'bin\Release'
$plainBin = Join-Path $buildDir 'bin'

if (Test-Path (Join-Path $releaseBin 'runSofa.exe')) {
    $binDir = $releaseBin
} elseif (Test-Path (Join-Path $plainBin 'runSofa.exe')) {
    $binDir = $plainBin
} else {
    throw "runSofa.exe was not found under $buildDir\bin. Check the build output."
}

$env:PATH = "$binDir;$vcpkgRoot\bin;$env:CUDA_PATH\bin;$env:PATH"
Push-Location $binDir
```

## 5. Run the deformation scene

```powershell
$scene = Join-Path $repo 'validation\penalty-response\scenes\animated_gpu_deformation.scn'
& .\runSofa.exe --noautoload `
  -l SofaGLFW -l SofaImGui -l SofaCUDA.Core -l SofaCUDA.Component -l SofaGpuCollision `
  -g imgui $scene
$runExit = $LASTEXITCODE
"runSofa exit code: $runExit"
```

## 6. Run the horizontal tearing scene

This scene brings the tool toward the tissue face and moves it horizontally while the tearing plugin is active.

```powershell
$scene = Join-Path $repo 'validation\tearing\gpu_fem_constraint_tearing_horizontal.scn'
& .\runSofa.exe --noautoload `
  -l SofaGLFW -l SofaImGui -l SofaCUDA.Core -l SofaCUDA.Component `
  -l SofaCUDA.UpdatedTearing -l SofaGpuCollision `
  -g imgui $scene
$runExit = $LASTEXITCODE
"runSofa exit code: $runExit"
```

## 7. Run the vertical tearing scene

```powershell
$scene = Join-Path $repo 'validation\tearing\gpu_fem_constraint_tearing.scn'
& .\runSofa.exe --noautoload `
  -l SofaGLFW -l SofaImGui -l SofaCUDA.Core -l SofaCUDA.Component `
  -l SofaCUDA.UpdatedTearing -l SofaGpuCollision `
  -g imgui $scene
$runExit = $LASTEXITCODE
"runSofa exit code: $runExit"
```

Close the SOFA window before launching the next scene. When you have finished running all scenes, return to the original directory:

```powershell
Pop-Location
```

In the SOFA window, use the top toolbar’s **Play/Pause** control to start or stop animation and the step/reset controls to advance or reset it. These are GUI runs; do not add `-g batch`.

## Troubleshooting

- **`Plugin not found`**: rerun the build command and confirm it exited with code `0`. Keep the matching `-l` options in each scene command. `SofaCUDA.UpdatedTearing` is required by both tearing scenes.
- **Window does not open or `runSofa.exe` exits immediately**: confirm `$binDir` exists, run from that directory as above, and ensure `$binDir`, `$vcpkgRoot\bin`, and `$env:CUDA_PATH\bin` are on `PATH`. A Windows exit code `-1073741515` commonly means a required DLL was not found.
- **MSVC x86/x64 linker mismatch**: use an x64 Developer PowerShell and check that `where.exe cl` resolves to `Hostx64\x64`.
- **CMake cannot find Eigen or Boost**: set `$vcpkgRoot` to the correct vcpkg `installed\x64-windows` directory and rerun configure.
- **CUDA compiler rejects the MSVC preprocessor**: keep `-DCMAKE_CUDA_FLAGS=-Xcompiler=/Zc:preprocessor` in the configure command.
- **A plugin or scene component is missing after changing options**: rerun CMake configure, then rebuild the listed targets.

The scenes use a timestep of `0.005` seconds (`dt="0.005"`). This is the simulated time advanced by each animation step; GUI frame rate can differ from simulation steps per second.
