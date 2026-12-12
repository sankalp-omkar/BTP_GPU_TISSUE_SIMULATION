param(
    [int]$Steps = 100,
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$sourceScene = Join-Path $repoRoot 'applications\plugins\SofaCUDA\scenes\benchmarks\less_triangles_gpu_collision.scn'
$runSofa = Join-Path $repoRoot 'out\build\gpu-fem\bin\runSofa.exe'
$outputDir = Join-Path $PSScriptRoot 'results'
New-Item -ItemType Directory -Force -Path $outputDir | Out-Null

if (-not (Test-Path -LiteralPath $sourceScene)) { throw "Smoke scene not found: $sourceScene" }

if (-not $SkipBuild) {
    $vsDevCmd = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat'
    if (-not (Test-Path -LiteralPath $vsDevCmd)) { throw "Visual Studio environment script not found: $vsDevCmd" }
    $buildCommand = 'call "' + $vsDevCmd + '" -arch=amd64 -host_arch=amd64 && cmake --build out/build/gpu-fem --target runSofa Sofa.Component.ODESolver.Forward SofaCUDA SofaGpuCollision --parallel 4'
    & cmd.exe /d /s /c $buildCommand
    if ($LASTEXITCODE -ne 0) { throw "Build failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path -LiteralPath $runSofa)) { throw "runSofa.exe not found: $runSofa. Build first or rerun without -SkipBuild." }

$baseText = Get-Content -LiteralPath $sourceScene -Raw
$toolPosition = 'position="2 2 0.04  4 2 0.04  3 4 0.04"'
$responseField = '<CudaContactPenaltyForceField name="GPUContactResponse"'
if (-not $baseText.Contains($toolPosition)) { throw 'Expected tool position string was not found; scene may have changed.' }
if (-not $baseText.Contains($responseField)) { throw 'Expected GPU contact force field was not found; scene may have changed.' }

$cases = @(
    @{
        Name = 'contact_active'
        Text = $baseText.Replace($responseField, $responseField + ' reportStats="true"')
    },
    @{
        Name = 'tool_separated'
        Text = $baseText.Replace($toolPosition, 'position="2 2 0.5  4 2 0.5  3 4 0.5"').Replace($responseField, $responseField + ' reportStats="true"')
    },
    @{
        Name = 'zero_stiffness'
        Text = $baseText.Replace('stiffness="1000"', 'stiffness="0"').Replace($responseField, $responseField + ' reportStats="true"')
    }
)

$summary = @()
foreach ($case in $cases) {
    $scenePath = Join-Path $outputDir ($case.Name + '.scn')
    $logPath = Join-Path $outputDir ($case.Name + '.log')
    $stdoutPath = Join-Path $outputDir ($case.Name + '.stdout.tmp')
    $stderrPath = Join-Path $outputDir ($case.Name + '.stderr.tmp')
    Set-Content -LiteralPath $scenePath -Value $case.Text -Encoding utf8

    Write-Host "Running $($case.Name) for $Steps steps..."
    $process = Start-Process -FilePath $runSofa `
        -ArgumentList @('-g', 'batch', '-n', "$Steps", ('"' + $scenePath + '"')) `
        -WorkingDirectory $repoRoot `
        -RedirectStandardOutput $stdoutPath `
        -RedirectStandardError $stderrPath `
        -NoNewWindow -Wait -PassThru
    $exitCode = $process.ExitCode
    Get-Content -LiteralPath $stdoutPath, $stderrPath -ErrorAction SilentlyContinue |
        Set-Content -LiteralPath $logPath -Encoding utf8
    Remove-Item -LiteralPath $stdoutPath, $stderrPath -ErrorAction SilentlyContinue

    $logText = Get-Content -LiteralPath $logPath -Raw
    $summary += [pscustomobject]@{
        Case = $case.Name
        ExitCode = $exitCode
        ActiveContactLogSeen = ($logText -match 'active=[1-9][0-9]*')
        Log = $logPath
    }
}

$summaryPath = Join-Path $outputDir 'summary.csv'
$summary | Export-Csv -LiteralPath $summaryPath -NoTypeInformation
$summary | Format-Table -AutoSize
Write-Host "Full logs and generated scenes: $outputDir"
Write-Host "Summary: $summaryPath"

if (($summary | Where-Object { $_.ExitCode -ne 0 }).Count -gt 0) {
    throw 'At least one scene run failed. Inspect the corresponding .log file.'
}
