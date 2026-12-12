param(
    [int]$Steps = 100,
    [switch]$SkipBuild
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$sceneDir = $PSScriptRoot
$resultsDir = Join-Path $sceneDir 'results'
$runSofa = Join-Path $repoRoot 'out\build\gpu-fem\bin\runSofa.exe'
New-Item -ItemType Directory -Force -Path $resultsDir | Out-Null

if (-not $SkipBuild) {
    $vsDevCmd = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat'
    if (-not (Test-Path -LiteralPath $vsDevCmd)) { throw "Visual Studio environment script not found: $vsDevCmd" }
    $buildCommand = 'call "' + $vsDevCmd + '" -arch=amd64 -host_arch=amd64 && cmake --build out/build/gpu-fem --target runSofa Sofa.Component.ODESolver.Forward SofaCUDA SofaGpuCollision --parallel 4'
    & cmd.exe /d /s /c $buildCommand
    if ($LASTEXITCODE -ne 0) { throw "Build failed with exit code $LASTEXITCODE" }
}

if (-not (Test-Path -LiteralPath $runSofa)) { throw "runSofa.exe not found: $runSofa" }

$sceneNames = @(
    'contact_50x50',
    'contact_100x100',
    'contact_200x200',
    'contact_100x100_8tri_tool',
    'no_contact_100x100',
    'contact_100x100_8tri_tool_stats',
    'no_contact_100x100_stats',
    'contact_100x100_stats'
)

$summary = @()
foreach ($name in $sceneNames) {
    $scene = Join-Path $sceneDir ($name + '.scn')
    if (-not (Test-Path -LiteralPath $scene)) { throw "Scene not found: $scene" }

    $stdout = Join-Path $resultsDir ($name + '.stdout.tmp')
    $stderr = Join-Path $resultsDir ($name + '.stderr.tmp')
    $log = Join-Path $resultsDir ($name + '.log')
    Write-Host "Running $name for $Steps steps..."

    $process = Start-Process -FilePath $runSofa `
        -ArgumentList @('-g', 'batch', '-n', "$Steps", ('"' + $scene + '"')) `
        -WorkingDirectory $repoRoot `
        -RedirectStandardOutput $stdout `
        -RedirectStandardError $stderr `
        -NoNewWindow -Wait -PassThru

    Get-Content -LiteralPath $stdout, $stderr -ErrorAction SilentlyContinue |
        Set-Content -LiteralPath $log -Encoding utf8
    Remove-Item -LiteralPath $stdout, $stderr -ErrorAction SilentlyContinue

    $logText = Get-Content -LiteralPath $log -Raw
    $fps = $null
    $matches = [regex]::Matches($logText, 'iterations done in\s+[0-9.eE+-]+\s+s\s+\(\s*([0-9.eE+-]+)\s+FPS\)')
    if ($matches.Count -gt 0) { $fps = [double]::Parse($matches[$matches.Count - 1].Groups[1].Value, [Globalization.CultureInfo]::InvariantCulture) }

    $contactLines = @([regex]::Matches($logText, 'CUDA response contacts=\d+ active=\d+') | ForEach-Object Value)
    $summary += [pscustomobject]@{
        Scene = $name
        Steps = $Steps
        ExitCode = $process.ExitCode
        ReportedFps = $fps
        ContactStats = ($contactLines -join '; ')
        Log = $log
    }
}

$csv = Join-Path $resultsDir 'summary.csv'
$summary | Export-Csv -LiteralPath $csv -NoTypeInformation
$summary | Format-Table -AutoSize
Write-Host "Results: $resultsDir"

if (($summary | Where-Object { $_.ExitCode -ne 0 }).Count -gt 0) {
    throw 'At least one scene run failed. Inspect its log.'
}
