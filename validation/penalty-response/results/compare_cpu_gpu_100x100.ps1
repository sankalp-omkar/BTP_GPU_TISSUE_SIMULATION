$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..\..')).Path
$runSofa = Join-Path $root 'out\build\gpu-fem\bin\runSofa.exe'
$cpuScene = Join-Path $root 'validation\penalty-response\scenes\cpu_contact_100x100.scn'
$gpuScene = Join-Path $root 'validation\penalty-response\scenes\contact_100x100.scn'
$nvmlSampler = Join-Path $PSScriptRoot 'nvml_gpu_sampler.py'
$steps = 5000
$results = $PSScriptRoot
$gpuLog = Join-Path $results 'comparison_nvml_samples.csv'
$gpuErr = Join-Path $results 'comparison_nvml_stderr.log'
$monitor = Start-Process -FilePath 'python.exe' -ArgumentList @('-u',$nvmlSampler,'--interval','0.5') -PassThru -WindowStyle Hidden -RedirectStandardOutput $gpuLog -RedirectStandardError $gpuErr
$runs = [System.Collections.Generic.List[object]]::new()
$idleWindows = [System.Collections.Generic.List[object]]::new()

function Wait-IdleWindow([string]$Name, [int]$Seconds) {
    $begin = Get-Date
    Start-Sleep -Seconds $Seconds
    $end = Get-Date
    $idleWindows.Add([pscustomobject]@{Name=$Name;Start=$begin;End=$end})
}

function Invoke-SceneRun([string]$Name, [string]$Scene) {
    $out = Join-Path $results "comparison_${Name}.stdout.log"
    $err = Join-Path $results "comparison_${Name}.stderr.log"
    $start = Get-Date
    $timer = [Diagnostics.Stopwatch]::StartNew()
    $proc = Start-Process -FilePath $runSofa -ArgumentList @('-g','batch','-n',"$steps",$Scene) -WorkingDirectory $root -PassThru -WindowStyle Hidden -Wait -RedirectStandardOutput $out -RedirectStandardError $err
    $proc.Refresh()
    $timer.Stop()
    $end = Get-Date
    # -Wait makes the child's final exit code available, and this final process
    # counter avoids undercounting CPU time from periodic polling.
    $cpuSeconds = [double]$proc.TotalProcessorTime.TotalSeconds
    $text = Get-Content $out -Raw
    $sceneCompleted = $false
    $reportedSeconds = $null
    $reportedRate = $null
    if ($text -match "$steps iterations done in ([0-9.]+) s \(\s*([0-9.]+) FPS\)") {
        $sceneCompleted = $true
        $reportedSeconds = [double]$Matches[1]
        $reportedRate = [double]$Matches[2]
    }
    $runs.Add([pscustomobject]@{
        Name=$Name;Scene=$Scene;Pid=$proc.Id;ExitCode=$proc.ExitCode;Start=$start;End=$end
        WallSeconds=$timer.Elapsed.TotalSeconds;CpuSeconds=$cpuSeconds
        CpuOneCorePct=if ($timer.Elapsed.TotalSeconds -gt 0) {100.0*$cpuSeconds/$timer.Elapsed.TotalSeconds} else {0.0}
        SceneCompleted=$sceneCompleted;ReportedSeconds=$reportedSeconds;ReportedStepsPerSecond=$reportedRate
        CpuSamples=1;Stdout=$out;Stderr=$err
    })
}

try {
    Wait-IdleWindow 'idle_before' 20
    Invoke-SceneRun 'cpu' $cpuScene
    Wait-IdleWindow 'idle_between' 20
    Invoke-SceneRun 'gpu' $gpuScene
    Wait-IdleWindow 'idle_after' 20
} finally {
    if (-not $monitor.HasExited) { Stop-Process -Id $monitor.Id -Force -ErrorAction SilentlyContinue }
}

$samples = foreach ($row in Import-Csv $gpuLog) {
    if ($row.nvml_status -eq 'OK') {
        [pscustomobject]@{Time=[DateTimeOffset]::Parse($row.timestamp_local).LocalDateTime;Gpu=[int]$row.gpu_utilization_pct;Memory=[int]$row.memory_controller_utilization_pct}
    }
}
$sampleSets = @{}
foreach ($run in $runs) {
    $set = @($samples | Where-Object {$_.Time -ge $run.Start -and $_.Time -le $run.End})
    $run | Add-Member -NotePropertyName GpuSamples -NotePropertyValue $set.Count
    $run | Add-Member -NotePropertyName GpuMeanPct -NotePropertyValue $(if ($set.Count) {($set | Measure-Object Gpu -Average).Average} else {$null})
    $run | Add-Member -NotePropertyName GpuPeakPct -NotePropertyValue $(if ($set.Count) {($set | Measure-Object Gpu -Maximum).Maximum} else {$null})
    $sampleSets[$run.Name] = $set
}
$idleResults = foreach ($idle in $idleWindows) {
    $set = @($samples | Where-Object {$_.Time -ge $idle.Start -and $_.Time -le $idle.End})
    [pscustomobject]@{Name=$idle.Name;Samples=$set.Count;GpuMeanPct=if ($set.Count) {($set | Measure-Object Gpu -Average).Average} else {$null};GpuPeakPct=if ($set.Count) {($set | Measure-Object Gpu -Maximum).Maximum} else {$null}}
}
$idleMean = if (@($idleResults | Where-Object {$_.GpuMeanPct -ne $null}).Count) {($idleResults | Where-Object {$_.GpuMeanPct -ne $null} | Measure-Object GpuMeanPct -Average).Average} else {$null}
$cpuRun = $runs | Where-Object Name -eq 'cpu'
$gpuRun = $runs | Where-Object Name -eq 'gpu'
$logical = [Environment]::ProcessorCount
$comparison = [ordered]@{
    Date=(Get-Date).ToString('yyyy-MM-dd HH:mm:ss zzz');Steps=$steps;TimestepSeconds=0.01;MeshVertices=10000;MeshTriangles=19602
    LogicalProcessors=$logical;IdleWindows=$idleResults
    CPU=[ordered]@{ExitCode=$cpuRun.ExitCode;WallSeconds=[math]::Round($cpuRun.WallSeconds,3);CpuSeconds=[math]::Round($cpuRun.CpuSeconds,3);CpuOneCorePct=[math]::Round($cpuRun.CpuOneCorePct,2);CpuWholeMachinePct=[math]::Round($cpuRun.CpuOneCorePct/$logical,2);SofaReportedSeconds=$cpuRun.ReportedSeconds;StepsPerSecond=$cpuRun.ReportedStepsPerSecond;GpuSamples=$cpuRun.GpuSamples;GpuMeanPct=$cpuRun.GpuMeanPct;GpuPeakPct=$cpuRun.GpuPeakPct;SceneCompleted=$cpuRun.SceneCompleted}
    GPU=[ordered]@{ExitCode=$gpuRun.ExitCode;WallSeconds=[math]::Round($gpuRun.WallSeconds,3);CpuSeconds=[math]::Round($gpuRun.CpuSeconds,3);CpuOneCorePct=[math]::Round($gpuRun.CpuOneCorePct,2);CpuWholeMachinePct=[math]::Round($gpuRun.CpuOneCorePct/$logical,2);SofaReportedSeconds=$gpuRun.ReportedSeconds;StepsPerSecond=$gpuRun.ReportedStepsPerSecond;GpuSamples=$gpuRun.GpuSamples;GpuMeanPct=$gpuRun.GpuMeanPct;GpuPeakPct=$gpuRun.GpuPeakPct;GpuDeltaFromIdlePct=if ($idleMean -ne $null -and $gpuRun.GpuMeanPct -ne $null) {[math]::Round($gpuRun.GpuMeanPct-$idleMean,2)} else {$null};SceneCompleted=$gpuRun.SceneCompleted}
    MeanIdleGpuPct=if ($idleMean -ne $null) {[math]::Round($idleMean,2)} else {$null}
    GpuSceneCpuOneCoreChangePctPoints=[math]::Round($gpuRun.CpuOneCorePct-$cpuRun.CpuOneCorePct,2)
    GpuSpeedupVsCpu=if ($cpuRun.ReportedSeconds -gt 0 -and $gpuRun.ReportedSeconds -gt 0) {[math]::Round($cpuRun.ReportedSeconds/$gpuRun.ReportedSeconds,3)} else {$null}
    CPUStderr=$cpuRun.Stderr;GPUStderr=$gpuRun.Stderr
}
$comparison | ConvertTo-Json -Depth 6 | Set-Content (Join-Path $results 'cpu_gpu_comparison.json') -Encoding utf8
$runs | Select-Object Name,Scene,Pid,ExitCode,WallSeconds,CpuSeconds,CpuOneCorePct,SceneCompleted,ReportedSeconds,ReportedStepsPerSecond,GpuSamples,GpuMeanPct,GpuPeakPct | Export-Csv -NoTypeInformation -Encoding utf8 (Join-Path $results 'cpu_gpu_run_metrics.csv')
$samples | Export-Csv -NoTypeInformation -Encoding utf8 (Join-Path $results 'comparison_gpu_samples.csv')
$comparison | ConvertTo-Json -Depth 6
if (($runs | Where-Object { $_.ExitCode -ne 0 -or -not $_.SceneCompleted }).Count -gt 0) {
    throw 'At least one measured SOFA child process failed or did not print the 5000-step completion marker.'
}
