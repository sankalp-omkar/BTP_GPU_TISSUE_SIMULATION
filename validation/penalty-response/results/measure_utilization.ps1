$ErrorActionPreference = 'Stop'
$runSofa = Join-Path (Get-Location) 'out/build/gpu-fem/bin/runSofa.exe'
$scene = Join-Path (Get-Location) 'validation/penalty-response/scenes/contact_100x100.scn'
$nvmlSampler = Join-Path $PSScriptRoot 'nvml_gpu_sampler.py'
$results = Join-Path (Get-Location) 'validation/penalty-response/results'
$steps = 5000
$gpuLog = Join-Path $results 'util_nvml_samples.csv'
$gpuErr = Join-Path $results 'util_nvml_stderr.log'
$sofaLog = Join-Path $results 'util_sofa_5000.log'
$sofaErr = Join-Path $results 'util_sofa_5000_stderr.log'
$gpuMonitor = Start-Process -FilePath 'python.exe' -ArgumentList @('-u',$nvmlSampler,'--interval','0.5') -PassThru -WindowStyle Hidden -RedirectStandardOutput $gpuLog -RedirectStandardError $gpuErr
Start-Sleep -Milliseconds 500
$startUtc = [DateTime]::UtcNow
$startLocal = Get-Date
$timer = [Diagnostics.Stopwatch]::StartNew()
$proc = Start-Process -FilePath $runSofa -ArgumentList @('-g','batch','-n',"$steps",$scene) -PassThru -WindowStyle Hidden -RedirectStandardOutput $sofaLog -RedirectStandardError $sofaErr
$pidTarget = $proc.Id
$cpuSamples = [System.Collections.Generic.List[double]]::new()
while (-not $proc.HasExited) {
    $proc.Refresh()
    try { $cpuSamples.Add([double]$proc.TotalProcessorTime.TotalSeconds) } catch { }
    Start-Sleep -Milliseconds 200
}
$proc.WaitForExit()
$timer.Stop()
$endUtc = [DateTime]::UtcNow
$endLocal = Get-Date
$proc.Refresh()
$cpuSeconds = if ($cpuSamples.Count) { $cpuSamples[$cpuSamples.Count - 1] } else { 0.0 }
$wallSeconds = $timer.Elapsed.TotalSeconds
$logicalCpus = [Environment]::ProcessorCount
$procCpuOneCore = if ($wallSeconds -gt 0) { 100.0 * $cpuSeconds / $wallSeconds } else { 0.0 }
$procCpuWholeMachine = $procCpuOneCore / $logicalCpus
if (-not $gpuMonitor.HasExited) { Stop-Process -Id $gpuMonitor.Id -Force -ErrorAction SilentlyContinue }
Start-Sleep -Milliseconds 300
$gpuValues = foreach ($sample in Import-Csv $gpuLog) {
    if ($sample.nvml_status -eq 'OK') {
        $sampleTime = [DateTimeOffset]::Parse($sample.timestamp_local).LocalDateTime
        if ($sampleTime -ge $startLocal -and $sampleTime -le $endLocal) {
            [pscustomobject]@{Time=$sampleTime;Gpu=[int]$sample.gpu_utilization_pct;Memory=[int]$sample.memory_controller_utilization_pct}
        }
    }
}
$gpuMean = if (@($gpuValues).Count) { (@($gpuValues | ForEach-Object Gpu | Measure-Object -Average).Average) } else { $null }
$gpuPeak = if (@($gpuValues).Count) { (@($gpuValues | ForEach-Object Gpu | Measure-Object -Maximum).Maximum) } else { $null }
$memMean = if (@($gpuValues).Count) { (@($gpuValues | ForEach-Object Memory | Measure-Object -Average).Average) } else { $null }
$sofaOutput = Get-Content $sofaLog -Raw
$sceneCompletion = $false
$sofaSeconds = $null
$sofaRate = $null
if ($sofaOutput -match "$steps iterations done in ([0-9.]+) s \(\s*([0-9.]+) FPS\)") {
    $sceneCompletion = $true
    $sofaSeconds = [double]$Matches[1]
    $sofaRate = [double]$Matches[2]
}
$summary = [pscustomobject]@{
    DateUtc=$startUtc.ToString('o'); ProcessId=$pidTarget; Steps=$steps; SceneCompleted=$sceneCompletion
    SofaReportedSeconds=$sofaSeconds
    SofaReportedStepsPerSecond=$sofaRate
    WallSeconds=[math]::Round($wallSeconds,3); CpuSeconds=[math]::Round($cpuSeconds,3)
    LogicalProcessors=$logicalCpus; ProcessCpuPercentOneCore=[math]::Round($procCpuOneCore,2)
    ProcessCpuPercentWholeMachine=[math]::Round($procCpuWholeMachine,2)
    GpuSamples=@($gpuValues).Count; GpuUtilizationMeanPercent=if ($null -ne $gpuMean) {[math]::Round($gpuMean,2)} else {$null}
    GpuUtilizationPeakPercent=$gpuPeak; GpuMemoryControllerMeanPercent=if ($null -ne $memMean) {[math]::Round($memMean,2)} else {$null}
    CpuSamples=$cpuSamples.Count
}
$summary | Format-List | Out-String | Set-Content (Join-Path $results 'utilization_summary.txt')
$cpuSamples | ForEach-Object -Begin {$i=0} -Process { [pscustomobject]@{Sample=$i++;CpuSeconds=$_} } | Export-Csv -NoTypeInformation -Encoding utf8 (Join-Path $results 'util_sofa_cpu_samples.csv')
$summary | ConvertTo-Json | Set-Content (Join-Path $results 'utilization_summary.json')
$summary | Format-List
