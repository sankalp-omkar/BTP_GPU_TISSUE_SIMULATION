param(
    [string]$Scene = "validation/integration/triangle_gpu_fem_constraint_tearing.scn",
    [string]$Output = "validation/integration/audit_scenes/gui_tearing_after_overlay_depth_fix.png",
    [int]$WaitSeconds = 3
)

$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Drawing
Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;
public static class AuditWindowCapture
{
    [StructLayout(LayoutKind.Sequential)]
    public struct RECT { public int Left, Top, Right, Bottom; }
    [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr hWnd, out RECT rect);
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr hWnd, IntPtr hdc, uint flags);
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hWnd);
    [DllImport("user32.dll")] public static extern bool ShowWindow(IntPtr hWnd, int command);
}
"@

$exe = (Resolve-Path ".\out\build\gpu-fem\bin\runSofa.exe").Path
$scenePath = (Resolve-Path $Scene).Path
$outputPath = [System.IO.Path]::GetFullPath($Output)
$outputDir = [System.IO.Path]::GetDirectoryName($outputPath)
New-Item -ItemType Directory -Force -Path $outputDir | Out-Null
$logPath = [System.IO.Path]::ChangeExtension($outputPath, ".log")
$errorPath = [System.IO.Path]::ChangeExtension($outputPath, ".stderr.log")
$args = @('--noautoload', '-l', 'SofaGLFW', '-l', 'SofaImGui', '-l', 'SofaCUDA.Core',
          '-l', 'SofaCUDA.Component', '-l', 'SofaCUDA.UpdatedTearing', '-l', 'SofaGpuCollision',
          '-g', 'imgui', '-a', ('"{0}"' -f $scenePath))
$process = Start-Process -FilePath $exe -ArgumentList $args -WorkingDirectory (Get-Location).Path `
    -PassThru -WindowStyle Normal -RedirectStandardOutput $logPath -RedirectStandardError $errorPath
try {
    $deadline = (Get-Date).AddSeconds(30)
    do {
        Start-Sleep -Milliseconds 250
        $process.Refresh()
        if ($process.HasExited) { throw "runSofa exited early with code $($process.ExitCode). See $logPath" }
        $handle = $process.MainWindowHandle
    } while ($handle -eq [IntPtr]::Zero -and (Get-Date) -lt $deadline)
    if ($handle -eq [IntPtr]::Zero) { throw "Could not find the runSofa GUI window. See $logPath" }
    [void][AuditWindowCapture]::ShowWindow($handle, 3) # SW_MAXIMIZE: force the GUI to update its viewport size
    [void][AuditWindowCapture]::SetForegroundWindow($handle)
    Start-Sleep -Seconds $WaitSeconds
    $rect = New-Object AuditWindowCapture+RECT
    if (-not [AuditWindowCapture]::GetWindowRect($handle, [ref]$rect)) { throw "GetWindowRect failed" }
    $width = $rect.Right - $rect.Left
    $height = $rect.Bottom - $rect.Top
    $bitmap = New-Object System.Drawing.Bitmap($width, $height)
    $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
    $hdc = $graphics.GetHdc()
    try {
        if (-not [AuditWindowCapture]::PrintWindow($handle, $hdc, 2)) { throw "PrintWindow failed" }
    } finally {
        $graphics.ReleaseHdc($hdc)
        $graphics.Dispose()
    }
    $bitmap.Save($outputPath, [System.Drawing.Imaging.ImageFormat]::Png)
    $bitmap.Dispose()
    Write-Output "Captured $outputPath ($width x $height)"
    Write-Output "GUI stdout: $logPath"
    Write-Output "GUI stderr: $errorPath"
} finally {
    if (-not $process.HasExited) { Stop-Process -Id $process.Id -Force }
}
