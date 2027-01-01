# Path tracing test driver. Runs the build against an isolated copy of the user data, so real saves
# and settings are never touched, and controls the running game through the mod's dev file.
#
#   pt_run.ps1 start [-Stage F_SP103,0,0,-1] [-Backend d3d12]   launch, wait until frames are traced
#       -Packaged uses the shaders inside the built mod instead of the source folder
#   pt_run.ps1 shot -Out name -Set "debugView 6","time 180" [-Wait 2]   apply settings and capture
#   pt_run.ps1 log                                              what the mod reported so far
#   pt_run.ps1 stop                                             close the game that start launched
param(
    [Parameter(Position = 0)][ValidateSet("start", "shot", "log", "stop")][string]$Action = "start",
    [string]$Stage = "",
    [int]$Save = 1,
    [string]$Backend = "d3d12",
    [string[]]$Cvar = @(),
    [string]$Out = "shot",
    [string[]]$Set = @(),
    [double]$Wait = 1.5,
    [int]$Timeout = 40,
    [switch]$Packaged
)
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$work = "$root\build\shots"
$log = "$work\run.log"
$dev = "$work\dev.txt"
New-Item -ItemType Directory -Force $work | Out-Null

function Get-Game {
    if (-not (Test-Path "$work\run.pid")) { return $null }
    Get-Process -Id (Get-Content "$work\run.pid") -ErrorAction SilentlyContinue |
        Where-Object { $_.ProcessName -eq "dusklight" }
}
function Stop-Game {
    $game = Get-Game
    if ($game) {
        $game.CloseMainWindow() | Out-Null
        if (-not $game.WaitForExit(6000)) { Stop-Process -Id $game.Id -Force; "had to kill the game" }
    }
    Remove-Item "$work\run.pid" -ErrorAction SilentlyContinue
}
function Show-Log([int]$Count) {
    # Errors go to stderr: show them first, they usually mean nothing is being traced.
    Get-Content "$work\run.err.log" -ErrorAction SilentlyContinue | Select-Object -First 8
    Select-String $log -Pattern 'pathtrace_mod\]|^\[(ERROR|FATAL)|aurora.*(rror|lost)' |
        Where-Object { $_.Line -notmatch 'activating|found ' } | Select-Object -Last $Count |
        ForEach-Object { $_.Line -replace '^\[INFO \| dev.drewthebaws.pathtrace_mod\] ', '' }
}

switch ($Action) {
    "start" {
        Stop-Game
        Set-Content $dev "" -Encoding ascii
        $env:PT_DEV_FILE = $dev
        $env:PT_DEV_SHADERS = if ($Packaged) { "" } else { "$root\mods\pathtrace_mod\res" }
        $gameArgs = @("--user-dir", "$root\build\pathtracing\testdata", "--dvd",
            "$root\orig\GZ2E01\GZ2E01.iso", "--backend", $Backend, "--mods", "$root\build\pathtracing\ptmods")
        if ($Save -gt 0) { $gameArgs += @("--load-save", "$Save") }
        if ($Stage) { $gameArgs += @("--stage", $Stage) }
        foreach ($c in $Cvar) { $gameArgs += @("--cvar", $c) }
        $game = Start-Process "$root\build\pathtracing\dusklight.exe" -ArgumentList $gameArgs -PassThru `
            -WorkingDirectory $root -RedirectStandardOutput $log -RedirectStandardError "$work\run.err.log"
        Set-Content "$work\run.pid" $game.Id
        $clock = [Diagnostics.Stopwatch]::StartNew()
        while ($clock.Elapsed.TotalSeconds -lt $Timeout -and -not $game.HasExited) {
            if (Select-String $log -Pattern '\] scene: ' -Quiet) { break }
            if (Select-String "$work\run.err.log" -Pattern 'pathtrace_mod\]' -Quiet) { "MOD FAILED"; break }
            Start-Sleep -Milliseconds 300
        }
        if ($game.HasExited) { "game exited, code $($game.ExitCode)" }
        else { "game running after {0:N0}s" -f $clock.Elapsed.TotalSeconds }
        Show-Log 6
    }
    "shot" {
        $game = Get-Game
        if (-not $game) { "game is not running"; Show-Log 10; exit 1 }
        # Swapped in whole, or the game may read half of it.
        Set-Content "$dev.new" $Set -Encoding ascii
        # The game may be reading the file at this very moment.
        for ($try = 0; $try -lt 20; $try++) {
            try { Move-Item "$dev.new" $dev -Force -ErrorAction Stop; break } catch { Start-Sleep -Milliseconds 20 }
        }
        Start-Sleep -Milliseconds ([int]($Wait * 1000))
        Add-Type -AssemblyName System.Drawing
        Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class PtWin {
    [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
    [DllImport("user32.dll")] public static extern bool GetClientRect(IntPtr h, out RECT r);
    [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
    [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
}
"@
        [PtWin]::SetProcessDPIAware() | Out-Null
        $game.Refresh()
        $rect = New-Object PtWin+RECT
        [PtWin]::GetClientRect($game.MainWindowHandle, [ref]$rect) | Out-Null
        if ($rect.R -le 0) { "no window"; exit 1 }
        $bitmap = New-Object System.Drawing.Bitmap $rect.R, $rect.B
        $graphics = [System.Drawing.Graphics]::FromImage($bitmap)
        $dc = $graphics.GetHdc()
        # 3 = client area only + ask DWM for the composed (flip model) content.
        [PtWin]::PrintWindow($game.MainWindowHandle, $dc, 3) | Out-Null
        $graphics.ReleaseHdc($dc)
        $bitmap.Save("$work\$Out.png")
        $graphics.Dispose(); $bitmap.Dispose()
        "$work\$Out.png"
    }
    "log" { Show-Log 14 }
    "stop" { Stop-Game }
}
