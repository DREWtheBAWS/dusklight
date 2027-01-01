# Visits places in the running game and captures each one with the given settings, left to right.
#   pt_tour.ps1 -Name day -Places "F_SP103 0 0 -1" -Settings "effectEnabled 0;time 180","time 180"
param([string]$Name = "tour", [string[]]$Places, [string[]]$Settings, [double]$Load = 7, [double]$Settle = 1.5)
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $root
Add-Type -AssemblyName System.Drawing
$w = 608; $h = 448
$sheet = New-Object System.Drawing.Bitmap ($w * $Settings.Count), ($h * $Places.Count)
$g = [System.Drawing.Graphics]::FromImage($sheet)
for ($p = 0; $p -lt $Places.Count; $p++) {
    for ($s = 0; $s -lt $Settings.Count; $s++) {
        $set = @("stage $($Places[$p])") + $Settings[$s].Split(";")
        $wait = if ($s -eq 0) { $Load } else { $Settle }
        $out = "$Name-$p-$s"
        Remove-Item "build\shots\$out.png" -ErrorAction SilentlyContinue
        & "$PSScriptRoot\pt_run.ps1" shot -Out $out -Set $set -Wait $wait | Where-Object { $_ -notmatch 'png$' }
        if (-not (Test-Path "build\shots\$out.png")) { "stopped at place $p"; break }
        $b = [System.Drawing.Image]::FromFile("$root\build\shots\$out.png")
        $g.DrawImage($b, $s * $w, $p * $h, $w, $h); $b.Dispose()
    }
    "$($Places[$p]): " + ((& "$PSScriptRoot\pt_run.ps1" log | Select-Object -Last 2) -join " || ")
}
$g.Dispose(); $sheet.Save("$root\build\shots\$Name-sheet.png"); $sheet.Dispose()
"build\shots\$Name-sheet.png"
