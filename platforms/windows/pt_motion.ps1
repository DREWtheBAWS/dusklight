# Runs Link away from the spawn point while turning, and captures a few frames side by side, to judge
# ghosting and noise. Uses the running game.   pt_motion.ps1 -Name m [-Stage "F_SP103 0 0 -1"]
param([string]$Name = "motion", [string]$Stage = "", [string[]]$Set = @("time 200"))
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $root
$base = @($Set)
if ($Stage) { $base += "stage $Stage"; & "$PSScriptRoot\pt_run.ps1" shot -Out "$Name-0" -Set $base -Wait 6 | Out-Null }
$steps = @(@("stick 0 127"), @("stick 0 127", "cstick 127 0"), @("stick 100 -80", "cstick -127 0"), @("stick 0 0"))
Add-Type -AssemblyName System.Drawing
$sheet = New-Object Drawing.Bitmap 1824, 1344
$g = [Drawing.Graphics]::FromImage($sheet)
for ($i = 0; $i -lt 4; $i++) {
    & "$PSScriptRoot\pt_run.ps1" shot -Out "$Name-$i" -Set ($base + $steps[$i]) -Wait 0.9 | Out-Null
    $b = [Drawing.Image]::FromFile("$root\build\shots\$Name-$i.png")
    $g.DrawImage($b, ($i % 2) * 912, [math]::Floor($i / 2) * 672, 912, 672); $b.Dispose()
}
$g.Dispose(); $sheet.Save("$root\build\shots\$Name-sheet.png"); $sheet.Dispose()
"build\shots\$Name-sheet.png"
