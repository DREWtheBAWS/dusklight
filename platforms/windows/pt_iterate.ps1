# One turn of the path tracing loop: build, (re)start the game, capture debug views into one sheet.
# Shader-only changes don't need it: use pt_run.ps1 shot -Set "reload".
param([string]$Name = "it", [int[]]$Views = @(0, 3, 4, 6), [string]$Stage = "", [string[]]$Set = @(), [switch]$NoBuild)
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
Set-Location $root
if (-not $NoBuild) {
    & "$PSScriptRoot\pt_shaders.ps1"
    if ($LASTEXITCODE -ne 0) { exit 1 }
    & "$PSScriptRoot\pt_run.ps1" stop
    cmd /c "platforms\windows\pt_build.bat build > build\pt_build.log 2>&1"
    if ($LASTEXITCODE -ne 0) {
        "BUILD FAILED"
        Select-String build\pt_build.log -Pattern ' error |FAILED|error:' | Select-Object -First 12 | ForEach-Object { $_.Line }
        exit 1
    }
    & "$PSScriptRoot\pt_run.ps1" start -Stage $Stage | Select-Object -Last 3
}
foreach ($v in $Views) { & "$PSScriptRoot\pt_run.ps1" shot -Out "$Name-v$v" -Set (@("debugView $v") + $Set) | Out-Null }
Add-Type -AssemblyName System.Drawing
$rows = [math]::Ceiling($Views.Count / 2)
$sheet = New-Object System.Drawing.Bitmap 1216, (448 * $rows)
$g = [System.Drawing.Graphics]::FromImage($sheet)
for ($i = 0; $i -lt $Views.Count; $i++) {
    $b = [System.Drawing.Image]::FromFile("$root\build\shots\$Name-v$($Views[$i]).png")
    $g.DrawImage($b, ($i % 2) * 608, [math]::Floor($i / 2) * 448, 608, 448)
    $b.Dispose()
}
$g.Dispose(); $sheet.Save("$root\build\shots\$Name-sheet.png"); $sheet.Dispose()
"build\shots\$Name-sheet.png"
& "$PSScriptRoot\pt_run.ps1" log | Select-String -Pattern 'ERROR|error|lost' | Select-Object -Last 4 | ForEach-Object { $_.Line }
