# Compiles the path tracing shaders with the SDK's dxc, the same way the mod does at startup.
# Takes a second; exits 1 and prints the errors when one is broken.
$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$dxc = Get-ChildItem "${env:ProgramFiles(x86)}\Windows Kits\10\bin\*\x64\dxc.exe" -ErrorAction SilentlyContinue |
    Sort-Object { [version]$_.Directory.Parent.Name } | Select-Object -Last 1
if (-not $dxc) { "dxc not found, shaders not checked"; exit 0 }
$failed = $false
foreach ($shader in Get-ChildItem "$root\mods\pathtrace_mod\res\*.hlsl" -Exclude common.hlsl) {
    $out = cmd /c "`"$($dxc.FullName)`" -nologo -T cs_6_5 -E main -O3 -HV 2021 -Fo NUL `"$($shader.FullName)`" 2>&1"
    if ($LASTEXITCODE -ne 0) { $failed = $true; "SHADER FAILED: $($shader.Name)"; $out | Select-Object -First 8 }
}
if ($failed) { exit 1 }
"shaders ok"
