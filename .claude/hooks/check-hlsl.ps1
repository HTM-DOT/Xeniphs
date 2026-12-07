# PostToolUse hook: compile an edited .hlsl file with the same DXC flags CMake uses.
# Reads the hook input JSON from stdin. Exit 2 feeds the DXC errors back to Claude.

try {
    $payload = [Console]::In.ReadToEnd() | ConvertFrom-Json
} catch {
    exit 0
}

$file = $payload.tool_input.file_path
if (-not $file -or $file -notlike '*.hlsl') { exit 0 }
if (-not (Test-Path -LiteralPath $file)) { exit 0 }

$dxc = 'C:\Program Files (x86)\Windows Kits\10\bin\10.0.26100.0\x64\dxc.exe'
if (-not (Test-Path -LiteralPath $dxc)) {
    [Console]::Error.WriteLine("check-hlsl: dxc not found at $dxc; skipping compile check.")
    exit 0
}

$out = Join-Path ([IO.Path]::GetTempPath()) 'xeniphs_hlsl_check.cso'
$log = & $dxc -T cs_6_2 -E main -enable-16bit-types -O3 -Fo $out $file 2>&1 | Out-String

if ($LASTEXITCODE -ne 0) {
    [Console]::Error.WriteLine("DXC failed on $file (cs_6_2, -enable-16bit-types):`n$log")
    exit 2
}

exit 0
