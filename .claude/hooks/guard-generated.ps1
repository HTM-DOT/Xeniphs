# PreToolUse hook: refuse Edit/Write on generated or vendored files (see CLAUDE.md).
# Exit 2 blocks the tool call and feeds the message back to Claude.

try {
    $payload = [Console]::In.ReadToEnd() | ConvertFrom-Json
} catch {
    exit 0
}

$file = $payload.tool_input.file_path
if (-not $file) { exit 0 }

$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$full = [IO.Path]::GetFullPath($(if ([IO.Path]::IsPathRooted($file)) { $file } else { Join-Path $root $file }))
if (-not $full.StartsWith($root + '\', [StringComparison]::OrdinalIgnoreCase)) { exit 0 }
$rel = $full.Substring($root.Length + 1).Replace('\', '/')

$rules = @(
    @{ Pattern = '^shaders/fsrcnnx/';          Fix = 'tools/transpile_fsrcnnx.py' },
    @{ Pattern = '^shaders/artcnn/';           Fix = 'tools/transpile_artcnn.py' },
    @{ Pattern = '^assets/weights/[^/]+\.xnw$'; Fix = 'tools/bake_weights.py' },
    @{ Pattern = '^third_party/models/';       Fix = 'nothing: these are vendored upstream sources' }
)

foreach ($r in $rules) {
    if ($rel -match $r.Pattern) {
        [Console]::Error.WriteLine("Blocked: $rel is generated or vendored. Change $($r.Fix), then regenerate. Hand edits are overwritten.")
        exit 2
    }
}

exit 0
