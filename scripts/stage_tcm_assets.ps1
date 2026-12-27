param(
    [Parameter(Mandatory = $true)][string]$ProjectRoot,
    [Parameter(Mandatory = $true)][string]$AssetDir
)

$ErrorActionPreference = "Stop"

$ManifestPath = Join-Path $PSScriptRoot "tcm_bundle_manifest.txt"
$TcmRoot = Join-Path $ProjectRoot "taichi_vision\taichi_algorithm\aot_tcm"
$Targets = @("vulkan_arm64_android", "cpu_arm64_android")

foreach ($t in $Targets) {
    $dest = Join-Path $AssetDir $t
    New-Item -ItemType Directory -Force -Path $dest | Out-Null
}

if (-not (Test-Path $ManifestPath)) {
    throw "Missing TCM bundle manifest: $ManifestPath"
}

$Stems = Get-Content $ManifestPath | ForEach-Object {
    $_.Trim()
} | Where-Object {
    $_ -ne "" -and -not $_.StartsWith("#")
}

$TotalFiles = 0
$TotalBytes = 0
foreach ($target in $Targets) {
    $srcDir = Join-Path $TcmRoot $target
    $destDir = Join-Path $AssetDir $target
    if (-not (Test-Path $srcDir)) { continue }

    foreach ($stem in $Stems) {
        $candidates = @(
            "${stem}_${target}.tcm",
            "${stem}.tcm"
        )
        $matched = $null
        foreach ($cand in $candidates) {
            $full = Join-Path $srcDir $cand
            if (Test-Path $full) {
                $matched = $full
                break
            }
        }
        if ($null -ne $matched) {
            Copy-Item $matched $destDir -Force
            $info = Get-Item $matched
            $TotalFiles++
            $TotalBytes += $info.Length
        }
    }
}

$TotalKb = [math]::Round($TotalBytes / 1024.0, 1)
Write-Host ">>> Selectively bundled $TotalFiles TCM file(s) ($TotalKb KB) from tcm_bundle_manifest.txt" -ForegroundColor Green

# Stage pure-Rust Taichi Neural Session `.nplnp` plans (DenoiseDL V1 CPU).
$ModelsSrc = Join-Path $ProjectRoot "assets\models"
$ModelsDst = Join-Path $AssetDir "neural_models"
if (Test-Path $ModelsSrc) {
    $NplnpFiles = Get-ChildItem -Path $ModelsSrc -Filter "*.nplnp"
    if ($NplnpFiles.Count -gt 0) {
        New-Item -ItemType Directory -Force -Path $ModelsDst | Out-Null
        foreach ($f in $NplnpFiles) {
            Copy-Item $f.FullName $ModelsDst -Force
        }
        $ModelsKb = [math]::Round((($NplnpFiles | Measure-Object Length -Sum).Sum) / 1024.0, 1)
        Write-Host ">>> Bundled $($NplnpFiles.Count) neural .nplnp model(s) ($ModelsKb KB)" -ForegroundColor Green
    }
}
