param(
    [string]$Dotnet = 'dotnet',
    [string]$NuGetSource = 'https://api.nuget.org/v3/index.json',
    [switch]$IncludeMediumModel
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '../../..')).Path
$work = Join-Path $repoRoot '.local/task275-ocr'
New-Item -ItemType Directory -Force -Path $work | Out-Null

function Get-PinnedSource([string]$name, [string]$commit, [string]$sha256) {
    $source = Join-Path $work "$name-$commit"
    if (!(Test-Path (Join-Path $source 'LICENSE'))) {
        $archive = "$source.zip"
        if (!(Test-Path $archive)) {
            Invoke-WebRequest "https://codeload.github.com/sdcb/$name/zip/$commit" -OutFile $archive
        }
        if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $sha256) {
            throw "Unexpected archive checksum for $name at $commit"
        }
        Expand-Archive -LiteralPath $archive -DestinationPath $work -Force
    }
    return $source
}

# The published 2.0.0 package exposes raw logits as recognition confidence.
$ocr = Get-PinnedSource 'SimdPaddleOCR' '102ef0644799ffda509febf61299c8e7cb9c6f4e' `
    '0442AAB20953759E8000540959CE8DBF17BA1DA148CF0130118329EAD8EAFF7F'
$onnx = Get-PinnedSource 'SimdOnnx' 'bd861ebe200ee66bb87d88481c726798a2a3bf64' `
    '3B9A72B5BE6FB1548C7FE47102BF67CE2AC5E977BAE4A531ED661A2A193375BB'

$model = if ($IncludeMediumModel) { 'medium' } else { 'small' }
$output = Join-Path $work "worker-$model"
$ocrProject = Join-Path $ocr 'src/Sdcb.SimdPaddleOCR/Sdcb.SimdPaddleOCR.csproj'
$onnxRoot = $onnx.Replace('\', '/') + '/'
$medium = $IncludeMediumModel.IsPresent.ToString().ToLowerInvariant()

& $Dotnet publish (Join-Path $PSScriptRoot 'GkhSimdOcr.csproj') -c Release -o $output `
    "-p:SimdPaddleOcrProject=$ocrProject" "-p:SimdOnnxRoot=$onnxRoot" `
    "-p:IncludeMediumModel=$medium" -p:IsAotCompatible=false -p:UseAppHost=false `
    -p:DebugType=None -p:UseSharedCompilation=false -m:1 --source $NuGetSource
if ($LASTEXITCODE -ne 0) {
    throw "OCR worker build failed (exit $LASTEXITCODE)"
}
Copy-Item -LiteralPath (Join-Path $ocr 'LICENSE') -Destination (Join-Path $output 'LICENSE.SimdPaddleOCR.txt')
Copy-Item -LiteralPath (Join-Path $onnx 'LICENSE') -Destination (Join-Path $output 'LICENSE.SimdOnnx.txt')
Copy-Item -LiteralPath (Join-Path $ocr 'THIRD-PARTY-NOTICES.md') -Destination $output
