[CmdletBinding()]
param(
    [string]$Python = "python",
    [ValidateSet("auto", "online", "verified-local")]
    [string]$NuGetMode = "auto",
    [ValidatePattern('^[a-zA-Z0-9][a-zA-Z0-9.-]*$')]
    [string]$RuntimeIdentifier = "win-x64",
    [string]$AiEngineBundle = "",
    [switch]$EnableInternalOralAdenoma,
    [switch]$EnableInternalPairedGnn,
    [switch]$RunSmoke,
    [switch]$ExternalModels
)

$ErrorActionPreference = "Stop"
if ($ExternalModels -and ($EnableInternalOralAdenoma -or $EnableInternalPairedGnn)) {
    throw "-ExternalModels cannot be combined with -EnableInternalOralAdenoma or -EnableInternalPairedGnn."
}
$repositoryRoot = Split-Path $PSScriptRoot -Parent
$desktopRoot = Join-Path $repositoryRoot "desktop"
$project = Join-Path $desktopRoot "src\GutOralAxis.Desktop\GutOralAxis.Desktop.csproj"
$versionManifest = Join-Path $desktopRoot "src\GutOralAxis.Desktop\version-manifest.json"
$buildId = (Get-Date).ToUniversalTime().ToString("yyyyMMddTHHmmssZ")
$webDirectory = Join-Path $repositoryRoot ".test-tmp\web-$buildId"
$featureArguments = @()
if ($ExternalModels) {
    $featureArguments += "--external-models"
}
$webArguments = @("-B", "scripts/build_desktop_web.py", "--output-dir", $webDirectory)
if ($EnableInternalOralAdenoma) {
    $featureArguments += "--enable-internal-oral-adenoma"
    $webArguments += "--enable-internal-oral-adenoma"
} else {
    $webArguments += "--disable-internal-oral-adenoma"
}
if ($EnableInternalPairedGnn) {
    $featureArguments += "--enable-internal-paired-gnn"
    $webArguments += "--enable-internal-paired-gnn"
} else {
    $webArguments += "--disable-internal-paired-gnn"
}

# Do not inherit developer model, engine, Python or WebView overrides.
$original = [Environment]::GetEnvironmentVariables("Process")
$isolated = @($original.Keys | Where-Object { $_ -match '^(GOA_|PYTHON|WEBVIEW2_|_?PYI_)' })
$changed = $isolated + @(
    "GOA_MODEL_BACKEND", "GOA_ENABLE_INTERNAL_ORAL_ADENOMA", "GOA_ENABLE_INTERNAL_PAIRED_GNN",
    "GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX", "PYTHONNOUSERSITE", "PYTHONDONTWRITEBYTECODE",
    "PYINSTALLER_CONFIG_DIR", "APPDATA", "DOTNET_CLI_HOME", "NUGET_PACKAGES", "DOTNET_CLI_TELEMETRY_OPTOUT"
)
Push-Location $repositoryRoot
try {
    foreach ($name in $isolated) {
        [Environment]::SetEnvironmentVariable($name, [NullString]::Value, "Process")
    }
    $env:GOA_MODEL_BACKEND = "ac_icam_v8"
    $env:GOA_ENABLE_SYNTHETIC_RESEARCH_INDEX = "0"
    $env:GOA_ENABLE_INTERNAL_ORAL_ADENOMA = [string][int][bool]$EnableInternalOralAdenoma
    $env:GOA_ENABLE_INTERNAL_PAIRED_GNN = [string][int][bool]$EnableInternalPairedGnn
    $env:PYTHONNOUSERSITE = "1"
    $env:PYTHONDONTWRITEBYTECODE = "1"

    & $Python -B "scripts/verify_desktop_release.py" --versions-only
    if ($LASTEXITCODE -ne 0) { throw "Desktop source versions are inconsistent." }
    $versions = Get-Content -Raw -LiteralPath $versionManifest | ConvertFrom-Json
    if ($versions.application -notmatch '^\d+\.\d+\.\d+$') { throw "Invalid desktop version." }
    $releaseName = "CTM-Desktop-$($versions.application)-$RuntimeIdentifier-$buildId"
    $releaseRoot = Join-Path $repositoryRoot "artifacts\windows\$releaseName"
    $archivePath = "$releaseRoot.zip"
    $pendingArchive = "$archivePath.partial"
    foreach ($path in @($releaseRoot, $archivePath, $pendingArchive, $webDirectory)) {
        if (Test-Path -LiteralPath $path) { throw "Build path already exists: $path" }
    }

    $useCache = -not [string]::IsNullOrWhiteSpace($AiEngineBundle)
    if ($useCache) {
        $AiEngineBundle = (Resolve-Path -LiteralPath $AiEngineBundle).Path
        & $Python -B "scripts/build_ai_engine_bundle.py" --verify-bundle $AiEngineBundle @featureArguments
        if ($LASTEXITCODE -ne 0) { throw "Cached AI Engine verification failed." }
    }

    # Reserve the build ID before starting the frontend in a shared checkout.
    New-Item -ItemType Directory -Path $webDirectory | Out-Null
    & npm.cmd run test:frontend
    if ($LASTEXITCODE -ne 0) { throw "Frontend tests failed." }
    & npm.cmd run build
    if ($LASTEXITCODE -ne 0) { throw "Frontend production build failed." }

    & $Python @webArguments
    if ($LASTEXITCODE -ne 0) { throw "Desktop WebUI build failed." }

    if (-not $useCache) {
        $engineOutput = Join-Path $repositoryRoot "artifacts\ai-engine\$buildId"
        $engineWork = Join-Path $repositoryRoot ".test-tmp\pyinstaller-$buildId"
        $env:PYINSTALLER_CONFIG_DIR = Join-Path $engineWork "cache"
        & $Python -B "scripts/build_ai_engine_bundle.py" --output-dir $engineOutput --work-dir $engineWork @featureArguments
        if ($LASTEXITCODE -ne 0) { throw "Standalone AI Engine build failed." }
        $AiEngineBundle = Join-Path $engineOutput "goa-ai-engine"
    }

    $localNuGet = Join-Path $desktopRoot ".local-nuget"
    if ($NuGetMode -eq "auto") {
        $NuGetMode = if (Test-Path (Join-Path $localNuGet "microsoft.windowsappsdk.2.3.1.nupkg")) {
            "verified-local"
        } else {
            "online"
        }
    }
    $nugetConfig = if ($NuGetMode -eq "verified-local") {
        Join-Path $desktopRoot "NuGet.Local.Config"
    } else {
        Join-Path $desktopRoot "NuGet.Config"
    }

    $dotnetState = Join-Path $repositoryRoot ".test-tmp\dotnet-desktop-build-$buildId"
    New-Item -ItemType Directory -Path $dotnetState -Force | Out-Null
    $env:APPDATA = Join-Path $dotnetState "appdata"
    $env:DOTNET_CLI_HOME = Join-Path $dotnetState "home"
    $env:NUGET_PACKAGES = Join-Path $desktopRoot ".packages"
    $env:DOTNET_CLI_TELEMETRY_OPTOUT = "1"

    & dotnet restore $project --configfile $nugetConfig --runtime $RuntimeIdentifier "-p:WebUIDirectory=$webDirectory"
    if ($LASTEXITCODE -ne 0) { throw "Desktop NuGet restore failed." }
    & dotnet publish $project --configuration Release --runtime $RuntimeIdentifier --self-contained true --no-restore --output $releaseRoot `
        "-p:PublishReadyToRun=false" "-p:DebugSymbols=false" "-p:DebugType=None" `
        "-p:CopyOutputSymbolsToPublishDirectory=false" "-p:WebUIDirectory=$webDirectory"
    if ($LASTEXITCODE -ne 0) { throw "Desktop publish failed." }

    $engineDestination = Join-Path $releaseRoot "Runtime\Engine"
    if (Test-Path -LiteralPath $engineDestination) { throw "Engine destination already exists: $engineDestination" }
    New-Item -ItemType Directory -Path (Split-Path $engineDestination -Parent) -Force | Out-Null
    Copy-Item -LiteralPath $AiEngineBundle -Destination $engineDestination -Recurse -Force
    & $Python -B "scripts/build_ai_engine_bundle.py" --verify-bundle $engineDestination @featureArguments
    if ($LASTEXITCODE -ne 0) { throw "Published AI Engine verification failed." }

    @{
        enable_internal_oral_adenoma = [bool]$EnableInternalOralAdenoma
        enable_internal_paired_gnn = [bool]$EnableInternalPairedGnn
        allow_development_engine_fallback = $false
    } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $releaseRoot "desktop-settings.json") -Encoding utf8

    & $Python -B "scripts/generate_release_manifest.py" --root $releaseRoot --output (Join-Path $releaseRoot "release-integrity.json") --version-manifest (Join-Path $releaseRoot "version-manifest.json")
    if ($LASTEXITCODE -ne 0) { throw "Release integrity manifest generation failed." }
    $releaseChecks = @("-B", "scripts/verify_desktop_release.py", "--root", $releaseRoot, "--web-dir", $webDirectory) + $featureArguments
    & $Python @releaseChecks
    if ($LASTEXITCODE -ne 0) { throw "Desktop release verification failed." }

    if ($RunSmoke) {
        $smoke = & (Join-Path $PSScriptRoot "smoke_windows_desktop.ps1") -ApplicationDirectory $releaseRoot -TimeoutSeconds 420 | ConvertFrom-Json
        if ($smoke.status -ne "passed" -or $smoke.process_exit_code -ne 0) {
            throw "Packaged desktop smoke test failed."
        }
    }

    # Include hidden files and expose the final ZIP name only after byte verification.
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [IO.Compression.ZipFile]::CreateFromDirectory($releaseRoot, $pendingArchive)
    & $Python @releaseChecks --zip $pendingArchive
    if ($LASTEXITCODE -ne 0) { throw "Portable ZIP verification failed." }
    [IO.File]::Move($pendingArchive, $archivePath)

    [pscustomobject]@{
        status = "success"
        release_directory = $releaseRoot
        portable_archive = $archivePath
        application_version = $versions.application
        model_version = $versions.model
        nuget_mode = $NuGetMode
    } | ConvertTo-Json
}
finally {
    foreach ($name in $changed) {
        [Environment]::SetEnvironmentVariable($name, [NullString]::Value, "Process")
    }
    foreach ($name in $original.Keys) {
        if ($changed -contains $name) {
            [Environment]::SetEnvironmentVariable($name, $original[$name], "Process")
        }
    }
    Pop-Location
}
