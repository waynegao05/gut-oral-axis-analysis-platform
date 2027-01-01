[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ApplicationDirectory,

    [ValidateRange(1, 2147483)]
    [int]$TimeoutSeconds = 420
)

$ErrorActionPreference = "Stop"
$applicationRoot = (Resolve-Path -LiteralPath $ApplicationDirectory).Path
$executable = Join-Path $applicationRoot "GutOralAxis.Desktop.exe"
$engineExecutable = Join-Path $applicationRoot "Runtime\Engine\goa-ai-engine.exe"
$applicationPri = Join-Path $applicationRoot "GutOralAxis.Desktop.pri"
$applicationXbf = Join-Path $applicationRoot "App.xbf"
$windowXbf = Join-Path $applicationRoot "MainWindow.xbf"
$applicationIcon = Join-Path $applicationRoot "Assets\AppIcon.ico"
$titleBarIcon = Join-Path $applicationRoot "Assets\AppIcon.png"
if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
    throw "Desktop executable is missing: $executable"
}
if (-not (Test-Path -LiteralPath $engineExecutable -PathType Leaf)) {
    throw "Bundled AI Engine is missing: $engineExecutable"
}
foreach ($resource in @(
    $applicationPri, $applicationXbf, $windowXbf, $applicationIcon, $titleBarIcon
    (Join-Path $applicationRoot "desktop-settings.json")
    (Join-Path $applicationRoot "WebUI\index.html")
    (Join-Path $applicationRoot "WebUI\assets\app.js")
)) {
    if (-not (Test-Path -LiteralPath $resource -PathType Leaf)) {
        throw "Published WinUI resource is missing: $resource"
    }
}
foreach ($path in @($executable, (Join-Path $applicationRoot "Runtime"), (Split-Path $engineExecutable), $engineExecutable)) {
    if ((Get-Item -LiteralPath $path).LinkType -in @("SymbolicLink", "Junction")) {
        throw "The desktop and engine must be local files in the supplied package."
    }
}

$repositoryRoot = Split-Path $PSScriptRoot -Parent
$outputs = Join-Path $repositoryRoot "outputs"
$validation = Join-Path $outputs "platform_validation_20261217"
foreach ($directory in @($outputs, $validation)) {
    if ([IO.Directory]::CreateDirectory($directory).LinkType -in @("SymbolicLink", "Junction")) {
        throw "Refusing a redirected validation directory."
    }
}
$runId = [guid]::NewGuid().ToString("N")
$testRoot = Join-Path $validation "winui_$runId"
New-Item -ItemType Directory -Path $testRoot | Out-Null
$profileRoot = Join-Path $testRoot "Profile"
$temporary = Join-Path $testRoot "Temp"
$overrides = @{
    GOA_DESKTOP_DATA_ROOT = $testRoot
    GOA_DESKTOP_SMOKE_RUN_ID = $runId
    GOA_DESKTOP_SMOKE_EXIT = "1"
    GOA_DESKTOP_ENGINE_EXECUTABLE = $null
    GOA_DESKTOP_PYTHON = $null
    GOA_DESKTOP_ENGINE_ROOT = $null
    PYTHONNOUSERSITE = "1"
    PYTHONDONTWRITEBYTECODE = "1"
    USERPROFILE = $profileRoot
    HOME = $profileRoot
    APPDATA = Join-Path $profileRoot "AppData\Roaming"
    LOCALAPPDATA = Join-Path $profileRoot "AppData\Local"
    TEMP = $temporary
    TMP = $temporary
}
foreach ($directory in @($overrides.APPDATA, $overrides.LOCALAPPDATA, $temporary)) {
    [IO.Directory]::CreateDirectory($directory) | Out-Null
}

# Keep the process environment changed only while the child inherits it (including on Windows PowerShell 5).
$original = [Environment]::GetEnvironmentVariables("Process")
foreach ($name in $original.Keys) {
    if ($name -match '^(GOA_|PYTHON|WEBVIEW2_|_?PYI_)' -and -not $overrides.ContainsKey($name)) {
        $overrides[$name] = $null
    }
}
try {
    foreach ($name in $overrides.Keys) {
        if ($null -eq $overrides[$name]) {
            [Environment]::SetEnvironmentVariable($name, [NullString]::Value, "Process")
        }
        else {
            [Environment]::SetEnvironmentVariable($name, $overrides[$name], "Process")
        }
    }
    $process = Start-Process -FilePath $executable -WorkingDirectory $applicationRoot -PassThru -WindowStyle Hidden
}
finally {
    # Windows variable names are case-insensitive, but the environment snapshot may not be.
    foreach ($name in $overrides.Keys) {
        [Environment]::SetEnvironmentVariable($name, [NullString]::Value, "Process")
    }
    foreach ($name in $original.Keys) {
        if ($overrides.ContainsKey($name)) {
            [Environment]::SetEnvironmentVariable($name, $original[$name], "Process")
        }
    }
}

try {
    # Retain the handle so Windows PowerShell can read ExitCode after WaitForExit.
    [void]$process.Handle
    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        if ($PSVersionTable.PSEdition -eq "Core") {
            $process.Kill($true)
        }
        else {
            $process.Kill()
        }
        $process.WaitForExit(10000) | Out-Null
        throw "Desktop smoke timed out after $TimeoutSeconds seconds. Data root: $testRoot"
    }
    $exitCode = $process.ExitCode
}
finally {
    $process.Dispose()
}
if ($exitCode -ne 0) {
    throw "Desktop smoke exited with code $exitCode. Data root: $testRoot"
}

$logDirectory = Join-Path $testRoot "Logs"
$manifest = Get-Content -Raw -LiteralPath (Join-Path $applicationRoot "Runtime\Engine\ai-engine-artifacts.json") | ConvertFrom-Json
$modelEvent = if ($manifest.features.external_models -and
    !(Test-Path -LiteralPath (Join-Path $applicationRoot "Models\ac_icam_real_outcome_pfs_v8.json"))) {
    "smoke.pharmacy_only"
} else { "smoke.v8_pfs" }
$requiredEvents = @(
    "application.start", "database.initialized", "engine.started", "application.ready",
    $(if ($manifest.features.external_models -and (Test-Path -LiteralPath (Join-Path $applicationRoot "Models\deploy_bundle"))) { "smoke.oral_axis" })
    "smoke.imported", "report.saved", "smoke.report_verified", $modelEvent,
    "smoke.pharmacy", "smoke.sqlite_history", "application.stop_requested", "engine.exited", "application.stop"
)
$next = 0
$logs = Get-ChildItem -LiteralPath $logDirectory -Filter "desktop-*.log" -File -ErrorAction SilentlyContinue | Sort-Object Name
foreach ($log in $logs) {
    foreach ($line in [IO.File]::ReadLines($log.FullName)) {
        if ($line -notmatch '^\S+ (INF|WRN|ERR) ([a-z0-9_.]+) ') {
            continue
        }
        $eventName = $Matches[2]
        if ($Matches[1] -eq "ERR" -or $eventName -eq "engine.stop_timeout") {
            throw "Desktop smoke recorded $eventName. Data root: $testRoot"
        }
        if ($next -lt $requiredEvents.Count -and $eventName -eq $requiredEvents[$next]) {
            $next++
        }
    }
}
if ($next -ne $requiredEvents.Count) {
    throw "Desktop smoke missing ordered event $($requiredEvents[$next]). Data root: $testRoot"
}
$database = Join-Path $testRoot "Data\Database\gut-oral-axis.db"
$reports = Join-Path $testRoot "Data\Reports"
$files = @(Get-ChildItem -LiteralPath $reports -Filter "*.json" -File -Recurse)
if ((Get-Item -LiteralPath $database).Length -le 0 -or $files.Count -ne 1 -or $files[0].Length -le 0) {
    throw "Desktop smoke did not persist the expected database and report. Data root: $testRoot"
}

[pscustomobject]@{
    status = "passed"
    application = $executable
    data_root = $testRoot
    logs = $logDirectory
    database = $database
    reports = $reports
    process_exit_code = $exitCode
} | ConvertTo-Json
