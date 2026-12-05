param(
    [string]$IndexUrl = 'https://pypi.tuna.tsinghua.edu.cn/simple',
    [string]$NpmRegistry = 'https://registry.npmmirror.com',
    [string]$PythonVersion = '3.12.10',
    [string]$PythonToolRoot = 'E:\Codex\Tools\Python312',
    [string]$PythonArchiveUrl = ''
)

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$venvPython = Join-Path $root '.venv\Scripts\python.exe'
$minimumPythonVersion = [Version]'3.11'
if (-not $PythonArchiveUrl) {
    $PythonArchiveUrl = "https://mirrors.huaweicloud.com/python/$PythonVersion/python-$PythonVersion-amd64.zip"
}

function Get-UsablePython([string]$Candidate) {
    if (-not $Candidate -or -not (Test-Path -LiteralPath $Candidate -PathType Leaf)) {
        return $null
    }

    try {
        $versionOutput = & $Candidate --version 2>$null
    }
    catch {
        return $null
    }
    if ($LASTEXITCODE -ne 0 -or $versionOutput -notmatch '^Python (?<version>\d+\.\d+\.\d+)') {
        return $null
    }

    $version = [Version]$Matches.version
    if ($version -lt $minimumPythonVersion) {
        return $null
    }
    return (Resolve-Path -LiteralPath $Candidate).Path
}

function Find-ProjectPython {
    $candidates = @(
        (Join-Path $PythonToolRoot 'python.exe')
        'C:\Python313\python.exe'
        'C:\Python312\python.exe'
        'C:\Python311\python.exe'
    )
    $pathPython = Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue
    if ($pathPython) {
        $candidates += $pathPython.Source
    }

    foreach ($candidate in $candidates) {
        $usablePython = Get-UsablePython $candidate
        if ($usablePython) {
            return $usablePython
        }
    }

    $launcher = Get-Command py.exe -CommandType Application -ErrorAction SilentlyContinue
    if ($launcher) {
        $launcherPython = & $launcher.Source -3 -c 'import sys; print(sys.executable)' 2>$null
        if ($LASTEXITCODE -eq 0) {
            return Get-UsablePython ($launcherPython | Select-Object -First 1)
        }
    }
    return $null
}

function Download-MirrorFile([string]$Url, [string]$Destination) {
    $curl = Get-Command curl.exe -CommandType Application -ErrorAction SilentlyContinue
    if (-not $curl) {
        throw 'curl.exe is required to download Python from the configured mirror.'
    }
    & $curl.Source --fail --location --retry 5 --retry-delay 2 --retry-all-errors --continue-at - --output $Destination $Url
    if ($LASTEXITCODE -ne 0) {
        throw "Download failed with exit code $($LASTEXITCODE): $Url"
    }
}

function Install-ProjectPython {
    $cacheRoot = 'E:\Codex\Cache\python'
    $archivePath = Join-Path $cacheRoot "python-$PythonVersion-amd64.zip"
    $manifestPath = Join-Path $cacheRoot "windows-$PythonVersion.json"
    New-Item -ItemType Directory -Force -Path $cacheRoot | Out-Null
    New-Item -ItemType Directory -Force -Path $PythonToolRoot | Out-Null

    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        Write-Host "Downloading the Python $PythonVersion release manifest from the Huawei Cloud mirror..."
        Download-MirrorFile "https://mirrors.huaweicloud.com/python/$PythonVersion/windows-$PythonVersion.json" $manifestPath
    }

    $manifest = Get-Content -Raw -LiteralPath $manifestPath | ConvertFrom-Json
    $versionParts = $PythonVersion.Split('.')
    $packageId = "pythoncore-$($versionParts[0]).$($versionParts[1])-64"
    $package = $manifest.versions | Where-Object { $_.id -eq $packageId } | Select-Object -First 1
    if (-not $package -or -not $package.hash.sha256) {
        throw "The release manifest has no SHA-256 for $packageId"
    }

    $expectedHash = $package.hash.sha256.ToUpperInvariant()
    $actualHash = if (Test-Path -LiteralPath $archivePath -PathType Leaf) {
        (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash
    }
    else {
        ''
    }
    if ($actualHash -ne $expectedHash) {
        if (Test-Path -LiteralPath $archivePath -PathType Leaf) {
            Remove-Item -LiteralPath $archivePath
        }
        Write-Host "Downloading Python $PythonVersion from the Huawei Cloud mirror..."
        Download-MirrorFile $PythonArchiveUrl $archivePath
        $actualHash = (Get-FileHash -LiteralPath $archivePath -Algorithm SHA256).Hash
        if ($actualHash -ne $expectedHash) {
            throw "Python archive SHA-256 mismatch: expected $expectedHash, got $actualHash"
        }
    }

    Write-Host "Extracting Python $PythonVersion under $PythonToolRoot..."
    Expand-Archive -LiteralPath $archivePath -DestinationPath $PythonToolRoot -Force
    $installedPython = Join-Path $PythonToolRoot 'python.exe'
    $usablePython = Get-UsablePython $installedPython
    if (-not $usablePython) {
        throw "Python installation did not produce a usable interpreter at $installedPython"
    }
    return $usablePython
}

function Ensure-IztroRuntime {
    $node = Get-Command node.exe -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $node) {
        throw 'node.exe is required for chart generation. Install Node.js and rerun setup.'
    }
    $npm = Get-Command npm.cmd -CommandType Application -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if (-not $npm) {
        throw 'npm.cmd is required to install the chart runtime dependencies.'
    }

    $vendorRoot = Join-Path $root 'vendor\iztro'
    Push-Location $vendorRoot
    try {
        $null = & $node.Source -e "require('./lib/index.js')" 2>&1
        if ($LASTEXITCODE -eq 0) {
            Write-Host 'iztro runtime dependencies are ready.'
            return
        }

        Write-Host "Installing iztro runtime dependencies from $NpmRegistry..."
        & $npm.Source ci --omit=dev --ignore-scripts "--registry=$NpmRegistry"
        if ($LASTEXITCODE -ne 0) {
            throw "iztro runtime dependency installation failed with exit code $LASTEXITCODE"
        }

        $null = & $node.Source -e "require('./lib/index.js')" 2>&1
        if ($LASTEXITCODE -ne 0) {
            throw 'iztro runtime dependency verification failed after npm ci.'
        }
    }
    finally {
        Pop-Location
    }
}

$basePython = Find-ProjectPython
if (-not $basePython) {
    $basePython = Install-ProjectPython
}
Write-Host "Base Python: $basePython"
$basePythonRoot = Split-Path -Parent $basePython
foreach ($launcher in @('venvlauncher.exe', 'venvwlauncher.exe')) {
    $launcherSource = Join-Path $basePythonRoot "Lib\venv\scripts\nt\$launcher"
    $launcherTarget = Join-Path $basePythonRoot $launcher
    if (-not (Test-Path -LiteralPath $launcherTarget) -and (Test-Path -LiteralPath $launcherSource)) {
        Copy-Item -LiteralPath $launcherSource -Destination $launcherTarget
    }
}

if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
    & $basePython -m venv (Join-Path $root '.venv')
    if ($LASTEXITCODE -ne 0) {
        throw "Virtual environment creation failed with exit code $LASTEXITCODE"
    }
}

Write-Host "Installing project dependencies from $IndexUrl..."
& $venvPython -m pip install --index-url $IndexUrl -e "${root}[deep,web]"
if ($LASTEXITCODE -ne 0) {
    throw "Project dependency installation failed with exit code $LASTEXITCODE"
}

& $venvPython -I (Join-Path $PSScriptRoot 'verify_project_env.py')
if ($LASTEXITCODE -ne 0) {
    throw "Project environment isolation verification failed with exit code $LASTEXITCODE"
}

Ensure-IztroRuntime
