# Transparent one-click / one-line Windows installer and launcher for
# *typesafe logo finder (josh-p-dev/jev_logo_finder).
#
# Local usage (inside repo or extracted release zip):
#   .\install-and-run.ps1
#   .\install-and-run.ps1 --web --no-audio
#   .\install-and-run.ps1 my_board.jpg my_logo.png --where "the left logo"
#
# Remote one-liner:
#   irm https://raw.githubusercontent.com/josh-p-dev/jev_logo_finder/main/install-and-run.ps1 | iex
#
# Installs strictly into a local .venv inside the project folder and never
# modifies your global Python packages.

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

$RepoOwner = 'josh-p-dev'
$RepoName = 'jev_logo_finder'
$TargetVersion = '1.2.3'
$DefaultReleaseZipUrl = "https://github.com/$RepoOwner/$RepoName/releases/latest/download/typesafe-logo-finder-v1.2.3.zip"
$DefaultMainZipUrl = "https://github.com/$RepoOwner/$RepoName/archive/refs/heads/main.zip"

function Write-Banner {
    Write-Host ''
    Write-Host '============================================================' -ForegroundColor Magenta
    Write-Host '  *typesafe logo finder  //  jev-1.16.0 isolated launcher' -ForegroundColor Cyan
    Write-Host '============================================================' -ForegroundColor Magenta
}

function Write-Step {
    param([string]$Tag, [string]$Message)
    Write-Host "[$Tag] " -ForegroundColor Cyan -NoNewline
    Write-Host $Message -ForegroundColor White
}

function Write-Ok {
    param([string]$Message)
    Write-Host '[OK] ' -ForegroundColor Green -NoNewline
    Write-Host $Message -ForegroundColor Gray
}

function Write-WarnLine {
    param([string]$Message)
    Write-Host '[WARN] ' -ForegroundColor Yellow -NoNewline
    Write-Host $Message -ForegroundColor Yellow
}

function Write-FailLine {
    param([string]$Message)
    Write-Host '[ERROR] ' -ForegroundColor Red -NoNewline
    Write-Host $Message -ForegroundColor Red
}

function Test-RepoRoot {
    param([string]$Path)
    if ([string]::IsNullOrWhiteSpace($Path)) { return $false }
    if (-not (Test-Path -LiteralPath $Path -PathType Container)) { return $false }
    $hasReqs = Test-Path -LiteralPath (Join-Path $Path 'requirements.txt') -PathType Leaf
    $hasEntry = (Test-Path -LiteralPath (Join-Path $Path 'launch.py') -PathType Leaf) -or
                (Test-Path -LiteralPath (Join-Path $Path 'finder.py') -PathType Leaf)
    return ($hasReqs -and $hasEntry)
}

function Resolve-LauncherArgs {
    param(
        [string[]]$RawArgs,
        [string]$BaseDir
    )
    $resolved = @()
    foreach ($item in @($RawArgs)) {
        if ($null -eq $item) { continue }
        if ($item.Length -gt 0 -and -not $item.StartsWith('-')) {
            $candidate = if ([System.IO.Path]::IsPathRooted($item)) {
                $item
            } else {
                Join-Path $BaseDir $item
            }
            if (Test-Path -LiteralPath $candidate) {
                $resolved += (Resolve-Path -LiteralPath $candidate).Path
                continue
            }
        }
        $resolved += $item
    }
    return ,$resolved
}

function Invoke-SafeDownload {
    param(
        [string]$Uri,
        [string]$OutFile
    )
    try {
        [Net.ServicePointManager]::SecurityProtocol =
            [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    } catch {
        # Modern .NET runtimes manage TLS defaults automatically.
    }

    $params = @{
        Uri     = $Uri
        OutFile = $OutFile
        Headers = @{ 'User-Agent' = 'typesafe-logo-finder-installer/1.0' }
    }
    if ($PSVersionTable.ContainsKey('PSEdition') -and $PSVersionTable.PSEdition -eq 'Desktop') {
        $params['UseBasicParsing'] = $true
    }
    $prevProgress = $ProgressPreference
    $ProgressPreference = 'SilentlyContinue'
    try {
        Invoke-WebRequest @params
    } finally {
        $ProgressPreference = $prevProgress
    }
}

function Install-RepoBundle {
    param([string]$TargetDir)

    $tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("typesafe-logo-finder-" + [Guid]::NewGuid().ToString('N'))
    $zipFile = Join-Path $tempRoot 'bundle.zip'
    $extractDir = Join-Path $tempRoot 'extracted'
    New-Item -ItemType Directory -Path $extractDir -Force | Out-Null

    try {
        $urls = @()
        if (-not [string]::IsNullOrWhiteSpace($env:TYPESAFE_LOGO_FINDER_ARCHIVE_URL)) {
            $urls += $env:TYPESAFE_LOGO_FINDER_ARCHIVE_URL
        } else {
            $urls += $DefaultReleaseZipUrl
            $urls += $DefaultMainZipUrl
        }

        $downloadedFrom = $null
        $lastError = $null
        foreach ($url in $urls) {
            Write-Step '1/3' "Downloading release bundle from $url ..."
            try {
                Invoke-SafeDownload -Uri $url -OutFile $zipFile
                if ((Test-Path -LiteralPath $zipFile -PathType Leaf) -and ((Get-Item -LiteralPath $zipFile).Length -gt 0)) {
                    $downloadedFrom = $url
                    break
                }
            } catch {
                $lastError = $_.Exception.Message
                Write-WarnLine "Could not fetch $url ($lastError); trying fallback..."
            }
        }

        if (-not $downloadedFrom) {
            throw "Failed to download release archive from GitHub. Last error: $lastError"
        }

        Expand-Archive -LiteralPath $zipFile -DestinationPath $extractDir -Force

        $sourceDir = $null
        if (Test-RepoRoot $extractDir) {
            $sourceDir = $extractDir
        } else {
            $childDirs = @(Get-ChildItem -LiteralPath $extractDir -Directory)
            foreach ($dir in $childDirs) {
                if (Test-RepoRoot $dir.FullName) {
                    $sourceDir = $dir.FullName
                    break
                }
            }
        }

        if (-not $sourceDir) {
            throw 'Downloaded archive did not contain requirements.txt and launcher files.'
        }

        New-Item -ItemType Directory -Path $TargetDir -Force | Out-Null
        foreach ($entry in @(Get-ChildItem -LiteralPath $sourceDir -Force)) {
            if ($entry.Name -eq '.venv' -or $entry.Name -eq '.local' -or $entry.Name -eq '.git') {
                continue
            }
            $dest = Join-Path $TargetDir $entry.Name
            if (Test-Path -LiteralPath $dest) {
                Remove-Item -LiteralPath $dest -Recurse -Force
            }
            Copy-Item -LiteralPath $entry.FullName -Destination $dest -Recurse -Force
        }

        Write-Ok "Installed source bundle to $TargetDir"
    } finally {
        Remove-Item -LiteralPath $tempRoot -Recurse -Force -ErrorAction SilentlyContinue
    }
}

function Find-Python310Plus {
    $candidates = @(
        @{ Exe = 'py';      Prefix = @('-3.13') },
        @{ Exe = 'py';      Prefix = @('-3.12') },
        @{ Exe = 'py';      Prefix = @('-3.11') },
        @{ Exe = 'py';      Prefix = @('-3.10') },
        @{ Exe = 'py';      Prefix = @('-3')    },
        @{ Exe = 'python';  Prefix = @()        },
        @{ Exe = 'python3'; Prefix = @()        }
    )

    $probeCode = "import sys; print('{0}.{1}.{2}'.format(*sys.version_info[:3])); raise SystemExit(0 if sys.version_info >= (3, 10) else 1)"

    foreach ($cand in $candidates) {
        $cmd = Get-Command -Name $cand.Exe -ErrorAction SilentlyContinue | Select-Object -First 1
        if (-not $cmd) { continue }

        $exePath = $cmd.Source
        $prefix = @($cand.Prefix)
        $prevPref = $ErrorActionPreference
        try {
            $ErrorActionPreference = 'Continue'
            $out = & $exePath @prefix -c $probeCode 2>$null
            $code = $LASTEXITCODE
        } catch {
            $code = 1
            $out = $null
        } finally {
            $ErrorActionPreference = $prevPref
        }

        $verText = (@($out) -join '').Trim()
        if ($code -eq 0 -and $verText -match '^\d+\.\d+\.\d+$') {
            return @{
                Exe     = $exePath
                Prefix  = $prefix
                Version = $verText
            }
        }
    }

    return $null
}

function Show-MissingPythonHelp {
    Write-Host ''
    Write-FailLine 'Python 3.10+ is required, and neither uv nor Python 3.10+ was found on PATH.'
    Write-Host ''
    Write-Host 'Install Python 3.10+ (or uv) with one of these options, then re-run:' -ForegroundColor White
    Write-Host '  1) Windows winget (Python 3.12):  winget install -e --id Python.Python.3.12' -ForegroundColor Cyan
    Write-Host '  2) Windows winget (uv - fastest): winget install -e --id astral-sh.uv' -ForegroundColor Cyan
    Write-Host '  3) Official installer:            https://www.python.org/downloads/' -ForegroundColor Cyan
    Write-Host '     (Remember to check "Add python.exe to PATH" during installation.)' -ForegroundColor DarkGray
    Write-Host ''
}

function Invoke-TypesafeInstaller {
    param(
        [string[]]$LauncherArgs,
        [string]$CallerCwd,
        [string]$ScriptDir
    )

    Write-Banner

    # Step 1: Locate local repository or download standalone bundle
    $repoRoot = $null
    if (Test-RepoRoot $ScriptDir) {
        $repoRoot = (Resolve-Path -LiteralPath $ScriptDir).Path
        Write-Step '1/3' "Using local project folder: $repoRoot"
    } elseif (Test-RepoRoot $CallerCwd) {
        $repoRoot = (Resolve-Path -LiteralPath $CallerCwd).Path
        Write-Step '1/3' "Using current project folder: $repoRoot"
    } else {
        $installDir = if (-not [string]::IsNullOrWhiteSpace($env:TYPESAFE_LOGO_FINDER_DIR)) {
            $env:TYPESAFE_LOGO_FINDER_DIR
        } else {
            Join-Path $HOME 'typesafe-logo-finder'
        }

        $forceUpdate = ($env:TYPESAFE_LOGO_FINDER_UPDATE -eq '1')
        $installedVersion = ''
        $initPy = Join-Path $installDir 'jev_finder\__init__.py'
        if (Test-Path -LiteralPath $initPy -PathType Leaf) {
            $initRaw = Get-Content -LiteralPath $initPy -Raw -ErrorAction SilentlyContinue
            if ($initRaw -match '__version__\s*=\s*["'']([^"'']+)["'']') {
                $installedVersion = $Matches[1]
            }
        }
        $needsUpgrade = ($installedVersion -ne $TargetVersion)
        if ((Test-RepoRoot $installDir) -and (-not $forceUpdate) -and (-not $needsUpgrade)) {
            $repoRoot = (Resolve-Path -LiteralPath $installDir).Path
            Write-Step '1/3' "Using existing installation (v$installedVersion): $repoRoot"
            Write-Host '      (Set $env:TYPESAFE_LOGO_FINDER_UPDATE="1" to refresh files.)' -ForegroundColor DarkGray
        } else {
            if ((Test-RepoRoot $installDir) -and $needsUpgrade -and (-not $forceUpdate)) {
                Write-Step '1/3' "Upgrading installation ($installedVersion -> $TargetVersion)..."
            }
            Install-RepoBundle -TargetDir $installDir
            $repoRoot = (Resolve-Path -LiteralPath $installDir).Path
        }
    }

    $venvDir = Join-Path $repoRoot '.venv'
    $venvPython = Join-Path $venvDir 'Scripts\python.exe'
    $reqFile = Join-Path $repoRoot 'requirements.txt'
    $stampFile = Join-Path $venvDir '.deps.sha256'

    # Step 2: Provision isolated .venv and install requirements.txt
    $uvCmd = Get-Command -Name 'uv' -ErrorAction SilentlyContinue | Select-Object -First 1
    $uvExe = if ($uvCmd) { $uvCmd.Source } else { $null }

    if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
        if ($uvExe) {
            Write-Step '2/3' 'Creating isolated .venv with uv (global Python stays untouched)...'
            $prevPref = $ErrorActionPreference
            try {
                $ErrorActionPreference = 'Continue'
                & $uvExe venv --python '>=3.10' $venvDir
                $uvCode = $LASTEXITCODE
            } finally {
                $ErrorActionPreference = $prevPref
            }
            if ($uvCode -ne 0 -or -not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
                Write-WarnLine 'uv venv did not succeed; falling back to local Python 3.10+...'
                $uvExe = $null
            }
        }

        if (-not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
            $pyInfo = Find-Python310Plus
            if (-not $pyInfo) {
                Show-MissingPythonHelp
                $script:InstallerExitCode = 1
                return
            }
            Write-Step '2/3' "Creating isolated .venv with Python $($pyInfo.Version) (global Python stays untouched)..."
            $pyPrefix = @($pyInfo.Prefix)
            & $pyInfo.Exe @pyPrefix -m venv $venvDir
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $venvPython -PathType Leaf)) {
                Write-FailLine "Failed to create virtual environment at $venvDir."
                $script:InstallerExitCode = 1
                return
            }
        }
        Write-Ok "Created isolated environment at $venvDir"
    } else {
        Write-Step '2/3' "Reusing isolated .venv at $venvDir"
    }

    $reqHash = (Get-FileHash -Algorithm SHA256 -LiteralPath $reqFile).Hash.ToLowerInvariant()
    $existingHash = ''
    if (Test-Path -LiteralPath $stampFile -PathType Leaf) {
        $existingHash = (Get-Content -LiteralPath $stampFile -Raw -ErrorAction SilentlyContinue).Trim().ToLowerInvariant()
    }

    $needsInstall = ($existingHash -ne $reqHash) -or ($env:TYPESAFE_LOGO_FINDER_REINSTALL -eq '1')
    if ($needsInstall) {
        if ($uvExe) {
            Write-Step '2/3' 'Installing dependencies into .venv with uv...'
            & $uvExe pip install --python $venvPython -r $reqFile
        } else {
            Write-Step '2/3' 'Installing dependencies into .venv with pip...'
            & $venvPython -m pip install --disable-pip-version-check -r $reqFile
        }
        if ($LASTEXITCODE -ne 0) {
            Write-FailLine 'Dependency installation into .venv failed.'
            $script:InstallerExitCode = 1
            return
        }
        Set-Content -LiteralPath $stampFile -Value $reqHash -Encoding ASCII -NoNewline
        Write-Ok 'Dependencies installed into isolated .venv.'
    } else {
        Write-Ok 'Dependencies up to date in .venv.'
    }

    if ($env:TYPESAFE_LOGO_FINDER_NO_LAUNCH -eq '1') {
        Write-Ok 'Setup complete (TYPESAFE_LOGO_FINDER_NO_LAUNCH=1; skipping launch).'
        $script:InstallerExitCode = 0
        return
    }

    # Step 3: Launch interactive launcher (forwarding all extra arguments)
    $resolvedArgs = @(Resolve-LauncherArgs -RawArgs $LauncherArgs -BaseDir $CallerCwd)
    $launchPy = Join-Path $repoRoot 'launch.py'
    $finderPy = Join-Path $repoRoot 'finder.py'

    if (Test-Path -LiteralPath $launchPy -PathType Leaf) {
        $entryScript = $launchPy
        $entryLabel = 'launch.py'
    } elseif (Test-Path -LiteralPath $finderPy -PathType Leaf) {
        Write-WarnLine 'launch.py is not present in this checkout; falling back to finder.py.'
        $entryScript = $finderPy
        $entryLabel = 'finder.py'
    } else {
        Write-FailLine "Neither launch.py nor finder.py was found in $repoRoot."
        $script:InstallerExitCode = 1
        return
    }

    Write-Step '3/3' "Launching $entryLabel ..."
    Push-Location -LiteralPath $repoRoot
    try {
        & $venvPython $entryScript @resolvedArgs
        $runExit = $LASTEXITCODE
    } finally {
        Pop-Location
    }

    if ($null -eq $runExit) {
        $script:InstallerExitCode = 0
    } else {
        $script:InstallerExitCode = [int]$runExit
    }
}

$callerArgs = @($args)
$callerCwd = (Get-Location).Path
$scriptPath = ''
if ($null -ne $MyInvocation -and $null -ne $MyInvocation.MyCommand) {
    $pathProp = $MyInvocation.MyCommand.PSObject.Properties['Path']
    if ($null -ne $pathProp -and -not [string]::IsNullOrEmpty([string]$pathProp.Value)) {
        $scriptPath = [string]$pathProp.Value
    }
}
$isDirectFile = -not [string]::IsNullOrEmpty($scriptPath)
$scriptDir = if ($isDirectFile) { Split-Path -Parent $scriptPath } else { '' }

$script:InstallerExitCode = 0
try {
    Invoke-TypesafeInstaller -LauncherArgs $callerArgs -CallerCwd $callerCwd -ScriptDir $scriptDir
} catch {
    Write-FailLine $_.Exception.Message
    $script:InstallerExitCode = 1
}

if ($isDirectFile) {
    exit $script:InstallerExitCode
} else {
    $global:LASTEXITCODE = $script:InstallerExitCode
}
