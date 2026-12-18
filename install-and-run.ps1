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
$TargetVersion = '1.3.0'
$DefaultReleaseZipUrl = "https://github.com/$RepoOwner/$RepoName/releases/download/v1.3.0/typesafe-logo-finder-v1.3.0.zip"
$DefaultSha256SumsUrl = "https://github.com/$RepoOwner/$RepoName/releases/download/v1.3.0/SHA256SUMS.txt"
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
    if ([string]::IsNullOrWhiteSpace($Uri)) {
        throw 'Download URI or local path must not be empty.'
    }
    $trimmedUri = $Uri.Trim()

    if ($trimmedUri -match '^[Ff][Ii][Ll][Ee]://') {
        $localPath = ([System.Uri]$trimmedUri).LocalPath
        if (-not (Test-Path -LiteralPath $localPath -PathType Leaf)) {
            throw "Local file not found: $localPath"
        }
        Copy-Item -LiteralPath $localPath -Destination $OutFile -Force
        return
    }

    if ($trimmedUri -notmatch '^[A-Za-z][A-Za-z0-9+.-]*://') {
        if (-not (Test-Path -LiteralPath $trimmedUri -PathType Leaf)) {
            throw "Local file not found: $trimmedUri"
        }
        Copy-Item -LiteralPath $trimmedUri -Destination $OutFile -Force
        return
    }

    try {
        [Net.ServicePointManager]::SecurityProtocol =
            [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    } catch {
        # Modern .NET runtimes manage TLS defaults automatically.
    }

    $params = @{
        Uri     = $trimmedUri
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

function Get-ArchiveFileName {
    param([string]$Source)
    $clean = ($Source.Trim() -split '[?#]', 2)[0]
    if ($clean -match '^(?:.*[/\\])([^/\\]+)$') {
        return $Matches[1]
    }
    return $clean
}

function Get-SiblingChecksumUrls {
    param([string]$Source)
    $clean = ($Source.Trim() -split '[?#]', 2)[0]
    if ($clean -match '^(.*[/\\])([^/\\]+)$') {
        $prefix = $Matches[1]
        $fileName = $Matches[2]
        return @("${prefix}SHA256SUMS.txt", "${prefix}${fileName}.sha256")
    }
    return @('SHA256SUMS.txt', "${clean}.sha256")
}

function Resolve-ExpectedSha256FromManifest {
    param(
        [string]$ManifestPath,
        [string]$ArchiveFileName
    )
    if (-not (Test-Path -LiteralPath $ManifestPath -PathType Leaf)) {
        throw "Checksum manifest file not found: $ManifestPath"
    }
    $rawLines = @(Get-Content -LiteralPath $ManifestPath -Encoding UTF8)
    $foundHash = $null
    $lineNo = 0
    foreach ($rawLine in $rawLines) {
        $lineNo++
        if ($null -eq $rawLine) { continue }
        $line = ([string]$rawLine).Trim()
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        if ($line.StartsWith('#')) { continue }
        if ($line -notmatch '^([0-9A-Fa-f]{64})[ \t]+(.+)$') {
            throw "Malformed SHA-256 manifest entry at line ${lineNo}: $line"
        }
        $digest = $Matches[1].ToLowerInvariant()
        $entryName = $Matches[2].Trim()
        if ($entryName.StartsWith('*')) {
            $entryName = $entryName.Substring(1)
        }
        if ($entryName.StartsWith('./')) {
            $entryName = $entryName.Substring(2)
        }
        if ([string]::Equals($entryName, $ArchiveFileName, [System.StringComparison]::Ordinal)) {
            if ($null -ne $foundHash -and -not [string]::Equals($foundHash, $digest, [System.StringComparison]::Ordinal)) {
                throw "Conflicting SHA-256 entries for '$ArchiveFileName' in checksum manifest."
            }
            $foundHash = $digest
        }
    }
    if ([string]::IsNullOrEmpty($foundHash)) {
        throw "Checksum manifest does not contain an entry for '$ArchiveFileName'."
    }
    return $foundHash
}

function Get-Sha256Hex {
    param([string]$LiteralPath)
    $resolved = (Resolve-Path -LiteralPath $LiteralPath).Path
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $stream = [System.IO.File]::OpenRead($resolved)
        try {
            $hashBytes = $sha.ComputeHash($stream)
        } finally {
            $stream.Dispose()
        }
    } finally {
        $sha.Dispose()
    }
    return ([System.BitConverter]::ToString($hashBytes).Replace('-', '').ToLowerInvariant())
}

function Resolve-VenvPython {
    param([string]$VenvDir)
    $winCandidate = Join-Path $VenvDir 'Scripts\python.exe'
    if (Test-Path -LiteralPath $winCandidate -PathType Leaf) {
        return $winCandidate
    }
    $posixCandidate = Join-Path $VenvDir 'bin/python'
    if (Test-Path -LiteralPath $posixCandidate -PathType Leaf) {
        return $posixCandidate
    }
    return $winCandidate
}

function Expand-ZipArchive {
    param(
        [string]$ZipPath,
        [string]$DestinationPath
    )
    if (Test-Path -LiteralPath $DestinationPath) {
        Remove-Item -LiteralPath $DestinationPath -Recurse -Force
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem -ErrorAction SilentlyContinue
    [System.IO.Compression.ZipFile]::ExtractToDirectory(
        (Resolve-Path -LiteralPath $ZipPath).Path,
        $DestinationPath
    )
}

function Install-RepoBundle {
    param([string]$TargetDir)

    $customArchiveUrl = $env:TYPESAFE_LOGO_FINDER_ARCHIVE_URL
    $expectedShaEnv = $env:TYPESAFE_LOGO_FINDER_EXPECTED_SHA256
    $shaSumsUrlEnv = $env:TYPESAFE_LOGO_FINDER_SHA256SUMS_URL
    $allowUnverifiedMain = [string]::Equals(
        [string]$env:TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN,
        '1',
        [System.StringComparison]::Ordinal
    )

    $isCustomArchive = -not [string]::IsNullOrWhiteSpace($customArchiveUrl)
    $hasDirectSha = -not [string]::IsNullOrWhiteSpace($expectedShaEnv)
    $hasExplicitManifest = -not [string]::IsNullOrWhiteSpace($shaSumsUrlEnv)
    $canFallbackToMain = (-not $isCustomArchive) -and (-not $hasDirectSha) -and (-not $hasExplicitManifest) -and $allowUnverifiedMain

    $directExpectedSha = $null
    if ($hasDirectSha) {
        $trimmedSha = $expectedShaEnv.Trim()
        if ($trimmedSha -notmatch '^[0-9A-Fa-f]{64}$') {
            throw "Invalid TYPESAFE_LOGO_FINDER_EXPECTED_SHA256 value: expected a 64-character hexadecimal SHA-256 digest."
        }
        $directExpectedSha = $trimmedSha.ToLowerInvariant()
    }

    $tempRoot = Join-Path ([System.IO.Path]::GetTempPath()) ("typesafe-logo-finder-" + [Guid]::NewGuid().ToString('N'))
    $zipFile = Join-Path $tempRoot 'bundle.zip'
    $manifestFile = Join-Path $tempRoot 'SHA256SUMS.txt'
    $extractDir = Join-Path $tempRoot 'extracted'
    New-Item -ItemType Directory -Path $tempRoot -Force | Out-Null

    try {
        $primaryUrl = if ($isCustomArchive) { $customArchiveUrl.Trim() } else { $DefaultReleaseZipUrl }
        $archiveFileName = Get-ArchiveFileName -Source $primaryUrl
        $usingUnverifiedMain = $false

        Write-Step '1/3' "Downloading release bundle from $primaryUrl ..."
        $primaryDownloaded = $false
        $primaryError = $null
        try {
            Invoke-SafeDownload -Uri $primaryUrl -OutFile $zipFile
            if ((Test-Path -LiteralPath $zipFile -PathType Leaf) -and ((Get-Item -LiteralPath $zipFile).Length -gt 0)) {
                $primaryDownloaded = $true
            } else {
                $primaryError = 'Downloaded archive was empty.'
            }
        } catch {
            $primaryError = $_.Exception.Message
        }

        if (-not $primaryDownloaded) {
            Remove-Item -LiteralPath $zipFile -Force -ErrorAction SilentlyContinue
            if ($canFallbackToMain) {
                Write-WarnLine "Could not fetch tagged release $primaryUrl ($primaryError)."
                Write-WarnLine "TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN=1 is set: falling back to UNVERIFIED $DefaultMainZipUrl (SHA-256 verification bypassed!)."
                Invoke-SafeDownload -Uri $DefaultMainZipUrl -OutFile $zipFile
                if (-not ((Test-Path -LiteralPath $zipFile -PathType Leaf) -and ((Get-Item -LiteralPath $zipFile).Length -gt 0))) {
                    throw "Failed to download unverified main archive from $DefaultMainZipUrl."
                }
                $usingUnverifiedMain = $true
            } else {
                $hint = if (-not $isCustomArchive) {
                    ' (Unverified main.zip fallback is disabled; set TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN=1 to override.)'
                } else {
                    ''
                }
                throw "Failed to download release archive from $primaryUrl ($primaryError).$hint"
            }
        }

        if (-not $usingUnverifiedMain) {
            $expectedSha = $null
            if ($null -ne $directExpectedSha) {
                $expectedSha = $directExpectedSha
            } elseif ($hasExplicitManifest) {
                $manifestUrl = $shaSumsUrlEnv.Trim()
                Write-Step '1/3' "Fetching SHA-256 checksum manifest from $manifestUrl ..."
                try {
                    Invoke-SafeDownload -Uri $manifestUrl -OutFile $manifestFile
                } catch {
                    Remove-Item -LiteralPath $zipFile -Force -ErrorAction SilentlyContinue
                    throw "Failed to download checksum manifest from $manifestUrl ($($_.Exception.Message)). Deleted unverified archive and aborted before extraction."
                }
                try {
                    $expectedSha = Resolve-ExpectedSha256FromManifest -ManifestPath $manifestFile -ArchiveFileName $archiveFileName
                } catch {
                    Remove-Item -LiteralPath $zipFile -Force -ErrorAction SilentlyContinue
                    throw "$($_.Exception.Message) Deleted unverified archive and aborted before extraction."
                }
            } elseif ($isCustomArchive) {
                $siblings = @(Get-SiblingChecksumUrls -Source $primaryUrl)
                $manifestFetched = $false
                foreach ($sibUrl in $siblings) {
                    try {
                        Invoke-SafeDownload -Uri $sibUrl -OutFile $manifestFile
                        if (Test-Path -LiteralPath $manifestFile -PathType Leaf) {
                            $manifestFetched = $true
                            Write-Step '1/3' "Loaded sibling checksum manifest from $sibUrl"
                            break
                        }
                    } catch {
                        Remove-Item -LiteralPath $manifestFile -Force -ErrorAction SilentlyContinue
                    }
                }
                if (-not $manifestFetched) {
                    Remove-Item -LiteralPath $zipFile -Force -ErrorAction SilentlyContinue
                    throw "Failed to fetch checksum manifest for '$archiveFileName' (tried $($siblings[0]) and $($siblings[1])). Deleted unverified archive and aborted before extraction."
                }
                try {
                    $expectedSha = Resolve-ExpectedSha256FromManifest -ManifestPath $manifestFile -ArchiveFileName $archiveFileName
                } catch {
                    Remove-Item -LiteralPath $zipFile -Force -ErrorAction SilentlyContinue
                    throw "$($_.Exception.Message) Deleted unverified archive and aborted before extraction."
                }
            } else {
                Write-Step '1/3' "Fetching SHA-256 checksum manifest from $DefaultSha256SumsUrl ..."
                $manifestFetched = $false
                $manifestErr = $null
                try {
                    Invoke-SafeDownload -Uri $DefaultSha256SumsUrl -OutFile $manifestFile
                    if (Test-Path -LiteralPath $manifestFile -PathType Leaf) {
                        $manifestFetched = $true
                    }
                } catch {
                    $manifestErr = $_.Exception.Message
                }

                if (-not $manifestFetched) {
                    Remove-Item -LiteralPath $zipFile -Force -ErrorAction SilentlyContinue
                    if ($canFallbackToMain) {
                        Write-WarnLine "Could not fetch checksum manifest $DefaultSha256SumsUrl ($manifestErr)."
                        Write-WarnLine "TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN=1 is set: falling back to UNVERIFIED $DefaultMainZipUrl (SHA-256 verification bypassed!)."
                        Invoke-SafeDownload -Uri $DefaultMainZipUrl -OutFile $zipFile
                        if (-not ((Test-Path -LiteralPath $zipFile -PathType Leaf) -and ((Get-Item -LiteralPath $zipFile).Length -gt 0))) {
                            throw "Failed to download unverified main archive from $DefaultMainZipUrl."
                        }
                        $usingUnverifiedMain = $true
                    } else {
                        throw "Failed to download SHA-256 checksum manifest from $DefaultSha256SumsUrl ($manifestErr). Deleted unverified archive and aborted before extraction (set TYPESAFE_LOGO_FINDER_ALLOW_UNVERIFIED_MAIN=1 to explicitly allow unverified main.zip fallback)."
                    }
                } else {
                    try {
                        $expectedSha = Resolve-ExpectedSha256FromManifest -ManifestPath $manifestFile -ArchiveFileName $archiveFileName
                    } catch {
                        Remove-Item -LiteralPath $zipFile -Force -ErrorAction SilentlyContinue
                        throw "$($_.Exception.Message) Deleted unverified archive and aborted before extraction."
                    }
                }
            }

            if (-not $usingUnverifiedMain) {
                $actualSha = Get-Sha256Hex -LiteralPath $zipFile
                if (-not [string]::Equals($actualSha, $expectedSha, [System.StringComparison]::Ordinal)) {
                    Remove-Item -LiteralPath $zipFile -Force -ErrorAction SilentlyContinue
                    throw "SHA-256 verification failed for '$archiveFileName'! Expected: $expectedSha | Actual: $actualSha. Deleted unverified archive and aborted before extraction."
                }
                Write-Ok "Verified SHA-256 for $archiveFileName ($actualSha)"
            }
        }

        Expand-ZipArchive -ZipPath $zipFile -DestinationPath $extractDir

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
    $venvPython = Resolve-VenvPython -VenvDir $venvDir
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
            $venvPython = Resolve-VenvPython -VenvDir $venvDir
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
            $venvPython = Resolve-VenvPython -VenvDir $venvDir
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

    $reqHash = Get-Sha256Hex -LiteralPath $reqFile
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
