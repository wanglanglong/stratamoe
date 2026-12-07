# undo install.ps1: take the folder off PATH and remove the tree again
#
#   uninstall.ps1                  remove this install; your .gguf files are
#                                  moved to ~\models, so they survive
#   uninstall.ps1 -Models          delete them instead
#   uninstall.ps1 -Purge           also remove settings, logs, chat history and
#                                  the 'strata' entry in pi's models.json
#   uninstall.ps1 -DryRun          say what it would remove, change nothing
#   uninstall.ps1 -Prefix FOLDER   where install.ps1 put it
#
# The .gguf files are the expensive part, so they are only ever deleted with
# -Models; a model that cannot be moved leaves the install in place rather than
# going with it. Nothing else is touched: the engine install (STRATA_HOME,
# default ~\strata) is a separate product with its own uninstaller.
param(
    [string]$Prefix = "$env:LOCALAPPDATA\stratamoe",
    [switch]$Models,
    [switch]$Purge,
    [switch]$DryRun
)
$ErrorActionPreference = "Stop"

$dest = Join-Path $Prefix "@PACKAGE@"
$rescue = Join-Path $HOME "models"
$state = Join-Path $HOME ".local\share\stratamoe"
$userModels = Join-Path $state "models"
$piConfig = Join-Path $HOME ".pi\agent\models.json"
$script:left = 0

function Say([string]$text) { Write-Host $text }
function Dry([string]$text) { Write-Host "would: $text" }
function Note([string]$text) { Write-Host "stratamoe-uninstall: $text" }

function Move-Models([string]$folder) {
    if (-not (Test-Path -LiteralPath $folder)) { return }
    foreach ($f in @(Get-ChildItem -LiteralPath $folder -Filter *.gguf -File -ErrorAction SilentlyContinue)) {
        if ($Models) {
            if ($DryRun) { Dry "del $($f.FullName)" }
            else { Remove-Item -LiteralPath $f.FullName -Force; Say "deleting $($f.FullName)" }
            continue
        }
        if ($DryRun) { Dry "move $($f.FullName) to $rescue\"; continue }
        if (-not (Test-Path -LiteralPath $rescue)) {
            New-Item -ItemType Directory -Force -Path $rescue | Out-Null
        }
        $target = Join-Path $rescue $f.Name
        if (Test-Path -LiteralPath $target) {
            Note "$target is already there: left $($f.FullName) where it is"
            $script:left = 1
            continue
        }
        Move-Item -LiteralPath $f.FullName -Destination $rescue
        Say "moved $($f.FullName) to $rescue"
    }
}

function Stop-Launchers {
    # on Windows a python running this copy holds its files open, which makes
    # the folder impossible to remove
    try {
        $procs = @(Get-CimInstance Win32_Process -ErrorAction Stop | Where-Object {
            $_.CommandLine -and $_.CommandLine -like "*$dest*" -and $_.ProcessId -ne $PID
        })
    } catch { return }
    foreach ($p in $procs) {
        if ($DryRun) { Dry "stop pid $($p.ProcessId)"; continue }
        Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
        Say "stopped pid $($p.ProcessId) ($($p.Name))"
    }
}

function Remove-Pi {
    # pi's models.json is pi's, but its 'strata' entry points at this install:
    # after a -Purge it would be a provider with nothing behind it
    if (-not (Test-Path -LiteralPath $piConfig)) { return }
    if ($DryRun) { Dry "drop the 'strata' provider from $piConfig"; return }
    try {
        $data = Get-Content -LiteralPath $piConfig -Raw | ConvertFrom-Json
    } catch {
        Note "$piConfig could not be read: left alone"
        return
    }
    if (-not $data.providers) { return }
    if (-not ($data.providers.PSObject.Properties.Name -contains "strata")) { return }
    $backup = "$piConfig.stratamoe-uninstall.bak"
    if (-not (Test-Path -LiteralPath $backup)) {
        Copy-Item -LiteralPath $piConfig -Destination $backup
    }
    $data.providers.PSObject.Properties.Remove("strata")
    $data | ConvertTo-Json -Depth 20 | Set-Content -LiteralPath $piConfig -Encoding utf8
    Say "dropped the 'strata' provider from $piConfig"
}

function Remove-State {
    # a system-wide install keeps its models folder in the data dir, so those
    # .gguf files are rescued before the folder goes
    Move-Models $userModels
    foreach ($d in @($state,
                     (Join-Path $HOME ".local\share\easymoe"),
                     (Join-Path $HOME ".config\easymoe"),
                     (Join-Path $HOME ".cache\easymoe"),
                     (Join-Path $HOME ".cache\stratamoe"))) {
        if (-not (Test-Path -LiteralPath $d)) { continue }
        if ($DryRun) { Dry "rd /s /q $d"; continue }
        Say "removing $d"
        Remove-Item -LiteralPath $d -Recurse -Force -ErrorAction SilentlyContinue
        if (Test-Path -LiteralPath $d) {
            Note "$d could not be removed completely"
            $script:left = 1
        }
    }
    Remove-Pi
}

if (-not (Test-Path -LiteralPath $dest)) {
    Say "nothing to remove: no @PACKAGE@ in $Prefix"
    if ($Purge) { Remove-State }
    if ($script:left -ne 0) { exit 1 }
    exit 0
}

Say "this removes @PACKAGE@ from $dest"
Stop-Launchers
Move-Models (Join-Path $dest "lib\stratamoe\models")

if ($DryRun) {
    Dry "rd /s /q $dest"
    Dry "take $dest off PATH"
} else {
    try {
        Remove-Item -LiteralPath $dest -Recurse -Force -ErrorAction Stop
        Say "removed $dest"
    } catch {
        Note "$dest could not be removed: $($_.Exception.Message)"
        Note "close stratamoe (and any python running it), then run this again"
        $script:left = 1
    }
}

$current = [Environment]::GetEnvironmentVariable("Path", "User")
if ($current) {
    $parts = @($current -split ";" | Where-Object { $_ })
    if ($parts -contains $dest) {
        if ($DryRun) {
            Dry "take $dest off PATH"
        } else {
            $kept = @($parts | Where-Object { $_ -ne $dest })
            [Environment]::SetEnvironmentVariable("Path", ($kept -join ";"), "User")
            Say "took $dest off PATH: open a new terminal to see it"
        }
    }
}

if ($Purge) { Remove-State }

if ($DryRun) {
    Say "(dry run: nothing was removed)"
    exit 0
}
if ($script:left -ne 0) {
    exit 1
}
Say "stratamoe is gone from $dest"
exit 0
