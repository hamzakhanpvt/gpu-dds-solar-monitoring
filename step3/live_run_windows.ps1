# Full live DDS run on one Windows PC (the Windows version of step3b_live.sbatch):
# 4 publishers (simulator v2, day 160 from 11:00) + 1 subscriber with the trained
# models, tuned QoS, 2,500 panels per message, 1 s ticks, anomaly scoring from tick 180.
#
# Usage (PowerShell, in the folder with the scripts, .venv active):
#   $env:RTI_LICENSE_FILE = "C:\path\to\rti_license.dat"
#   .\live_run_windows.ps1 -Panels 100000 -Mode gpu-pinned
#   .\live_run_windows.ps1 -Panels 100000 -Mode cpu
#   .\live_run_windows.ps1 -Panels 1000000 -Mode gpu-pinned
#   .\live_run_windows.ps1 -Panels 100000 -Mode gpu-pinned -Py "C:\path\to\python.exe"
param(
    [int]$Panels = 100000,
    [ValidateSet("gpu-pinned", "gpu-pageable", "cpu")] [string]$Mode = "gpu-pinned",
    [int]$Duration = 480,
    [string]$Py = ""
)

if (-not $env:RTI_LICENSE_FILE -or -not (Test-Path -LiteralPath $env:RTI_LICENSE_FILE)) {
    Write-Host "Set RTI_LICENSE_FILE to the license file first, e.g. `$env:RTI_LICENSE_FILE = 'C:\...\rti_license.dat'" -ForegroundColor Red
    exit 1
}

function Resolve-PythonExecutable {
    param([string]$RequestedPy)

    if (-not [string]::IsNullOrWhiteSpace($RequestedPy)) {
        if (Test-Path -LiteralPath $RequestedPy -PathType Leaf) {
            return (Resolve-Path -LiteralPath $RequestedPy).Path
        }
        $cmd = Get-Command -Name $RequestedPy -CommandType Application -ErrorAction SilentlyContinue
        if ($cmd) {
            return $cmd.Source
        }
        return $null
    }

    $venvPy = Join-Path -Path $PSScriptRoot -ChildPath ".venv\Scripts\python.exe"
    if (Test-Path -LiteralPath $venvPy -PathType Leaf) {
        return (Resolve-Path -LiteralPath $venvPy).Path
    }

    $defaultCmd = Get-Command -Name "python" -CommandType Application -ErrorAction SilentlyContinue
    if ($defaultCmd) {
        return $defaultCmd.Source
    }
    return $null
}

$pyExe = Resolve-PythonExecutable -RequestedPy $Py
if (-not $pyExe) {
    Write-Host "Could not find a valid Python executable for -Py '$Py'." -ForegroundColor Red
    Write-Host "Find your python.exe with: Get-ChildItem $env:USERPROFILE -Filter python.exe -Recurse -ErrorAction SilentlyContinue" -ForegroundColor Yellow
    exit 1
}

$env:SOLAR_DOMAIN = "49"
$ppg = 2500
$qos = "solar_batch_qos_tuned.xml"
$tag = "N${Panels}_${Mode}_p1_x1_desktop"
New-Item -ItemType Directory -Force results | Out-Null

& $pyExe -c "import time, platform; print('python exe:', '$pyExe', '| clock resolution (s):', time.get_clock_info('time').resolution, '| python', platform.python_version())"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Python probe failed with exit code $LASTEXITCODE." -ForegroundColor Red
    exit 1
}

Write-Host "################ $tag  (day 160 from 11:00, $Duration s) ################"

$subOut = "results/${tag}_sub.log"
$subErr = "results/${tag}_sub.err"

$subArgs = @(
    "solar_live_sub.py",
    "--panels", $Panels,
    "--ppg", $ppg,
    "--qos", $qos,
    "--mode", $Mode,
    "--models", "models",
    "--period", 1,
    "--duration", ($Duration + 60),
    "--out", "results/$tag"
)
$sub = Start-Process -FilePath $pyExe -ArgumentList $subArgs -NoNewWindow -PassThru `
    -RedirectStandardOutput $subOut -RedirectStandardError $subErr

if (-not $sub) {
    Write-Host "Failed to start subscriber process." -ForegroundColor Red
    exit 1
}

Start-Sleep -Seconds 15                                   # subscriber warms up its kernels first

$start = [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() + 12   # common first tick for all publishers
$pubs = @()
foreach ($p in 0..3) {
    $pubArgs = @(
        "solar_batch_pub.py",
        "--panels", $Panels,
        "--ppg", $ppg,
        "--qos", $qos,
        "--nprocs", 4,
        "--proc", $p,
        "--sim", "v2",
        "--sim-start-day", 160,
        "--sim-start-hour", 11,
        "--period", 1,
        "--time-scale", 1,
        "--duration", $Duration,
        "--start-at", $start,
        "--wait-sub", 30
    )
    $pubProc = Start-Process -FilePath $pyExe -ArgumentList $pubArgs -NoNewWindow -PassThru `
        -RedirectStandardOutput "results/${tag}_pub$p.log" -RedirectStandardError "results/${tag}_pub$p.err"
    if ($pubProc) {
        $pubs += $pubProc
    }
}

Write-Host "running... (about $([math]::Round(($Duration + 90) / 60)) min; the window stays quiet until the end)"
$sub.WaitForExit()
foreach ($q in $pubs) {
    if ($q -and -not $q.HasExited) {
        Stop-Process -Id $q.Id -Force -ErrorAction SilentlyContinue
    }
}

$log = if (Test-Path -LiteralPath $subOut) { Get-Content -LiteralPath $subOut } else { @() }
$match = $log | Select-String -Pattern "SUMMARY" | Select-Object -First 1
if ($match) {
    $startIdx = [Math]::Max(0, $match.LineNumber - 2)
    $log[$startIdx..($log.Count - 1)] | Where-Object {
        $_ -notmatch "RTI LICENSE|license limits|Discovering a maximum|evaluations@rti.com" -and $_ -ne ""
    }
} else {
    Write-Host "No SUMMARY in the subscriber log. Last lines:"
    $log | Select-Object -Last 25
    if (Test-Path -LiteralPath $subErr) {
        Get-Content -LiteralPath $subErr -Tail 25
    }
}

Get-ChildItem -Path "results/${tag}_pub*.log" -ErrorAction SilentlyContinue | ForEach-Object {
    Select-String -Path $_.FullName -Pattern "DONE" -ErrorAction SilentlyContinue | ForEach-Object { $_.Line }
}