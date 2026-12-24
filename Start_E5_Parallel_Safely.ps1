# Run in a SEPARATE PowerShell window, not the E5 training terminal.
Set-Location -LiteralPath "C:\Users\LENOVO\Desktop\FINAL YEAR"
$python = ".\.venv\Scripts\python.exe"

if (!(Test-Path $python) -or !(Test-Path ".\parallel_e5.py") -or
    !(Test-Path ".\repair_e5_privacy_v2.py")) {
    throw "Missing Python or scripts. Save parallel_e5.py in FINAL YEAR; keep the existing V2 file unchanged."
}

function Get-E5Workers {
    @(Get-CimInstance Win32_Process | Where-Object {
        $_.Name -match "^python(w)?\.exe$" -and
        $_.CommandLine -match "(repair_e5_privacy_v2|parallel_e5)\.py.*--run"
    })
}

function Show-Memory {
    Get-CimInstance Win32_OperatingSystem |
        Select-Object @{Name="Available_RAM_GB";Expression={
            [math]::Round($_.FreePhysicalMemory/1MB,2)
        }}
    Get-CimInstance Win32_PerfFormattedData_PerfOS_Memory |
        Select-Object AvailableMBytes, PagesInputPersec,
            PagesOutputPersec, PercentCommittedBytesInUse
}

Write-Host "=== CURRENT E5 WORKER ===" -ForegroundColor Cyan
$active = @(Get-E5Workers)
$active | Select-Object ProcessId, ParentProcessId, CommandLine
if (@($active | Where-Object { $_.CommandLine -match "parallel_e5\.py.*--run" }).Count -gt 0) {
    throw "Parallel E5 is already running; do not start another copy."
}

# Protect trainer parent processes, plus this PowerShell and its parents.
$all = @(Get-CimInstance Win32_Process)
$map = @{}
foreach ($p in $all) { $map[[int]$p.ProcessId] = $p }
$protected = @{}
foreach ($start in @($active | ForEach-Object { [int]$_.ProcessId }) + @([int]$PID)) {
    $current = $start
    while ($current -gt 0 -and !$protected.ContainsKey($current) -and $map.ContainsKey($current)) {
        $protected[$current] = $true
        $current = [int]$map[$current].ParentProcessId
    }
}

Write-Host "=== MEMORY BEFORE CLEANUP ===" -ForegroundColor Cyan
Show-Memory
Get-Process | Sort-Object WorkingSet64 -Descending |
    Select-Object -First 15 ProcessName, Id,
        @{Name="RAM_MB";Expression={[math]::Round($_.WorkingSet64/1MB,1)}} |
    Format-Table -AutoSize

Write-Host "Save your work first. Prompts request normal window closure, never force termination." -ForegroundColor Yellow

# Include only user applications. Skip an entire app if an ancestor of E5
# or this shell is associated with that app. Do not stop background services.
foreach ($app in @("chrome", "Code", "Zed", "opencode", "Wispr Flow", "Dropbox")) {
    $procs = @(Get-Process -Name $app -ErrorAction SilentlyContinue)
    if ($procs.Count -eq 0) { continue }
    if (@($procs | Where-Object { $protected.ContainsKey([int]$_.Id) }).Count -gt 0) {
        Write-Host "SKIP $app : contains a protected process." -ForegroundColor Yellow
        continue
    }
    $windows = @($procs | Where-Object { $_.MainWindowHandle -ne 0 })
    if ($windows.Count -eq 0) {
        Write-Host "$app has no normal closeable window; exit it manually only if idle."
        continue
    }
    $answer = Read-Host "Close normal $app windows? Save work first (y/N)"
    if ($answer -eq "y") {
        foreach ($p in $windows) {
            try { [void]$p.CloseMainWindow() } catch {
                Write-Host "Could not gracefully close PID $($p.Id); skipping."
            }
        }
    }
}

# Docker/WSL may host unrelated research/development workloads.
# Inspect only; shutdown must be consciously performed after saving all work.
Write-Host "=== WSL / DOCKER WORKLOADS (READ ONLY) ===" -ForegroundColor Cyan
if (Get-Command wsl.exe -ErrorAction SilentlyContinue) { & wsl.exe --list --running }
if (Get-Command docker.exe -ErrorAction SilentlyContinue) {
    & docker.exe ps --format "table {{.Names}}\t{{.Status}}"
}
Write-Host "If ALL unrelated Docker/WSL workloads are idle and saved, quit Docker Desktop and optionally run wsl --shutdown yourself. Otherwise leave them running."
[void](Read-Host "Complete any optional manual cleanup, then press Enter")

Start-Sleep -Seconds 5
Write-Host "=== READINESS CHECK: ORIGINAL E5 STILL RUNNING ===" -ForegroundColor Cyan
Show-Memory
& $python -u .\parallel_e5.py --check

if ($LASTEXITCODE -ne 0) {
    Write-Host "NOT READY. Original E5 has not been stopped. Continue sequentially." -ForegroundColor Yellow
    return
}

# No automatic kill or interruption. User decides when to hand off.
Write-Host "Memory gate passed. In the ORIGINAL E5 training terminal, stop after a PASS with Ctrl+C and wait for the PowerShell prompt. A just-started partial attempt may have to be rerun." -ForegroundColor Yellow
$confirm = Read-Host "Type SWITCH only when the original training process has exited (or press Enter to leave it running)"
if ($confirm -ne "SWITCH") { return }

$active = @(Get-E5Workers)
if ($active.Count -gt 0) {
    $active | Select-Object ProcessId, CommandLine
    throw "A trainer/coordinator is still active. Do not start another."
}

& $python -u .\parallel_e5.py --check
if ($LASTEXITCODE -ne 0) {
    Write-Host "Memory gate failed after handoff. To resume sequentially run:" -ForegroundColor Yellow
    Write-Host '& .\.venv\Scripts\python.exe -u .\repair_e5_privacy_v2.py --run'
    return
}

$stamp = Get-Date -Format "yyyyMMdd_HHmmss"
& $python -u .\parallel_e5.py --run 2>&1 |
    Tee-Object -FilePath "E5_Parallel_$stamp.log"

if ($LASTEXITCODE -ne 0) {
    Write-Host "Runner stopped. Check the log and verify all workers have exited before resuming." -ForegroundColor Yellow
    return
}
