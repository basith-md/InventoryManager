<#
Stops the Smart Inventory Scanner API and closes it out cleanly -- this is
what "Stop Scanner.bat" (project root) double-clicks, and what the admin
dashboard's Stop Server button triggers server-side (via POST
/admin/shutdown in api/server.py, which shells out to this script).

Stops by PID file first (fast, precise); falls back to whatever's listening
on the port if the PID file is missing or stale, so this always leaves the
port clear even after an unclean previous shutdown.
#>

param(
    [int]$Port = 8000
)

$MlRoot = Split-Path -Parent $PSScriptRoot
$PidFile = Join-Path $MlRoot "cache\server.pid"

$stopped = $false

if (Test-Path $PidFile) {
    $storedPid = Get-Content $PidFile -ErrorAction SilentlyContinue
    if ($storedPid) {
        $proc = Get-Process -Id $storedPid -ErrorAction SilentlyContinue
        if ($proc) {
            Write-Host "Stopping server (PID $storedPid)..."
            Stop-Process -Id $storedPid -Force -ErrorAction SilentlyContinue
            $stopped = $true
        }
    }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
}

# Belt-and-suspenders: anything still holding the port (e.g. PID file was
# stale, or a reload spawned a child uvicorn worker with a different PID).
$leftover = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
foreach ($conn in $leftover) {
    Write-Host "Stopping leftover process on port $Port (PID $($conn.OwningProcess))..."
    Stop-Process -Id $conn.OwningProcess -Force -ErrorAction SilentlyContinue
    $stopped = $true
}

if ($stopped) {
    Write-Host "Scanner server stopped."
} else {
    Write-Host "Scanner server was not running."
}
