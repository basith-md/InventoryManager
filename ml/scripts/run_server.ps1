<#
Starts the Smart Inventory Scanner API in the background and returns
immediately -- this is what "Start Scanner.bat" (project root) double-clicks.

What it does:
  1. Kills anything already listening on the target port (a stale server
     from a previous run that didn't shut down cleanly).
  2. Starts uvicorn as a detached background process, logging stdout/stderr
     to ml/cache/server.out.log and ml/cache/server.err.log.
  3. Uses HTTPS with the self-signed dev cert at ml/cache/tls/ if present
     (needed for phone camera access over LAN -- getUserMedia requires a
     secure context on a non-localhost origin); falls back to plain HTTP
     if the cert files aren't there.
  4. Writes the new process's PID to ml/cache/server.pid so stop_server.ps1
     (and the admin dashboard's Stop button) can find and stop it later.

Safe to run again while already running -- it stops the old one first.
#>

param(
    [int]$Port = 8000
)

$ErrorActionPreference = "Stop"

$MlRoot = Split-Path -Parent $PSScriptRoot
$CacheDir = Join-Path $MlRoot "cache"
$PidFile = Join-Path $CacheDir "server.pid"
$OutLog = Join-Path $CacheDir "server.out.log"
$ErrLog = Join-Path $CacheDir "server.err.log"
$CertFile = Join-Path $CacheDir "tls\dev-cert.pem"
$KeyFile = Join-Path $CacheDir "tls\dev-key.pem"

# Resolve a real Python interpreter explicitly -- plain "python" can resolve
# to the Microsoft Store stub (App execution alias) under Start-Process,
# which prints an install nag and exits instead of running anything.
$PythonExe = (Get-Command python -ErrorAction SilentlyContinue |
    Where-Object { $_.Source -notmatch "WindowsApps" } |
    Select-Object -First 1 -ExpandProperty Source)
if (-not $PythonExe) {
    $PythonExe = (Get-Command py -ErrorAction SilentlyContinue).Source
}
if (-not $PythonExe) {
    Write-Error "Could not find a working Python interpreter (only the Microsoft Store alias was on PATH). Install Python or add it to PATH, then retry."
    exit 1
}

New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null

# --- Ensure the dev HTTPS cert exists and covers this machine's current LAN
# IP(s) -- a fresh clone has none at all (ml/cache/ is gitignored), and this
# network's IP has changed repeatedly across sessions; see
# generate_dev_cert.ps1's own docstring. Never fatal: no OpenSSL found just
# means no cert, and the block below already degrades to plain HTTP for that.
& (Join-Path $PSScriptRoot "generate_dev_cert.ps1")

# --- Stop anything already on this port (stale run, crashed without cleanup) ---
$existing = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue
foreach ($conn in $existing) {
    Write-Host "Stopping existing process on port $Port (PID $($conn.OwningProcess))..."
    Stop-Process -Id $conn.OwningProcess -Force -ErrorAction SilentlyContinue
}
if ($existing) { Start-Sleep -Milliseconds 500 }

# --- Build the uvicorn command ---
$uvicornArgs = @("-m", "uvicorn", "api.server:app", "--host", "0.0.0.0", "--port", "$Port")
if ((Test-Path $CertFile) -and (Test-Path $KeyFile)) {
    $uvicornArgs += @("--ssl-certfile", $CertFile, "--ssl-keyfile", $KeyFile)
    $scheme = "https"
} else {
    Write-Host "No TLS cert found at $CertFile -- starting over plain HTTP (fine for localhost-only testing, not for phone camera access over LAN)."
    $scheme = "http"
}

# --- Launch detached, capture PID ---
$proc = Start-Process -FilePath $PythonExe -ArgumentList $uvicornArgs `
    -WorkingDirectory $MlRoot `
    -RedirectStandardOutput $OutLog -RedirectStandardError $ErrLog `
    -WindowStyle Hidden -PassThru

Set-Content -Path $PidFile -Value $proc.Id

Start-Sleep -Seconds 2
$ip = (Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -notmatch "Loopback" -and $_.IPAddress -notlike "169.254*" } | Select-Object -First 1).IPAddress

Write-Host ""
Write-Host "Scanner server started (PID $($proc.Id))."
Write-Host "  Local:   $scheme`://localhost:$Port/app/index.html"
if ($ip) { Write-Host "  Network: $scheme`://$ip`:$Port/app/index.html  (use this on the phone)" }
Write-Host "  Admin:   $scheme`://localhost:$Port/app/admin.html"
Write-Host "  Logs:    $OutLog"
Write-Host "           $ErrLog"
