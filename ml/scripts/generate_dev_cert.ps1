<#
Generates (or refreshes) the self-signed HTTPS dev certificate at
ml/cache/tls/ that run_server.ps1 uses. Exists to close a real gap: without
this, a fresh clone of this repo has NO cert at all (ml/cache/ is
gitignored -- see that file's comment), so the server falls back to plain
HTTP, and a phone's browser refuses camera access (getUserMedia requires a
secure context on anything other than localhost) -- the scanner would only
ever work from the machine running the server, not from a phone on the LAN.

Also re-generates whenever the machine's current LAN IP(s) aren't already
covered by the existing cert's SAN list -- this network's IP has changed
repeatedly across sessions (DHCP re-lease, switching WiFi/hotspot), and a
cert whose SAN entries name a stale IP is exactly as unusable to a phone as
having no cert. A JSON marker file (dev-cert.ips.json) records which IPs
the current cert covers, so a re-run only regenerates when something
actually changed, not on every server start.

Depends on OpenSSL. Windows has no built-in equivalent that outputs plain
PEM without extra conversion steps, but Git for Windows bundles its own
copy -- and cloning this repo already requires Git -- so this looks there
first if `openssl` isn't already on PATH. If neither is found, this prints
what to do and exits WITHOUT erroring: no cert is a degrade-to-HTTP
situation (run_server.ps1 already handles that), not a hard failure.

Safe to run on its own (`./generate_dev_cert.ps1`) or let run_server.ps1
call it automatically before every start.
#>

param(
    [switch]$Force
)

$ErrorActionPreference = "Stop"

$MlRoot = Split-Path -Parent $PSScriptRoot
$TlsDir = Join-Path $MlRoot "cache\tls"
$CertFile = Join-Path $TlsDir "dev-cert.pem"
$KeyFile = Join-Path $TlsDir "dev-key.pem"
$SanConfFile = Join-Path $TlsDir "san.cnf"
$IpsMarkerFile = Join-Path $TlsDir "dev-cert.ips.json"

function Resolve-OpenSsl {
    $cmd = Get-Command openssl -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $gitBundled = @(
        "$env:ProgramFiles\Git\usr\bin\openssl.exe",
        "${env:ProgramFiles(x86)}\Git\usr\bin\openssl.exe"
    )
    foreach ($candidate in $gitBundled) {
        if (Test-Path $candidate) { return $candidate }
    }
    return $null
}

function Get-CurrentLanIps {
    return @(
        Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
            Where-Object { $_.InterfaceAlias -notmatch "Loopback" -and $_.IPAddress -notlike "169.254*" } |
            Select-Object -ExpandProperty IPAddress
    )
}

$currentIps = Get-CurrentLanIps

$needsRegen = $Force -or -not (Test-Path $CertFile) -or -not (Test-Path $KeyFile)
if (-not $needsRegen -and (Test-Path $IpsMarkerFile)) {
    $coveredIps = @((Get-Content $IpsMarkerFile -Raw | ConvertFrom-Json))
    $uncovered = $currentIps | Where-Object { $_ -notin $coveredIps }
    if ($uncovered) { $needsRegen = $true }
} elseif (-not $needsRegen) {
    $needsRegen = $true  # cert exists but no marker -- unknown coverage, play safe
}

if (-not $needsRegen) {
    Write-Host "Dev TLS cert already covers this machine's current IP(s) ($($currentIps -join ', ')) -- nothing to do. Pass -Force to regenerate anyway."
    exit 0
}

$openssl = Resolve-OpenSsl
if (-not $openssl) {
    Write-Host "No OpenSSL found (checked PATH and Git for Windows' bundled copy) -- can't generate a dev HTTPS cert."
    Write-Host "The scanner will still run over plain HTTP (fine on this machine), but a phone's browser will refuse camera access over LAN without HTTPS."
    Write-Host "Install Git for Windows (bundles OpenSSL) or OpenSSL itself, then re-run this script."
    exit 0
}

New-Item -ItemType Directory -Force -Path $TlsDir | Out-Null

$sanLines = @("DNS.1 = localhost", "IP.1 = 127.0.0.1")
$i = 2
foreach ($ip in $currentIps) {
    $sanLines += "IP.$i = $ip"
    $i++
}

$confContent = @"
[req]
distinguished_name = req_distinguished_name
x509_extensions = v3_req
prompt = no

[req_distinguished_name]
CN = InventoryScanner Local Dev

[v3_req]
keyUsage = keyEncipherment, dataEncipherment, digitalSignature
extendedKeyUsage = serverAuth
subjectAltName = @alt_names

[alt_names]
$($sanLines -join "`n")
"@
Set-Content -Path $SanConfFile -Value $confContent -Encoding ascii

& $openssl req -x509 -newkey rsa:2048 -nodes `
    -keyout $KeyFile -out $CertFile -days 825 `
    -config $SanConfFile
if ($LASTEXITCODE -ne 0) {
    Write-Error "openssl exited with code $LASTEXITCODE -- dev cert was not (re)generated."
    exit 1
}

$currentIps | ConvertTo-Json | Set-Content -Path $IpsMarkerFile -Encoding utf8

Write-Host "Dev TLS cert (re)generated, covering: localhost, 127.0.0.1, $($currentIps -join ', ')"
