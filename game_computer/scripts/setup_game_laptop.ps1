# Run this on the GAME LAPTOP (where GTA 5 is installed)
$ErrorActionPreference = "Stop"

Write-Host "1. Installing Game Laptop connector dependencies..." -ForegroundColor Cyan
python -m pip install -r requirements.txt

Write-Host "2. Opening Windows Firewall ports 8765 & 5555 on Private profile (requires Admin if not allowed)..." -ForegroundColor Yellow
try {
    New-NetFirewallRule -DisplayName "GTA5 Game Connector" -Direction Inbound -LocalPort 8765 -Protocol TCP -Action Allow -Profile Private -ErrorAction Stop | Out-Null
    New-NetFirewallRule -DisplayName "GTA5 RL Bridge" -Direction Inbound -LocalPort 5555 -Protocol TCP -Action Allow -Profile Private -ErrorAction Stop | Out-Null
    Write-Host "Firewall rules added." -ForegroundColor Green
} catch {
    Write-Host "Could not add firewall rule automatically (run PowerShell as Admin, or allow Python when Windows prompts)." -ForegroundColor Yellow
}

Write-Host "`nYour Game Laptop IPv4 address(es):" -ForegroundColor Cyan
Get-NetIPAddress -AddressFamily IPv4 | Where-Object { $_.InterfaceAlias -notmatch "Loopback" -and $_.IPAddress -notmatch "^169\.254\." } | Select-Object InterfaceAlias, IPAddress

Write-Host "`nStart GTA 5 in Borderless Windowed mode, then run:" -ForegroundColor Green
Write-Host "  python -m game_connector.server --token change-me-gta-secret" -ForegroundColor White
