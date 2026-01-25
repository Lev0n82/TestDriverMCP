# TestDriver MCP - Podman Setup Script for Windows
# This script configures and starts all services using Podman instead of Docker

Write-Host "TestDriver MCP - Podman Setup" -ForegroundColor Cyan
Write-Host "================================" -ForegroundColor Cyan

# Step 1: Check Podman installation
Write-Host "`n[1/6] Checking Podman installation..." -ForegroundColor Yellow
try {
    $podmanVersion = podman --version
    Write-Host "✓ Podman installed: $podmanVersion" -ForegroundColor Green
} catch {
    Write-Host "✗ Podman not found. Please install with: winget install RedHat.Podman" -ForegroundColor Red
    exit 1
}

# Step 2: Check WSL status
Write-Host "`n[2/6] Checking WSL status..." -ForegroundColor Yellow
$wslStatus = wsl --status 2>&1
if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ WSL is enabled" -ForegroundColor Green
} else {
    Write-Host "✗ WSL is not enabled. Run this command as Administrator:" -ForegroundColor Red
    Write-Host "  wsl --install" -ForegroundColor Yellow
    Write-Host "  Then restart your computer and run this script again." -ForegroundColor Yellow
    exit 1
}

# Step 3: Initialize Podman machine if needed
Write-Host "`n[3/6] Checking Podman machine..." -ForegroundColor Yellow
$machineList = podman machine list 2>&1
if ($machineList -match "podman-machine-default") {
    Write-Host "✓ Podman machine exists" -ForegroundColor Green
    
    # Check if running
    if ($machineList -match "Running") {
        Write-Host "✓ Podman machine is running" -ForegroundColor Green
    } else {
        Write-Host "Starting Podman machine..." -ForegroundColor Yellow
        podman machine start
        Write-Host "✓ Podman machine started" -ForegroundColor Green
    }
} else {
    Write-Host "Initializing Podman machine..." -ForegroundColor Yellow
    podman machine init
    podman machine start
    Write-Host "✓ Podman machine initialized and started" -ForegroundColor Green
}

# Step 4: Set environment variables
Write-Host "`n[4/6] Setting environment variables..." -ForegroundColor Yellow
if (-not $env:OPENAI_API_KEY) {
    Write-Host "⚠ OPENAI_API_KEY not set. Reading from .env file if available..." -ForegroundColor Yellow
    if (Test-Path ".env") {
        Get-Content ".env" | ForEach-Object {
            if ($_ -match "^OPENAI_API_KEY=(.+)$") {
                $env:OPENAI_API_KEY = $matches[1]
                Write-Host "✓ Loaded OPENAI_API_KEY from .env" -ForegroundColor Green
            }
        }
    } else {
        Write-Host "⚠ No .env file found. Create one with: OPENAI_API_KEY=your-key-here" -ForegroundColor Yellow
    }
}

# Step 5: Build containers using Podman
Write-Host "`n[5/6] Building TestDriver container with Podman..." -ForegroundColor Yellow
Write-Host "This may take several minutes on first run..." -ForegroundColor Gray
podman build -t testdriver-mcp:latest .
if ($LASTEXITCODE -eq 0) {
    Write-Host "✓ Container built successfully" -ForegroundColor Green
} else {
    Write-Host "✗ Container build failed" -ForegroundColor Red
    exit 1
}

# Step 6: Start services using podman-compose
Write-Host "`n[6/6] Starting services with podman-compose..." -ForegroundColor Yellow
Write-Host "Starting: PostgreSQL, TestDriver, Prometheus, Grafana" -ForegroundColor Gray

# Use podman-compose with docker-compose.yml
python -m podman_compose up -d

if ($LASTEXITCODE -eq 0) {
    Write-Host "`n✓ All services started successfully!" -ForegroundColor Green
    Write-Host "`nService URLs:" -ForegroundColor Cyan
    Write-Host "  TestDriver API:  http://localhost:8000" -ForegroundColor White
    Write-Host "  Health Check:    http://localhost:8000/health" -ForegroundColor White
    Write-Host "  Metrics:         http://localhost:9090" -ForegroundColor White
    Write-Host "  Prometheus:      http://localhost:9091" -ForegroundColor White
    Write-Host "  Grafana:         http://localhost:3000 (admin/admin)" -ForegroundColor White
    
    Write-Host "`nTo check service status:" -ForegroundColor Yellow
    Write-Host "  podman ps" -ForegroundColor Gray
    
    Write-Host "`nTo view logs:" -ForegroundColor Yellow
    Write-Host "  podman logs testdriver-mcp" -ForegroundColor Gray
    Write-Host "  python -m podman_compose logs -f" -ForegroundColor Gray
    
    Write-Host "`nTo stop services:" -ForegroundColor Yellow
    Write-Host "  python -m podman_compose down" -ForegroundColor Gray
} else {
    Write-Host "`n✗ Failed to start services" -ForegroundColor Red
    Write-Host "Check logs with: python -m podman_compose logs" -ForegroundColor Yellow
    exit 1
}
