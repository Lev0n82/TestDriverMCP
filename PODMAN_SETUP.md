# TestDriver MCP - Podman Setup Guide

## Prerequisites

1. **Windows with WSL2** - Required for Podman on Windows
2. **Podman** - Container runtime (alternative to Docker)
3. **Python 3.11+** - For podman-compose

## Installation Steps

### 1. Install Podman

Podman is already installed via:
```powershell
winget install RedHat.Podman
```

### 2. Enable WSL (Windows Subsystem for Linux)

**Run as Administrator:**
```powershell
wsl --install
```

**Then restart your computer.**

After restart, check WSL status:
```powershell
wsl --status
```

### 3. Initialize Podman Machine

```powershell
podman machine init
podman machine start
```

### 4. Verify Podman is Working

```powershell
podman --version
podman machine list
podman ps
```

### 5. Install podman-compose

Already installed via:
```powershell
python -m pip install podman-compose
```

## Quick Start

### Option 1: Automated Setup (Recommended)

Run the setup script:
```powershell
cd D:\Projects\TestDriverMCP\testdriver-mcp-100percent-complete-v2.0\testdriver-mcp-full
.\setup-podman.ps1
```

### Option 2: Manual Setup

1. **Create .env file:**
```powershell
Copy-Item .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

2. **Build the container:**
```powershell
podman build -t testdriver-mcp:latest .
```

3. **Start services:**
```powershell
python -m podman_compose up -d
```

## Service URLs

Once started, access the services at:

- **TestDriver API:** http://localhost:8000
- **Health Check:** http://localhost:8000/health
- **Metrics:** http://localhost:9090
- **Prometheus:** http://localhost:9091
- **Grafana:** http://localhost:3000 (username: admin, password: admin)

## Managing Services

### View running containers:
```powershell
podman ps
```

### View logs:
```powershell
# All services
python -m podman_compose logs -f

# Specific service
podman logs testdriver-mcp
podman logs testdriver-postgres
```

### Stop services:
```powershell
python -m podman_compose down
```

### Restart services:
```powershell
python -m podman_compose restart
```

### Stop Podman machine:
```powershell
podman machine stop
```

## Troubleshooting

### WSL not enabled

**Error:** `The operation could not be started because a required feature is not installed.`

**Solution:** Run as Administrator:
```powershell
wsl --install
```
Then restart your computer.

### Podman machine not running

**Error:** `Cannot connect to Podman. Please verify...`

**Solution:**
```powershell
podman machine start
```

### Port already in use

**Error:** `bind: address already in use`

**Solution:** Stop conflicting services or change ports in `docker-compose.yml`

### OpenAI API Key not set

**Error:** Vision adapter fails to initialize

**Solution:** Set your API key in `.env` file:
```
OPENAI_API_KEY=sk-your-actual-key-here
```

## Docker vs Podman Differences

Podman is a drop-in replacement for Docker with some advantages:

- **Rootless:** Runs without requiring root/admin privileges
- **Daemonless:** No background daemon process
- **Docker-compatible:** Uses same commands and Dockerfile syntax
- **pod-based:** Native support for pod concepts

All `docker` commands work with `podman`:
- `podman build` = `docker build`
- `podman run` = `docker run`
- `podman ps` = `docker ps`
- etc.

## Next Steps

After services are running:

1. **Verify health:**
```powershell
curl http://localhost:8000/health
```

2. **Install dependencies (if running locally):**
```powershell
python -m pip install -r requirements.txt
```

3. **Run tests:**
```powershell
python -m pytest tests/ -v
```

4. **Access Grafana dashboards:** http://localhost:3000

## Support

For issues, check:
- Podman logs: `podman logs testdriver-mcp`
- Compose logs: `python -m podman_compose logs`
- Podman machine: `podman machine list`
