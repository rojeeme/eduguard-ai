$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-NativeStep {
    param(
        [Parameter(Mandatory = $true)]
        [scriptblock]$Command,
        [Parameter(Mandatory = $true)]
        [string]$Description
    )
    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$Description failed with exit code $LASTEXITCODE."
    }
}

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    py -3.11 -m venv .venv
}

$Python = Join-Path $PWD ".venv\Scripts\python.exe"
Invoke-NativeStep { & $Python -m pip install --upgrade pip } "pip upgrade"
Invoke-NativeStep { & $Python -m pip install -r requirements-dev.txt } "dependency installation"
Invoke-NativeStep { & $Python training/download_data.py } "dataset download"
Invoke-NativeStep { & $Python training/train_models.py } "model training"
Invoke-NativeStep { & $Python -m compileall -q app training scripts tests } "source compilation"
Invoke-NativeStep { & $Python -m pytest -q } "test suite"
Invoke-NativeStep { & $Python scripts/measure_memory.py --limit-mb 512 } "memory verification"

if (Get-Command docker -ErrorAction SilentlyContinue) {
    $Image = "eduguard-ai:verify"
    Invoke-NativeStep { docker build -t $Image . } "Docker build"
    $Container = docker run -d --memory=512m --memory-swap=512m -p 8000:8000 $Image
    if ($LASTEXITCODE -ne 0) {
        throw "Docker container startup failed with exit code $LASTEXITCODE."
    }
    try {
        $Healthy = $false
        foreach ($Attempt in 1..30) {
            Start-Sleep -Seconds 2
            try {
                $Health = Invoke-RestMethod -Uri "http://localhost:8000/health"
                if ($Health.status -eq "healthy") {
                    $Healthy = $true
                    break
                }
            } catch {
                # Container may still be starting.
            }
        }
        if (-not $Healthy) {
            docker logs $Container
            throw "Container did not report both models healthy within 60 seconds."
        }
    } finally {
        docker rm -f $Container | Out-Null
    }
} else {
    Write-Warning "Docker was not found; container build and 512 MB smoke test were skipped."
}

Write-Host "EduGuard AI verification completed successfully." -ForegroundColor Green
