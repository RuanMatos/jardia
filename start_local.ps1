# Script de inicialização local do Jarda (Ollama qwen2.5-coder:7b + Backend + Frontend)
$ErrorActionPreference = "Stop"
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $RootDir

Write-Host "=== Iniciando Jarda Local ===" -ForegroundColor Cyan

# 1. Garantir Ollama ativo
$ollamaUp = $false
try {
    $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2
    $ollamaUp = $true
    Write-Host "[OK] Ollama já está rodando em 127.0.0.1:11434" -ForegroundColor Green
} catch {
    Write-Host "[..] Iniciando Ollama serve..." -ForegroundColor Yellow
    Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
    for ($i = 0; $i -lt 15; $i++) {
        Start-Sleep -Seconds 1
        try {
            $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2
            $ollamaUp = $true
            break
        } catch {}
    }
}

if (-not $ollamaUp) {
    Write-Warning "Ollama não respondeu em 127.0.0.1:11434. Verifique se está instalado."
} else {
    # 2. Garantir modelos qwen2.5-coder:7b e qwen3.5:4b disponíveis e aquecer o principal
    $tags = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 3
    foreach ($modelName in @("qwen2.5-coder:7b", "qwen3.5:4b")) {
        $hasModel = $tags.models | Where-Object { $_.name -eq $modelName }
        if (-not $hasModel) {
            Write-Host "[..] Baixando modelo Ollama $modelName..." -ForegroundColor Yellow
            ollama pull $modelName
        }
    }
    Write-Host "[..] Aquecendo modelo Ollama: qwen2.5-coder:7b..." -ForegroundColor Cyan
    try {
        $body = '{"model":"qwen2.5-coder:7b","prompt":"","keep_alive":"30m"}'
        $null = Invoke-RestMethod -Uri "http://127.0.0.1:11434/api/generate" -Method Post -Body $body -ContentType "application/json" -TimeoutSec 30
        Write-Host "[OK] Modelo qwen2.5-coder:7b ativo." -ForegroundColor Green
    } catch {
        Write-Warning "Não foi possível aquecer qwen2.5-coder:7b agora: $($_.Exception.Message)"
    }
}

# 3. Backend FastAPI (porta 8000)
$backendBusy = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if (-not $backendBusy) {
    Write-Host "[..] Iniciando Backend FastAPI em http://127.0.0.1:8000 ..." -ForegroundColor Cyan
    Start-Process -FilePath "$RootDir\.venv\Scripts\python.exe" -ArgumentList "-m uvicorn jarda.main:app --host 127.0.0.1 --port 8000 --app-dir backend" -WorkingDirectory $RootDir
} else {
    Write-Host "[OK] Backend já ativo na porta 8000." -ForegroundColor Green
}

# 4. Frontend Vite (porta 5173)
$frontendBusy = Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue
if (-not $frontendBusy) {
    Write-Host "[..] Iniciando Frontend Vite em http://localhost:5173 ..." -ForegroundColor Cyan
    Start-Process -FilePath "npm" -ArgumentList "--prefix frontend run dev" -WorkingDirectory $RootDir
} else {
    Write-Host "[OK] Frontend já ativo na porta 5173." -ForegroundColor Green
}

Write-Host "=== Jarda pronto! Acesse http://localhost:5173 ===" -ForegroundColor Green
