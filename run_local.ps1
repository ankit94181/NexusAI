$ErrorActionPreference = 'Stop'
$env:NEXUS_LLM_PROVIDER = 'ollama'
$env:NEXUS_LLM_MODEL = 'qwen3:1.7b'
$env:NEXUS_OLLAMA_GPU_LAYERS = '0'
$env:NEXUS_AVATAR_WORKER = '1'
Set-Location -LiteralPath $PSScriptRoot
& (Join-Path $PSScriptRoot '.venv\Scripts\python.exe') -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
exit $LASTEXITCODE
