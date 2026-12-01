# 启动本地 llama-server（OpenAI 兼容接口）
# 用法： powershell -ExecutionPolicy Bypass -File tools\serve.ps1 [-Ngl 99] [-Ctx 2048] [-Port 8080]

param(
    [int]$Ngl = 99,
    [int]$Ctx = 2048,
    [int]$Port = 8080,
    [string]$Model = "models\Qwen2.5-7B-Instruct-Q4_K_M.gguf"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$exe = Get-ChildItem -Path "models" -Recurse -Filter "llama-server.exe" -ErrorAction SilentlyContinue |
       Select-Object -First 1
if (-not $exe) { throw "找不到 llama-server.exe，请先解压 llama.cpp 的 win-cuda 包到 models\llama\" }
if (-not (Test-Path $Model)) { throw "找不到模型文件 $Model" }

New-Item -ItemType Directory -Force -Path "logs" | Out-Null

Write-Host "启动：$($exe.FullName)"
Write-Host "模型：$Model  ctx=$Ctx  ngl=$Ngl  port=$Port"

$args = @(
    "-m", $Model,
    "-c", "$Ctx",
    "-ngl", "$Ngl",
    "-t", "8",
    "--host", "127.0.0.1",
    "--port", "$Port",
    "-np", "1",
    "--seed", "42",
    "--jinja",
    "--log-file", "logs\server.log"
)
& $exe.FullName @args