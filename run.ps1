# 使用 uv 虚拟环境启动 LangGraph 版后端（默认端口 8001，避免与 backend 冲突）
Set-Location $PSScriptRoot
$env:PYTHONIOENCODING = "utf-8"
if (-not (Test-Path ".env")) {
    Copy-Item ".env.example" ".env"
    Write-Host "已复制 .env.example -> .env，请填写 API Key 后重启"
}
uv run deep-research-serve
