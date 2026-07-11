@echo off
chcp 65001 >nul
cd /d "%~dp0"
title SAM3 Auto-Label WebUI

echo ========================================
echo   SAM3 Auto-Label 一键启动
echo ========================================
echo.

where python >nul 2>&1
if errorlevel 1 (
  echo [错误] 未找到 python，请先安装 Python 3.10+ 并加入 PATH
  pause
  exit /b 1
)

python launch_webui.py %*
if errorlevel 1 (
  echo.
  echo [错误] 启动失败，请查看上方日志
  pause
  exit /b 1
)
