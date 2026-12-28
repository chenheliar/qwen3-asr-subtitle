@echo off
REM qwen3-asr-subtitle 开发启动器：以 Tauri 开发模式启动并打开应用窗口
setlocal
cd /d "%~dp0.."

echo ============================================
echo   qwen3-asr-subtitle 开发模式启动器
echo   工作目录: %cd%
echo ============================================
echo.

echo [1/5] 检查 Node.js ...
where node >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 Node.js，请从 https://nodejs.org 安装
    goto :end
)
echo       Node 正常
echo.

echo [2/5] 检查 Rust (cargo) ...
where cargo >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 Rust，请从 https://rustup.rs 安装
    goto :end
)
echo       Cargo 正常
echo.

echo [3/5] 准备运行组件 (ffmpeg / llama) ...
call powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\fetch-ffmpeg.ps1"
if errorlevel 1 goto :prepare_error
call powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\fetch-llama.ps1"
if errorlevel 1 goto :prepare_error
echo       运行组件已就绪
echo.

echo [4/5] 检查前端并准备应用图标 ...
node --check src\main.js
if errorlevel 1 goto :check_error
node scripts\check-frontend.mjs
if errorlevel 1 goto :check_error
if not exist "src-tauri\icons\icon.ico" goto :make_icon
if not exist "src-tauri\icons\icon.png" goto :make_icon
echo       图标已存在，跳过
goto :icon_ready

:make_icon
set "PY="
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 set "PY=python"
)
if not defined PY (
    echo [错误] 未找到 Python，请从 https://www.python.org 安装
    goto :end
)
%PY% scripts\generate-icon.py
if errorlevel 1 goto :icon_error
call npx --yes "@tauri-apps/cli@2.13.1" icon src-tauri/icons/icon.png
if errorlevel 1 goto :icon_error

:icon_ready
echo.

echo [5/5] 启动 tauri dev ...
echo       首次运行需要编译 Rust，请耐心等待...
echo --------------------------------------------
call npx --yes "@tauri-apps/cli@2.13.1" dev
set DEV_CODE=%errorlevel%
echo --------------------------------------------
if not "%DEV_CODE%"=="0" (
    echo [错误] tauri dev 异常退出，退出码 = %DEV_CODE%
    goto :end
)
echo [完成] tauri dev 已正常退出，退出码 = 0
goto :end

:prepare_error
echo [错误] 运行组件准备失败，请检查网络连接后重试
goto :end
:icon_error
echo [错误] 生成应用图标失败
goto :end
:check_error
echo [错误] 前端检查失败
goto :end

:end
echo.
echo 按任意键关闭...
pause >nul