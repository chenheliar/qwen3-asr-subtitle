@echo off
REM qwen3-asr-subtitle 正式打包脚本：构建生产安装包 (NSIS)
setlocal
cd /d "%~dp0.."

echo ============================================
echo   qwen3-asr-subtitle 正式打包脚本
echo   工作目录: %cd%
echo ============================================
echo.

echo [1/6] 检查 Node.js ...
where node >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 Node.js，请从 https://nodejs.org 安装
    goto :end
)
echo       Node 正常
echo.

echo [2/6] 检查 Rust (cargo) ...
where cargo >nul 2>nul
if errorlevel 1 (
    echo [错误] 未找到 Rust，请从 https://rustup.rs 安装
    goto :end
)
echo       Cargo 正常
echo.

echo [3/6] 准备运行组件 (ffmpeg / llama) ...
call powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\fetch-ffmpeg.ps1"
if errorlevel 1 goto :prepare_error
call powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\fetch-llama.ps1"
if errorlevel 1 goto :prepare_error
echo       运行组件已就绪
echo.

echo [4/6] 生成应用图标 ...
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

echo [5/6] 检查前端并运行单元测试 ...
node --check src\main.js
if errorlevel 1 goto :check_error
node scripts\check-frontend.mjs
if errorlevel 1 goto :check_error
pushd src-tauri
cargo test --lib
set TEST_CODE=%errorlevel%
popd
if not "%TEST_CODE%"=="0" (
    echo [错误] 单元测试失败，退出码 = %TEST_CODE%
    goto :end
)
echo.

echo [6/6] 构建 NSIS 安装包 ...
echo       首次打包需要编译 Rust 并下载依赖，请耐心等待...
echo --------------------------------------------
call npx --yes "@tauri-apps/cli@2.13.1" build --bundles nsis
set BUILD_CODE=%errorlevel%
echo --------------------------------------------
if not "%BUILD_CODE%"=="0" (
    echo [错误] 打包失败，退出码 = %BUILD_CODE%
    goto :end
)

echo.
echo [完成] 打包成功！安装包位于:
echo       src-tauri\target\release\bundle\nsis\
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