@echo off
setlocal EnableExtensions

title *typesafe logo finder

set "SCRIPT_DIR=%~dp0"
set "INSTALLER=%SCRIPT_DIR%install-and-run.ps1"

if not exist "%INSTALLER%" (
    echo [ERROR] Could not find "%INSTALLER%".
    echo Please keep run-windows.bat in the same folder as install-and-run.ps1 and try again.
    set "EXIT_CODE=1"
    goto :finish
)

set "PS_EXE="
where pwsh >nul 2>&1
if "%ERRORLEVEL%"=="0" (
    set "PS_EXE=pwsh"
)
if not defined PS_EXE (
    if exist "%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" (
        set "PS_EXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
    ) else (
        where powershell >nul 2>&1
        if "%ERRORLEVEL%"=="0" set "PS_EXE=powershell"
    )
)
if not defined PS_EXE (
    echo [ERROR] PowerShell was not found on this system.
    echo Manual setup: python -m venv .venv ^&^& .venv\Scripts\python.exe -m pip install -r requirements.txt ^&^& .venv\Scripts\python.exe launch.py
    set "EXIT_CODE=1"
    goto :finish
)

"%PS_EXE%" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%INSTALLER%" %*
set "EXIT_CODE=%ERRORLEVEL%"

:finish
if not "%EXIT_CODE%"=="0" (
    if defined TYPESAFE_LOGO_FINDER_NO_PAUSE goto :done
    setlocal EnableDelayedExpansion
    set "LAUNCHER_CMD=!cmdcmdline!"
    if not "!LAUNCHER_CMD!"=="!LAUNCHER_CMD:/c=!" (
        echo.
        echo Press any key to close this window...
        pause >nul
    )
    endlocal
)

:done
exit /b %EXIT_CODE%
