@echo off
rem Path tracing build helper.
rem Usage: pt_build.bat configure
rem        pt_build.bat build [target ...]
rem
rem Same clean VS 2022 environment as msvc_build.bat, but builds into build\pathtracing
rem so the older build folders stay untouched.

setlocal
set "PTPY=%PT_PYTHON_DIR%"
for %%V in (INCLUDE LIB LIBPATH VSCMD_VER VSCMD_ARG_TGT_ARCH VSCMD_ARG_HOST_ARCH VSCMD_ARG_app_plat VisualStudioVersion VSINSTALLDIR VCToolsInstallDir VCToolsRedistDir VCToolsVersion) do set %%V=

set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\Installer;C:\Windows\System32;C:\Windows\System32\WindowsPowerShell\v1.0;C:\Windows;C:\Program Files\Git\cmd"
if not "%PTPY%"=="" set "PATH=%PTPY%;%PATH%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
if errorlevel 1 exit /b 1

set CMAKE="C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
cd /d "%~dp0..\.."

if "%1"=="configure" goto configure
if "%1"=="build" goto build
echo Unknown action: %1
exit 1

:configure
%CMAKE% --preset windows-msvc-relwithdebinfo -B build\pathtracing
exit %ERRORLEVEL%

:build
if not "%2"=="" goto build_targets
%CMAKE% --build build\pathtracing
exit %ERRORLEVEL%

:build_targets
%CMAKE% --build build\pathtracing --target %2 %3 %4 %5
exit %ERRORLEVEL%
