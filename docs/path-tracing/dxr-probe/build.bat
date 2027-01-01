@echo off
set INCLUDE=
set LIB=
set LIBPATH=
set VSCMD_VER=
set "PATH=C:\Program Files (x86)\Microsoft Visual Studio\Installer;C:\Windows\System32;C:\Windows\System32\WindowsPowerShell\v1.0;C:\Windows"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64 >nul
set DW=%~dp0..\..\..\build\windows-msvc-relwithdebinfo\_deps\dawn_prebuilt-src
cd /d %~dp0
cl /nologo /std:c++20 /EHsc /O2 /MD /Zc:__cplusplus /DDAWN_NATIVE_SHARED_LIBRARY /DWGPU_SHARED_LIBRARY /DNOMINMAX /I"%DW%\include" probe.cpp /link "%DW%\lib\webgpu_dawn.lib" d3d12.lib dxguid.lib
