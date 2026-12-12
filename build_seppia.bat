@echo off
set "ROOT=%~dp0"
set "LOG=%ROOT%build_seppia.log"
set "STATUS=%ROOT%build_seppia.status"
del /q "%LOG%" "%STATUS%" 2>nul
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if errorlevel 1 ( echo VCVARS_FAILED > "%STATUS%" & exit /b 1 )
set "PATH=C:\Users\Dadlo\.venv\Scripts;%USERPROFILE%\.local\bin;%PATH%"
if not defined CCACHE_DIR set "CCACHE_DIR=%LOCALAPPDATA%\ccache"
if not defined CCACHE_MAXSIZE set "CCACHE_MAXSIZE=50G"
cd /d "%ROOT%"
echo === CONFIGURE === >> "%LOG%"
cmake --preset sm89 >> "%LOG%" 2>&1
if errorlevel 1 ( echo CONFIGURE_FAILED > "%STATUS%" & exit /b 1 )
echo === BUILD === >> "%LOG%"
cmake --build --preset sm89 -j 16 >> "%LOG%" 2>&1
if errorlevel 1 ( echo BUILD_FAILED > "%STATUS%" & exit /b 1 )
echo BUILD_OK > "%STATUS%"
