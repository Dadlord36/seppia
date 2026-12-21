@echo off
setlocal

set "SEPPIA=%~dp0build\sm89\seppia.exe"
if not exist "%SEPPIA%" set "SEPPIA=%~dp0build\sm89-msvc\Debug\seppia.exe"
set "MODEL=F:\AI\Strata-data\models\nemochonk\NemoChonk-Nano-95B-A7B-Ultra.strata"

if not exist "%SEPPIA%" ( echo seppia.exe not found: "%SEPPIA%" & pause & exit /b 1 )
if not exist "%MODEL%" ( echo NemoChonk model not found: "%MODEL%" & pause & exit /b 1 )

echo NemoChonk-Nano-95B-A7B-Ultra ^| native .strata ^| greedy decode
"%SEPPIA%" nemo-chonk "%MODEL%" --prompt "Hello" --tokens 8 --ctx 2048 %*
pause
