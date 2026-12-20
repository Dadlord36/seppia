@echo off
setlocal
set "SEPPIA=%~dp0build\sm89\seppia.exe"
set "MODEL=F:\AI\Models\hub\models--unsloth--Inkling-2-Mini-GGUF\snapshots\8078d149286eec7193795413b9e0643da6d11fa1\Inkling-2-Mini-UD-Q4_K_XL.gguf"
set "MMPROJ=F:\AI\Models\hub\models--unsloth--Inkling-2-Mini-GGUF\snapshots\8078d149286eec7193795413b9e0643da6d11fa1\mmproj-F16.gguf"
set "PORT=8003"

if not exist "%SEPPIA%" ( echo seppia.exe not found: "%SEPPIA%" & pause & exit /b 1 )
if not exist "%MODEL%" ( echo Inkling model not found: "%MODEL%" & pause & exit /b 1 )
if not exist "%MMPROJ%" ( echo mmproj not found: "%MMPROJ%" & pause & exit /b 1 )

echo Inkling-2-Mini UD-Q4_K_XL ^| 64K ctx ^| plain decode ^| http://127.0.0.1:%PORT%
rem DSpark (auto) accepts poorly with the UD Q8_0 draft checkpoint; plain is faster. Add --drafter dspark to try it.
rem Ctx above 64K measurably slows prefill/decode on 16GB (seal span + cache slots); raise at your own cost.
"%SEPPIA%" serve "%MODEL%" --vision-path "%MMPROJ%" --drafter none --ctx 65536 --quant kv=seal2 --port %PORT%
pause
