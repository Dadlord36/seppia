@echo off
setlocal
set "SEPPIA=%~dp0build\sm89\seppia.exe"
set "BASE=F:\AI\Models\hub\models--unsloth--Qwen4-35B-A3B-GGUF\snapshots\85a51187d937d87d799be9a10fa30732ee31432c\UD-Q8_K_XL"
set "MODEL=%BASE%\trunk40-UD-Q8_K_XL.gguf"
set "PLE=%BASE%\Qwen4-35B-A3B-UD-Q8_K_XL-00002-of-00002.gguf"
set "DRAFTER=F:\AI\Strata-data\models\qwen4-35b-a3b\dflash2"
set "PORT=8003"

if not exist "%SEPPIA%" ( echo seppia.exe not found: "%SEPPIA%" & pause & exit /b 1 )
if not exist "%MODEL%" ( echo Q8 trunk not found: "%MODEL%" & pause & exit /b 1 )
if not exist "%PLE%" ( echo Q8 PLE shard not found: "%PLE%" & pause & exit /b 1 )
if not exist "%DRAFTER%\config.json" ( echo DFlash2 drafter not found: "%DRAFTER%" & pause & exit /b 1 )

echo Qwen4-35B-A3B UD-Q8_K_XL ^(trunk+PLE^) ^| 1M ctx ^| DFlash2 ^| http://127.0.0.1:%PORT%
"%SEPPIA%" serve "%MODEL%" --ple-path "%PLE%" --drafter dflash2 --drafter-path "%DRAFTER%" --embed-host --ctx 1048576 --quant kv=seal2 --port %PORT%
pause
