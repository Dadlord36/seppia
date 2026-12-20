@echo off
setlocal
set "SEPPIA=%~dp0build\sm89\seppia.exe"
set "MODEL=F:\AI\Models\hub\models--ISTA-DASLab--Qwen4-35B-A3B-GSQ-RCO-GGUF\snapshots\5ad37d0645bfce69cab202c1077fad1243e25bed\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
set "PLE=F:\AI\Models\hub\models--unsloth--Qwen4-35B-A3B-GGUF\snapshots\252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c\UD-Q6_K_XL\Qwen4-35B-A3B-UD-Q6_K_XL-00002-of-00002.gguf"
set "DRAFTER=F:\AI\Models\drafters\qwen4-35b-a3b-dflash2"
set "PORT=8003"

if not exist "%SEPPIA%" ( echo seppia.exe not found: "%SEPPIA%" & pause & exit /b 1 )
if not exist "%MODEL%" ( echo IQ3_XXS model not found: "%MODEL%" & pause & exit /b 1 )
if not exist "%PLE%" ( echo PLE/ngram shard not found: "%PLE%" & pause & exit /b 1 )
if not exist "%DRAFTER%\config.json" ( echo DFlash2 drafter not found: "%DRAFTER%" & pause & exit /b 1 )

echo Qwen4-35B-A3B GSQ-RCO IQ3_XXS ^| 1M ctx ^| DFlash2 ^| http://127.0.0.1:%PORT%
"%SEPPIA%" serve "%MODEL%" --ple-path "%PLE%" --drafter dflash2 --drafter-path "%DRAFTER%" --embed-host --ctx 1048576 --quant kv=seal2 --port %PORT%
pause
