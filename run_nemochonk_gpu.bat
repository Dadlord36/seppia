@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "SEPPIA=%~dp0build\sm89\seppia.exe"
if not exist "%SEPPIA%" set "SEPPIA=%~dp0build\sm89-msvc\Debug\seppia.exe"
set "MODEL=F:\AI\Strata-data\models\nemochonk\NemoChonk-Nano-95B-A7B-Ultra.strata"
set "PROMPTS=%~dp0nemochonk_prompts.json"
set "CTX=2048"
set "TOKENS=8"
set "LOG=%~dp0nemochonk_gpu.log"
set "STATUS=%~dp0nemochonk_gpu.status.txt"
set "STEP=setup"
set "RC=0"

>"%LOG%" echo NemoChonk native GPU validation
>"%STATUS%" echo step=setup rc=0

if not exist "%SEPPIA%" goto :missing_seppia
if not exist "%MODEL%" goto :missing_model
if not exist "%PROMPTS%" goto :missing_prompts

set "KERNEL_TEST=%~dp0build\sm89-msvc\Debug\test_kernels_nemochonk.exe"
if not exist "%KERNEL_TEST%" set "KERNEL_TEST=%~dp0build\sm89\Debug\test_kernels_nemochonk.exe"
if not exist "%KERNEL_TEST%" set "KERNEL_TEST=%~dp0build\sm89\test_kernels_nemochonk.exe"
if not exist "%KERNEL_TEST%" goto :missing_kernel_test

set "STEP=kernel_oracle"
>>"%LOG%" echo [1/4] Packed-codec kernel oracle
"%KERNEL_TEST%" >>"%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :error

set "STEP=generation"
>>"%LOG%" echo [2/4] Native greedy generation
"%SEPPIA%" nemo-chonk "%MODEL%" --prompt "Hello" --tokens %TOKENS% --ctx %CTX% --profile-json "%~dp0nemochonk_profile_cli.json" >>"%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :error

set "STEP=logits"
>>"%LOG%" echo [3/4] Recording full-vocabulary native logits
"%SEPPIA%" validate "%MODEL%" --record-logits "%~dp0nemochonk_logits.bin" --prompts "%PROMPTS%" --decode-steps 2 --ctx %CTX% --profile-json "%~dp0nemochonk_profile_validate.json" >>"%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :error

set "STEP=benchmark"
>>"%LOG%" echo [4/4] Native smoke throughput benchmark
"%SEPPIA%" bench "%MODEL%" --suite smoke --tokens %TOKENS% --runs 1 --ctx %CTX% --drafter none --no-vision --temperature 0 --json "%~dp0nemochonk_smoke.json" --profile-json "%~dp0nemochonk_profile_bench.json" >>"%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" goto :error

set "STEP=complete"
set "RC=0"
>>"%LOG%" echo Native GPU validation completed.
>>"%LOG%" echo Logits: %~dp0nemochonk_logits.bin
>>"%LOG%" echo Benchmark: %~dp0nemochonk_smoke.json
>>"%LOG%" echo Profiles: %~dp0nemochonk_profile_cli.json %~dp0nemochonk_profile_validate.json %~dp0nemochonk_profile_bench.json
>>"%LOG%" echo Log: "%LOG%"
goto :finish

:missing_kernel_test
set "STEP=setup"
set "RC=1"
>>"%LOG%" echo kernel oracle executable not found: "%KERNEL_TEST%"
goto :finish

:missing_seppia
set "STEP=setup"
set "RC=1"
>>"%LOG%" echo seppia.exe not found: "%SEPPIA%"
goto :finish

:missing_model
set "STEP=setup"
set "RC=1"
>>"%LOG%" echo NemoChonk model not found: "%MODEL%"
goto :finish

:missing_prompts
set "STEP=setup"
set "RC=1"
>>"%LOG%" echo Prompt suite not found: "%PROMPTS%"
goto :finish

:error
>>"%LOG%" echo [failed] step=%STEP% exit_code=%RC%
goto :finish

:finish
>"%STATUS%" echo step=%STEP% rc=%RC%
type "%LOG%"
echo Log saved: "%LOG%"
echo Status: "%STATUS%"
if "%RC%"=="0" goto :success
echo Native GPU validation failed: step=%STEP% exit_code=%RC%
exit /b %RC%

:success
echo Native GPU validation completed.
exit /b 0
