@echo off
setlocal EnableExtensions DisableDelayedExpansion

set "SEPPIA=%~dp0build\sm89\seppia.exe"
if not exist "%SEPPIA%" set "SEPPIA=%~dp0build\sm89-msvc\Debug\seppia.exe"
set "MODEL=F:\AI\Strata-data\models\nemochonk\NemoChonk-Nano-95B-A7B-Ultra.strata"
set "OUT=%~dp0nemochonk_nsys"
set "PROFILE=%~dp0nemochonk_profile_nsys.json"
set "NSYS=nsys"

where nsys >nul 2>&1
if errorlevel 1 (
    if exist "C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe" (
        set "NSYS=C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.5.2\target-windows-x64\nsys.exe"
    ) else if exist "C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.3.2\target-windows-x64\nsys.exe" (
        set "NSYS=C:\Program Files\NVIDIA Corporation\Nsight Systems 2026.3.2\target-windows-x64\nsys.exe"
    ) else (
        echo Nsight Systems nsys was not found on PATH or in the standard installation directories. >&2
        exit /b 1
    )
)
if not exist "%SEPPIA%" (
    echo seppia.exe not found: "%SEPPIA%" >&2
    exit /b 1
)
if not exist "%MODEL%" (
    echo NemoChonk model not found: "%MODEL%" >&2
    exit /b 1
)

echo Capturing NemoChonk NVTX/CUDA trace to "%OUT%.nsys-rep"
"%NSYS%" profile --trace=cuda,nvtx --cuda-memory-usage=true --force-overwrite=true -o "%OUT%" "%SEPPIA%" nemo-chonk "%MODEL%" --prompt "Hello" --tokens 8 --ctx 2048 --profile-json "%PROFILE%"
if errorlevel 1 goto :error

echo Reading Nsight Systems summary
"%NSYS%" stats --force-export=true --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum "%OUT%.nsys-rep"
if errorlevel 1 goto :error

echo Trace: "%OUT%.nsys-rep"
echo Profile: "%PROFILE%"
exit /b 0

:error
echo Nsight Systems profiling failed. >&2
exit /b 1
