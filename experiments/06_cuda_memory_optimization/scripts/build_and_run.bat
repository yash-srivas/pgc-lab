@echo off
:: Experiment 6 - Memory Optimization in CUDA
:: Run from the experiments/06_cuda_memory_optimization folder inside a Visual Studio Developer Command Prompt.
:: Change sm_120 to match your GPU (sm_89 = RTX 40-series, sm_86 = RTX 30-series, sm_75 = Tesla T4).

nvidia-smi
nvcc --version

nvcc -O2 -arch=sm_120 src\memory_optimization.cu -o memory_optimization.exe
if errorlevel 1 (
    echo Build failed.
    exit /b 1
)

:: The manual asks for at least three runs; record each one.
for /L %%i in (1,1,3) do (
    echo.
    echo ===== Run %%i =====
    memory_optimization.exe
)

:: Optional smaller sizes: transpose N = 2048, matmul N = 512
:: memory_optimization.exe 2048 512
