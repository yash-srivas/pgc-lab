# Parallel & GPU Computing (PGC) — Lab Repository

This repository contains the lab experiments and lab evaluations for the **Parallel & GPU Computing (PGC)** course, organized into two top-level directories: [`experiments/`](experiments/) and [`evaluations/`](evaluations/).

## Repository Structure

```text
.
├── README.md
├── experiments/
│   ├── 01_parallel_matrix_multiplication/
│   ├── 02_pthreads_and_openmp/
│   ├── 03_synchronization_mechanisms/
│   ├── 04_cache_coherence_and_numa/
│   ├── 05_cuda_neural_network_layers/
│   ├── 06_cuda_memory_optimization/
│   ├── 07_gpu_profiling_and_utilization/
│   └── 08_mixed_precision_training/
└── evaluations/
    ├── 01_cuda_vector_operations/
    └── 02_cuda_warp_divergence/
```

Each experiment and evaluation folder follows a standard layout (`README.md`, `src/`, `scripts/`, `results/`, `graphs/`, `screenshots/`, and where applicable `notebooks/`, `presentations/`, `bin/`, and `data/`).

## Experiments

| # | Topic | Models / Focus | Report |
| :-: | :--- | :--- | :--- |
| 01 | **Parallel Matrix Multiplication** | Sequential, OpenMP, MPI, CUDA | [README](experiments/01_parallel_matrix_multiplication/README.md) |
| 02 | **Multithreaded Programming** | Pthreads, OpenMP, Performance Analysis | [README](experiments/02_pthreads_and_openmp/README.md) |
| 03 | **Synchronization Mechanisms** | Race Condition, Critical, Atomic, Lock, Barrier, Semaphore | [README](experiments/03_synchronization_mechanisms/README.md) |
| 04 | **Cache Coherence & NUMA** | MSI / MESI / MOESI, False Sharing, `numactl` Sweep | [README](experiments/04_cache_coherence_and_numa/README.md) |
| 05 | **Neural Network Layers in CUDA** | Matrix Multiply + Bias, ReLU, Sigmoid (CPU vs GPU) | [README](experiments/05_cuda_neural_network_layers/README.md) |
| 06 | **Memory Optimization in CUDA** | Coalesced vs Uncoalesced Transpose, Naive MatMul | [README](experiments/06_cuda_memory_optimization/README.md) |
| 07 | **Profiling & GPU Utilization** | `torch.profiler`, Idle Gaps, Pinned Memory + CUDA Streams | [README](experiments/07_gpu_profiling_and_utilization/README.md) |
| 08 | **Mixed Precision Model Training** | FP32 vs Automatic Mixed Precision (AMP), Batch Sweep | [README](experiments/08_mixed_precision_training/README.md) |

## Lab Evaluations

| # | Topic | Focus | Report |
| :-: | :--- | :--- | :--- |
| 01 | **GPU Vector Operations using CUDA** | CPU vs GPU Element-wise Vector Add & Multiply (Tesla T4) | [README](evaluations/01_cuda_vector_operations/README.md) |
| 02 | **CUDA Warp Divergence** | Microarchitectural Branch Efficiency & Evaluation (RTX 4500 Ada) | [README](evaluations/02_cuda_warp_divergence/README.md) |
