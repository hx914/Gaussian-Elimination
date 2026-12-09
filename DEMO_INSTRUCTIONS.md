# Gaussian Elimination: Sequential and Parallel Computing

## 1. Project Overview

This project implements Gaussian Elimination with Partial Pivoting using four computing approaches:

- Sequential C++

- OpenMP

- MPI

- CUDA

The experiments evaluate execution time, speedup, scalability, efficiency, numerical correctness and parallel model optimization using real-world datasets.

## 2. GitHub Repository

https://github.com/hx914/Gaussian-Elimination

The repository contains the source code, external datasets, prepared RHS vectors, automation scripts and experimental results.

The repository is private. Authorized GitHub access is required to download the datasets.

## 3. Dataset Information

Dataset source: SuiteSparse Matrix Collection

https://sparse.tamu.edu/

A total of 100 external coefficient matrices are used.

- 29 datasets use their original single-column RHS.

- 2 datasets use the first column of their original multi-column RHS.

- 69 datasets use constructed RHS vectors.

For datasets without a suitable RHS, b = Ax is calculated using a predefined solution vector with repeating values from 1 to 10.

The original coefficient matrices are preserved.

The constructed solution vector differs from an all-ones vector.

Large datasets are excluded from the submission ZIP and can be downloaded automatically from GitHub.

## 4. Project Structure

    LIM HUI XIN_DCS2_G3/

    |

    |-- gaussian_elimination_sequential/

    |-- gaussian_elimination_openmp/

    |-- gaussian_elimination_mpi/

    |-- gaussianelimination_cuda/

    |-- datasets/

    |-- scripts/

    |-- results/

    |-- graphs/

    |-- README.md

## 5. Software Requirements

### CPU Implementations

- Windows

- Microsoft Visual Studio

- C++ compiler

- OpenMP support

- Microsoft MPI SDK

- Microsoft MPI Runtime

### CUDA Implementation

- NVIDIA CUDA-capable GPU

- NVIDIA CUDA Toolkit

- CUDA compiler (nvcc)

- Google Colab GPU runtime, if a local GPU is unavailable

### Python Automation

- Python 3

- Git

- NumPy

- SciPy

- Pandas

- Matplotlib

- Requests

Install the Python dependencies using:

    py -m pip install numpy scipy pandas matplotlib requests

For Google Colab or Linux:

    python -m pip install numpy scipy pandas matplotlib requests

## 6. Automatic Dataset Download

Open PowerShell in the project root directory.

Download the required datasets:

    py scripts/run_experiment.py --mode download

Verify dataset availability:

    py scripts/download_from_github.py --check

Expected availability:

    Required files: 200

    Available files: 200

    Missing files: 0

    Status: PASSED

The download script retrieves the required coefficient matrices and prepared RHS files from GitHub.

Existing non-empty dataset files are skipped to avoid unnecessary downloads.

GitHub authentication is required for private repository access.

## 7. Compilation Instructions

### 7.1 Sequential

Open the Sequential Visual Studio solution.

Select Release and x64.

Build the solution using Build Solution.

### 7.2 OpenMP

Open the OpenMP Visual Studio solution.

Select Release and x64.

Ensure OpenMP Support is enabled under the C/C++ project properties.

Build the solution.

### 7.3 MPI

Install Microsoft MPI SDK and Microsoft MPI Runtime.

Open the MPI Visual Studio solution.

Select Release and x64.

Configure the MPI include directory:

    C:\Program Files (x86)\Microsoft SDKs\MPI\Include

Configure the MPI library directory:

    C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64

Add msmpi.lib to the linker dependencies.

Adjust these paths if Microsoft MPI is installed elsewhere.

Build the solution.

### 7.4 CUDA

The CUDA implementation can be compiled using the NVIDIA CUDA compiler.

For Google Colab, select a GPU runtime and ensure that nvcc is available.

From the submission project root, create the bin directory:

    mkdir -p bin

Compile the CUDA implementation:

    nvcc -O3 -std=c++17 gaussianelimination_cuda/gaussianelimination_cuda.cu -o bin/gaussian_elimination_cuda

Compile the sequential baseline using the sequential C++ source file:

    g++ -O3 -std=c++17 gaussian_elimination_sequential/gaussian_elimination_sequential.cpp -o bin/gaussian_elimination_sequential

The CUDA benchmark scripts expect these executables inside the bin directory.

The GPU architecture flag may be adjusted according to the available GPU.

## 8. Automated Benchmark Execution

Compile the required executables before running the benchmark scripts.

### 8.1 CPU Compatibility Test

    py scripts/run_experiment.py --mode cpu --limit 3

### 8.2 Full CPU Benchmark

    py scripts/run_experiment.py --mode cpu

The CPU benchmark evaluates:

- Sequential

- OpenMP with 1, 2, 4 and 8 threads

- MPI with 1, 2, 4 and 8 processes

Each configuration uses five repetitions.

The complete experiment contains 900 configurations across 100 datasets.

### 8.3 CUDA Compatibility Test

    python scripts/run_experiment.py --mode cuda --limit 3

### 8.4 Full CUDA Benchmark

    python scripts/run_experiment.py --mode cuda

The CUDA benchmark evaluates the sequential baseline and CUDA implementation on the GPU experimental platform.

The complete experiment contains 200 configurations across 100 datasets.

Each configuration uses five repetitions.

Existing benchmark results should be backed up before starting a new experiment.

Resume scripts may skip configurations already recorded in their output files.

## 9. Parallel Model Optimization

### OpenMP

- Parallel Loop

- SPMD

### MPI

- Cyclic Row Distribution

- Sectioned Row Distribution

### CUDA

- Row-Based

- 2D Grid

CUDA configuration experiments evaluate:

- 32 threads per block

- 64 threads per block

- 128 threads per block

- 256 threads per block

- 512 threads per block

- 1024 threads per block

The CUDA optimization experiments use pivtol, comsol and bayer09.

CUDA thread configuration testing is performed on a single GPU and does not represent multi-GPU scalability.

## 10. CPU Model Comparison

Check the required files and executables:

    py scripts/run_cpu_model_comparison.py --check

Run the compatibility test:

    py scripts/run_cpu_model_comparison.py --test

Run the full model comparison:

    py scripts/run_cpu_model_comparison.py

The model comparison evaluates OpenMP and MPI using selected datasets.

## 11. Performance Metrics

Execution time is measured in seconds.

Speedup:

    Speedup = Sequential Time / Parallel Time

Efficiency:

    Efficiency (%) = Speedup / Number of Workers * 100

OpenMP workers represent threads.

MPI workers represent processes.

CUDA threads per block are configuration parameters and are not treated as the total number of GPU workers for efficiency calculations.

CPU and CUDA speedup calculations use their respective sequential baselines because the experiments are conducted on different computing platforms.

## 12. Numerical Correctness

Numerical correctness is evaluated using the scaled residual error.

Failed computations are retained in the benchmark results.

Failed datasets are excluded from valid execution-time and speedup comparisons.

A failed computation does not necessarily establish that a matrix is mathematically singular.

Numerical rank, conditioning and pivot tolerance may affect the computation.

## 13. Failed Dataset Diagnosis

Run the diagnostic script:

    py scripts/diagnose_failed_datasets.py --results results/benchmark_results.csv --output results/cpu_failed_diagnostics.csv

This script investigates numerical properties of failed datasets.

The diagnosis may require additional memory and computation time.

## 14. Results and Graph Generation

Check the required input files:

    py scripts/plot_results_final.py --check

Generate the final analysis:

    py scripts/plot_results_final.py

The plotting scripts use the benchmark CSV files to generate performance tables and graphs.

The results include execution time, speedup, scalability, efficiency and parallel model comparisons where experimental data is available.

The final analysis requires the corresponding benchmark result files.

## 15. Experimental Environment

The CPU implementations are evaluated on a Windows computing platform.

The CUDA implementation is evaluated using an NVIDIA GPU through Google Colab.

Experimental environment information is provided in the results directory.

Performance comparisons should consider the differences between the CPU and GPU experimental platforms.

## 16. Experimental Limitations

- CPU and CUDA experiments use different computing environments.

- Some external matrices cannot be solved successfully under the implemented numerical criteria.

- Constructed RHS vectors use repeating values from 1 to 10.

- CUDA thread configuration testing uses a single GPU.

- Part of the CUDA benchmark data was recovered from recorded console output. Unavailable residual values are not fabricated.

- Existing dataset availability checks do not independently verify the contents of every local file.

## 17. Submission Information

Group Leader: LIM HUI XIN

Programme: DCS2

Group: G3

The submission excludes large external datasets, compiled executables, temporary build files and cache directories.

The required datasets can be retrieved using the automated GitHub download script.




