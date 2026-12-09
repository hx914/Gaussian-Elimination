# Gaussian Elimination: Sequential and Parallel Computing

## 1. Project Overview

This academic project evaluates Gaussian elimination with partial pivoting using Sequential C++, OpenMP, MPI and CUDA implementations on real-world matrices.

## 2. Project Objectives

- Evaluate execution time, speedup and numerical correctness across matrix sizes.
- Investigate OpenMP and MPI scalability and efficiency.
- Evaluate CUDA acceleration and alternative execution models.
- Automate benchmark execution, result collection and visualization using Python.

## 3. Dataset Source and Preparation

The 100 original square coefficient matrices are obtained from the [SuiteSparse Matrix Collection](https://sparse.tamu.edu/). Their numerical values are preserved.

| RHS source | Datasets |
|---|---:|
| Original single RHS | 29 |
| First column of original multi-column RHS | 2 |
| Constructed RHS | 69 |
| Total | 100 |

For matrices without a usable RHS identified by the preparation procedure, a reference vector is constructed using zero-based indexing:

```text
x[i] = (i % 10) + 1
b = A * x
```

All 100 prepared datasets passed the input validation procedure. This does not establish nonsingularity or guarantee successful elimination. Constructed RHS vectors are experimental inputs, not original published RHS data.

The original sparse file size and the theoretical dense double-precision storage requirement are distinct quantities. See `datasets/dataset_list.csv` for both.

## 4. Project Structure

Repository: https://github.com/hx914/Gaussian-Elimination

```text
Gaussian-Elimination/
  datasets/       Original matrices, RHS files and manifests
  src/            Sequential, OpenMP, MPI and CUDA source files
    tuning/       CUDA configuration variants
  scripts/        Preparation, benchmarking and analysis scripts
  notebooks/      Colab optimization notebook(s)
  results/        Benchmark CSVs and diagnostic records
  graphs/         Generated performance graphs
  documents/      Supporting documentation, where available
  README.md
  .gitignore
```

The separate submission package uses individual Visual Studio project folders for the three CPU implementations and a CUDA folder containing source and Colab notebooks. Full datasets are maintained in the repository rather than duplicated in the submission ZIP. Repository access is required to reproduce the full experiment. The package includes a small LFAT5 demonstration dataset.

## 5. Experimental Environment

| Component | Windows CPU platform | Google Colab platform |
|---|---|---|
| CPU | AMD Ryzen 5 7520U | Intel Xeon @ 2.00 GHz |
| CPU cores | 4 physical / 8 logical | 1 exposed / 2 logical |
| RAM | 15.28 GB detected | 12 GiB |
| GPU | Not used | NVIDIA Tesla T4, 15360 MiB |
| OS | Windows | Ubuntu Linux |
| Compiler | Visual Studio, x64 Release | g++ 13.3.0, CUDA Toolkit 13.0 |

Colab sessions may differ even when reported hardware specifications match. Each CUDA speedup uses its paired Colab sequential measurement; OpenMP and MPI use the Windows sequential baseline. Cross-platform absolute times are descriptive, not a controlled same-machine comparison.

## 6. Experimental Configuration

| Implementation | Main benchmark configuration |
|---|---|
| Sequential (Windows) | 1 worker |
| OpenMP | 1, 2, 4, 8 threads; Parallel Loop |
| MPI | 1, 2, 4, 8 processes; Cyclic |
| Sequential (Colab) | 1 worker |
| CUDA | 256 threads per block; Row-Based |

Five repetitions per configuration; pivot tolerance `1e-10`; benchmark subprocess timeout 1800 seconds. The planned main experiment comprises 900 CPU configurations and 200 Colab configurations across 100 datasets, including sequential baselines. Failed or timed-out configurations are retained.

## 7. Software Requirements and Compilation

Windows: Visual Studio with Desktop development with C++, OpenMP support, MS-MPI SDK and Runtime, Python and Git.

```powershell
py -m pip install numpy scipy pandas matplotlib requests
```

Open each CPU project's `.sln`, select **Release | x64**, and build. Enable OpenMP support for the OpenMP project. For MPI, verify the project properties against the installed SDK:

- C/C++ Additional Include Directories: `C:\Program Files (x86)\Microsoft SDKs\MPI\Include`
- Linker Additional Library Directories: `C:\Program Files (x86)\Microsoft SDKs\MPI\Lib\x64`
- Linker Additional Dependencies: `msmpi.lib`

Adjust paths if the SDK is installed elsewhere. Verify `mpiexec` is available in PowerShell.

For Colab, select a GPU runtime and verify the GPU with `nvidia-smi`. Clone the repository using authorized access; keep access tokens in Colab Secrets, not source code or notebook output. From the repository root, compile for the Tesla T4:

```bash
mkdir -p bin
g++ -O3 -std=c++17 src/gaussian_elimination_sequential.cpp -o bin/gaussian_elimination_sequential
nvcc -O3 -std=c++17 -arch=sm_75 src/gaussianelimination_cuda.cu -o bin/gaussian_elimination_cuda
```

For a different GPU, adjust the architecture flag appropriately. In the submission package, use the corresponding source paths instead of `src/`.

## 8. Dataset Preparation Scripts

Prepared datasets and manifests are already available in the repository. The following scripts document the preparation workflow; do not rerun them over the archived dataset collection unnecessarily.

```powershell
py scripts/download_datasets.py
py scripts/check_rhs.py
py scripts/inspect_rhs.py
py scripts/prepare_rhs.py
py scripts/prepare_all_rhs.py
```

Key records: `dataset_list.csv`, `rhs_check_results.csv`, `rhs_preparation_results.csv`, `rhs_preparation_all.csv`, and `rhs_validation_results.csv` under `datasets/`. A Colab-specific preparation script is also retained.

## 9. Demonstration and Automated Benchmarking

### 9.1 Windows demonstration

The following example uses the submission folder layout and assumes all three CPU projects have been built. Run from the submission root in PowerShell.

```powershell
$seq = '.\gaussian_elimination_sequential\x64\Release\gaussian_elimination_sequential.exe'
$omp = '.\gaussian_elimination_openmp\x64\Release\gaussian_elimination_openmp.exe'
$mpi = '.\gaussian_elimination_mpi\x64\Release\gaussian_elimination_mpi.exe'
$A = '.\datasets\demo\LFAT5.mtx'
$b = '.\datasets\demo\LFAT5_B.mtx'
& $seq dataset $A $b 5
$env:OMP_NUM_THREADS = '4'
$env:OMP_DYNAMIC = 'FALSE'
& $omp dataset $A $b 5
mpiexec -n 4 $mpi dataset $A $b 5
```

For repository-based runs, adjust executable and dataset paths to the local layout. Use additional larger datasets from the manifest for performance demonstrations.

### 9.2 CPU benchmark

Run from the repository root after configuring executable paths in the scripts. The development machine uses `D:\Gaussian Elimination` for Visual Studio projects and `D:\Gaussian-Elimination` for the repository. Submission copies may use paths relative to the submission root.

```powershell
py scripts/run_benchmark.py --limit 3
py -u scripts/run_benchmark_resume.py
```

Use a separate working copy for fresh experiments. The resume script skips recorded configurations, including failures. Do not run multiple CPU benchmarks concurrently or change binaries, datasets or the experimental environment during a run.

### 9.3 CUDA benchmark

In Colab, mount Google Drive if persistent storage is desired. Set `CUDA_BACKUP_DIR` to an existing writable directory, or create the script's default output directory first. From the repository root:

```bash
mkdir -p results/cuda_runs
python scripts/run_cuda_benchmark_resume.py --limit 3
python -u scripts/run_cuda_benchmark_resume.py
```

Resume a run using `--run-folder` with its existing run directory as accepted by the script. Environment and dataset signatures must match. Preserve archived CSVs before starting fresh experiments. Use the supplied Colab notebooks for guided execution.

## 10. Execution Model and Configuration Experiments

| Implementation | Alternative models |
|---|---|
| OpenMP | Parallel Loop, SPMD |
| MPI | Cyclic, Sectioned |
| CUDA | Row-Based, 2D Grid |

The CPU model comparison uses pivtol (102), comsol (1500) and bayer09 (3083), four threads or processes, five repetitions and a fresh sequential baseline per dataset.

```powershell
py scripts/run_cpu_model_comparison.py --check
py scripts/run_cpu_model_comparison.py --test
py scripts/run_cpu_model_comparison.py
```

Use `--project` to specify the CPU project root if necessary. Run these experiments only after the main CPU benchmark finishes. Existing output files are protected against overwrite; archive them before a new experiment. Formal outputs are written to `results/cpu_optimization/`.

CUDA model and configuration experiments use the same three representative matrices. Thread-block configurations of 32, 64, 128, 256, 512 and 1024 threads are tested using separate source variants. The 2D block dimensions are 8x4, 8x8, 16x8, 16x16, 32x16 and 32x32 respectively. This is single-GPU configuration tuning, not multi-GPU scalability. Results are stored in `results/cuda_optimization/`.

## 11. Performance Metrics and Result Analysis

- Execution time: reported solver computation time in seconds; timing boundaries can differ between implementations.
- Speedup = paired sequential time / parallel time.
- Efficiency (%) = speedup / worker count x 100, for OpenMP and MPI only.
- Scalability: variation with 1, 2, 4 and 8 CPU workers.
- Correctness: program correctness check and scaled residual error where recorded.

Main result files:

- `results/benchmark_results.csv`: Windows CPU benchmark.
- `results/cuda_benchmark_batch1_original.csv`: original first CUDA batch.
- `results/cuda_benchmark_batch2_recovered.csv`: second batch recovered from recorded console output.
- `results/cuda_benchmark_results_merged.csv`: combined CUDA benchmark.

The merged CUDA file contains 200 configurations (174 successful and 26 failed), covering 100 datasets. Both sequential and CUDA succeeded for 87 datasets. The second batch lacks recoverable raw residual values and original environment/dataset signature files; missing values must not be interpreted as zero. The recovered records retain their provenance. Paired speedups were checked during merging.

After all CPU experiments finish, generate the final analysis:

```powershell
py scripts/plot_results_final.py --check
py scripts/plot_results_final.py
```

The analysis is intended to produce execution-time, speedup, efficiency, scalability and model-comparison tables and graphs under `results/final_analysis/`. Use matched successful datasets for performance comparisons and retain failures in correctness summaries. Main CPU comparisons use four workers; same-size datasets are summarized using medians. These are analysis choices, not mandatory hardware settings.

## 12. Failed Dataset Analysis and Limitations

```powershell
py scripts/diagnose_failed_datasets.py --results results/benchmark_results.csv --output results/cpu_failed_diagnostics.csv
```

Run diagnosis after benchmarking to avoid competing for CPU resources. Numerical rank, singular values, condition number and matrix scaling can help investigate failures. Numerical rank deficiency does not establish exact singularity or prove the precise cause of a solver failure. Dense diagnostic calculations may require substantial memory.

Additional limitations include different CPU and GPU environments, Colab session variability, fixed absolute pivot tolerance, and missing raw residual records in the recovered CUDA batch. The constructed RHS procedure does not guarantee a unique solution.

## 13. References

- [SuiteSparse Matrix Collection](https://sparse.tamu.edu/)
- [OpenMP](https://www.openmp.org/)
- [MPI Forum](https://www.mpi-forum.org/)
- [NVIDIA CUDA Documentation](https://docs.nvidia.com/cuda/)

## 14. Project Status

- Dataset preparation and input validation: completed for 100 datasets.
- Main CUDA benchmark and CUDA optimization experiments: completed, with recovery limitations described above.
- Main CPU benchmark: in progress at the time of this README update.
- CPU model comparison and final analysis: scripts prepared and preflight checks passed; formal experiments and analysis pending.
- Final independent build/run verification and submission packaging: pending.

This repository is developed for an academic parallel computing assignment. Access to the private repository should be granted to the authorized tutor for assessment.

## 15. Final Experimental Results

### 15.1 Main Benchmark Summary

All 100 external datasets passed RHS preparation and validation.

| Implementation | Configurations | Successful | Failed |
|---|---:|---:|---:|
| Sequential (Windows) | 100 | 87 | 13 |
| OpenMP | 400 | 348 | 52 |
| MPI | 400 | 348 | 52 |
| Sequential (Colab) | 100 | 87 | 13 |
| CUDA | 100 | 87 | 13 |
| Total | 1100 | 957 | 143 |

The overall successful configuration rate is 87%.

All 900 CPU and 200 CUDA benchmark records have been collected.
Completed benchmark records include both successful and failed
numerical computations.

### 15.2 Parallel Model Optimization

The representative datasets are:

- pivtol (102 x 102)
- comsol (1500 x 1500)
- bayer09 (3083 x 3083)

CPU model comparison: 15/15 successful configurations.

OpenMP and MPI model comparisons use four workers.

CUDA model comparison: 9/9 successful configurations.

CUDA configuration correctness: 12/12 passed.

CUDA configuration benchmark: 39/39 successful configurations.

Among the tested 2D Grid configurations, 128 threads per block
(16 x 8) achieved the lowest measured execution time for all
three selected datasets.

### 15.3 Failed Dataset Diagnosis

All 13 unsuccessful CPU datasets were diagnosed.

- 9 datasets are numerically rank deficient.
- 4 datasets have full numerical rank but are severely ill-conditioned.
- All 13 datasets have no zero rows or zero columns.
- The largest numerical rank deficiency is 848.

These findings do not establish that every failed matrix is
mathematically singular.

### 15.4 Experimental Environment

CPU platform:

- AMD Ryzen 5 7520U with Radeon Graphics
- 4 physical cores
- 8 logical processors
- Approximately 15.28 GB usable RAM
- Windows
- Microsoft Visual Studio Release x64

Recorded CUDA platform:

- Google Colab
- NVIDIA Tesla T4
- 15360 MiB GPU memory
- Intel Xeon CPU
- Approximately 12 GiB system RAM
- Linux
- CUDA Toolkit 13.0
- Main benchmark: 256 threads per block

CUDA experiments were conducted across separate Colab sessions.
Complete environment metadata is unavailable for some recovered
benchmark records.

### 15.5 Final Result Files

Main CPU benchmark:

    results/benchmark_results.csv

Complete CUDA benchmark:

    results/cuda_benchmark_results_merged.csv

The merged CUDA file contains the complete 100-dataset benchmark.
The original CUDA batch files are retained for traceability.

Failed dataset diagnosis:

    results/cpu_failed_diagnostics.csv

CPU model optimization:

    results/cpu_optimization/

CUDA model and configuration optimization:

    results/cuda_optimization/

Final performance graphs (12 PNG files):

    results/final_analysis/graphs/

Final performance tables (19 CSV files):

    results/final_analysis/tables/

CUDA optimization graphs (8 PNG files):

    graphs/cuda_optimization/

### 15.6 Automation Verification

Automatic dataset download verification:

- Required files: 200
- Available files: 200
- Missing files: 0

CPU automated integration test:

- 3 datasets
- 27 configurations
- 27 successful configurations

The latest CUDA integration wrapper was not tested because
Google Colab reached its GPU usage limit. Previous CUDA benchmark
and optimization experiments were completed successfully.

### 15.7 Reproduction Notes

Back up existing benchmark results before running new experiments.

Resume scripts may skip previously recorded configurations.

The CPU model comparison script requires a new output file.
Back up or rename existing model comparison results before
repeating the experiment.

The submission contains source code and saved experimental
results. Compiled executables must be built before execution.

Access to the private GitHub repository is required for automatic
dataset download.


