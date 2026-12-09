# Gaussian Elimination — Presentation & Live Demo Commands

# Part A — Visual Studio

## A1. Sequential — gaussian_elimination_sequential.cpp

### Default Benchmark

Run without Command Arguments.

### Normal Benchmark

```text
1000 5
```

### Pivot Test

```text
1000 5 pivot
```

### Built-in Example

```text
demo
```

### Manual Input

```text
manual
```

### Real Dataset

```text
dataset LFAT5.mtx LFAT5_B.mtx 5
```

### Quick Live Demo

```text
1000 1
```

## A2. OpenMP — gaussian_elimination_openmp.cpp

### Normal Benchmark

```text
1000 5
```

### Pivot Test

```text
1000 5 pivot
```

### Built-in Example

```text
demo
```

### Manual Input

```text
manual
```

### Real Dataset

```text
dataset LFAT5.mtx LFAT5_B.mtx 5
```

### Parallel Loop

```text
1000 5
```

### SPMD

```text
1000 5 normal spmd
```

### Real Dataset — SPMD

```text
dataset LFAT5.mtx LFAT5_B.mtx 5 spmd
```

### Quick Live Demo

```text
1000 1
```

## A3. MPI — gaussian_elimination_mpi.cpp

### Normal Benchmark

```text
1000 5
```

### Pivot Test

```text
1000 5 pivot
```

### Built-in Example

```text
demo
```

### Manual Input

```text
manual
```

### Real Dataset

```text
dataset LFAT5.mtx LFAT5_B.mtx 5
```

### Cyclic

```text
1000 5
```

### Sectioned

```text
1000 5 normal sectioned
```

### Real Dataset — Sectioned

```text
dataset LFAT5.mtx LFAT5_B.mtx 5 sectioned
```

### Quick Live Demo

```text
1000 1
```

## A4. Matrix Sizes — Run Separately

```text
250 5
500 5
1000 5
2000 5
4000 5
8000 5
```

## A5. Manual Input Example

```text
3
0 2 1 7
1 1 1 6
2 1 3 13
```

Expected Solution:

```text
1 2 3
```

## A6. OpenMP Scalability — Thread Counts

```text
1
2
4
8
```

## A7. MPI Scalability — Process Counts

```text
1
2
4
8
```

---

# Part B — PowerShell / Visual Studio Terminal

## B1. Working Directory

```powershell
cd "D:\Gaussian-Elimination"
```

## B2. Executable Paths

```powershell
$project = "D:\Gaussian Elimination"

$seq = "$project\gaussian_elimination_sequential\x64\Release\gaussian_elimination_sequential.exe"

$omp = "$project\gaussian_elimination_openmp\x64\Release\gaussian_elimination_openmp.exe"

$mpi = "$project\gaussian_elimination_mpi\x64\Release\gaussian_elimination_mpi.exe"

$env:OMP_DYNAMIC = "FALSE"
```

## B3. Sequential — Normal Benchmark

```powershell
& $seq 1000 5
```

## B4. OpenMP — Normal Benchmark

```powershell
$env:OMP_NUM_THREADS = "4"

& $omp 1000 5
```

## B5. MPI — Normal Benchmark

```powershell
mpiexec -n 4 $mpi 1000 5
```

## B6. Built-in Example

### Sequential

```powershell
& $seq demo
```

### OpenMP

```powershell
& $omp demo
```

### MPI

```powershell
mpiexec -n 4 $mpi demo
```

## B7. Manual Input

### Sequential

```powershell
& $seq manual
```

### OpenMP

```powershell
& $omp manual
```

### MPI

```powershell
mpiexec -n 4 $mpi manual
```

## B8. Sequential — All Matrix Sizes

```powershell
foreach ($n in @(250,500,1000,2000,4000,8000)) {
    & $seq $n 5
}
```

## B9. OpenMP — All Matrix Sizes

```powershell
$env:OMP_NUM_THREADS = "4"

foreach ($n in @(250,500,1000,2000,4000,8000)) {
    & $omp $n 5
}
```

## B10. MPI — All Matrix Sizes

```powershell
foreach ($n in @(250,500,1000,2000,4000,8000)) {
    mpiexec -n 4 $mpi $n 5
}
```

## B11. Pivot Test

### Sequential

```powershell
& $seq 1000 5 pivot
```

### OpenMP

```powershell
$env:OMP_NUM_THREADS = "4"

& $omp 1000 5 pivot
```

### MPI

```powershell
mpiexec -n 4 $mpi 1000 5 pivot
```

## B12. OpenMP — Scalability

```powershell
foreach ($t in @(1,2,4,8)) {
    $env:OMP_NUM_THREADS = "$t"
    & $omp 1000 5
}
```

## B13. MPI — Scalability

```powershell
foreach ($p in @(1,2,4,8)) {
    mpiexec -n $p $mpi 1000 5
}
```

## B14. Real Dataset Selection

### Small Dataset — LFAT5 (14 x 14)

```powershell
$d = Import-Csv datasets\rhs_preparation_all.csv |
Where-Object { $_.dataset_name -eq "LFAT5" }

$A = Join-Path (Get-Location).Path $d.matrix_path
$b = Join-Path (Get-Location).Path $d.rhs_path
```

### Medium Dataset — comsol (1500 x 1500)

```powershell
$d = Import-Csv datasets\rhs_preparation_all.csv |
Where-Object { $_.dataset_name -eq "comsol" }

$A = Join-Path (Get-Location).Path $d.matrix_path
$b = Join-Path (Get-Location).Path $d.rhs_path
```

### Large Dataset — bayer09 (3083 x 3083)

```powershell
$d = Import-Csv datasets\rhs_preparation_all.csv |
Where-Object { $_.dataset_name -eq "bayer09" }

$A = Join-Path (Get-Location).Path $d.matrix_path
$b = Join-Path (Get-Location).Path $d.rhs_path
```

### Display Dataset Paths

```powershell
$A
$b
```

### Display Visual Studio Dataset Arguments

```powershell
"dataset `"$A`" `"$b`" 5"
```

## B15. Sequential — Real Dataset

```powershell
& $seq dataset $A $b 5
```

## B16. OpenMP — Real Dataset

```powershell
$env:OMP_NUM_THREADS = "4"

& $omp dataset $A $b 5
```

## B17. MPI — Real Dataset

```powershell
mpiexec -n 4 $mpi dataset $A $b 5
```

## B18. OpenMP — Real Dataset Scalability

```powershell
foreach ($t in @(1,2,4,8)) {
    $env:OMP_NUM_THREADS = "$t"
    & $omp dataset $A $b 5
}
```

## B19. MPI — Real Dataset Scalability

```powershell
foreach ($p in @(1,2,4,8)) {
    mpiexec -n $p $mpi dataset $A $b 5
}
```

## B20. OpenMP — Model Comparison

### Parallel Loop

```powershell
$env:OMP_NUM_THREADS = "4"

& $omp dataset $A $b 5
```

### SPMD

```powershell
$env:OMP_NUM_THREADS = "4"

& $omp dataset $A $b 5 spmd
```

## B21. MPI — Model Comparison

### Cyclic

```powershell
mpiexec -n 4 $mpi dataset $A $b 5
```

### Sectioned

```powershell
mpiexec -n 4 $mpi dataset $A $b 5 sectioned
```

## B22. Quick Live Demo — Real Dataset

```powershell
& $seq dataset $A $b 1

$env:OMP_NUM_THREADS = "4"

& $omp dataset $A $b 1

mpiexec -n 4 $mpi dataset $A $b 1
```

---

# Part C — Google Colab CUDA

## C1. GPU Check

```python
!nvidia-smi
```

## C2. Clone GitHub Repository

```python
import os
import subprocess
from google.colab import userdata

os.environ["GH_TOKEN"] = userdata.get("GITHUB_TOKEN")

subprocess.run([
    "git", "-c",
    "credential.helper=!f() { echo username=x-access-token; echo password=$GH_TOKEN; }; f",
    "clone",
    "https://github.com/hx914/Gaussian-Elimination.git",
    "/content/Gaussian-Elimination"
], check=True)
```

## C3. Working Directory

```python
%cd /content/Gaussian-Elimination

!mkdir -p bin
```

## C4. Python Libraries

```python
!pip install numpy scipy pandas matplotlib requests
```

## C5. Compile Sequential

```python
!g++ -O3 -std=c++17 src/gaussian_elimination_sequential.cpp -o bin/gaussian_elimination_sequential
```

## C6. Compile CUDA — gaussianelimination_cuda.cu

```python
!nvcc -O3 -std=c++17 -arch=sm_75 src/gaussianelimination_cuda.cu -o bin/gaussian_elimination_cuda
```

## C7. Sequential — Normal Benchmark

```python
!./bin/gaussian_elimination_sequential 1000 5
```

## C8. CUDA — Normal Benchmark

```python
!./bin/gaussian_elimination_cuda 1000 5
```

## C9. CUDA — Built-in Example

```python
!./bin/gaussian_elimination_cuda demo
```

## C10. CUDA — Manual Input

```python
!printf "3\n0 2 1 7\n1 1 1 6\n2 1 3 13\n" | ./bin/gaussian_elimination_cuda manual
```

## C11. CUDA — All Matrix Sizes

```python
for n in [250,500,1000,2000,4000,8000]:
    !./bin/gaussian_elimination_sequential {n} 5
    !./bin/gaussian_elimination_cuda {n} 5
```

## C12. CUDA — Pivot Test

```python
!./bin/gaussian_elimination_cuda 1000 5 pivot
```

## C13. CUDA — Normal Model Comparison

### Row-Based

```python
!./bin/gaussian_elimination_cuda 1000 5 normal
```

### 2D Grid

```python
!./bin/gaussian_elimination_cuda 1000 5 normal 2d
```

## C14. Real Dataset Selection

### Small Dataset — LFAT5 (14 x 14)

```python
import pandas as pd

df = pd.read_csv("datasets/rhs_preparation_all.csv")

d = df[df["dataset_name"] == "LFAT5"].iloc[0]

A = d["matrix_path"].replace("\\", "/")
b = d["rhs_path"].replace("\\", "/")
```

### Medium Dataset — comsol (1500 x 1500)

```python
d = df[df["dataset_name"] == "comsol"].iloc[0]

A = d["matrix_path"].replace("\\", "/")
b = d["rhs_path"].replace("\\", "/")
```

### Large Dataset — bayer09 (3083 x 3083)

```python
d = df[df["dataset_name"] == "bayer09"].iloc[0]

A = d["matrix_path"].replace("\\", "/")
b = d["rhs_path"].replace("\\", "/")
```

## C15. Sequential — Real Dataset

```python
!./bin/gaussian_elimination_sequential dataset "{A}" "{b}" 5
```

## C16. CUDA — Real Dataset

```python
!./bin/gaussian_elimination_cuda dataset "{A}" "{b}" 5
```

## C17. CUDA — Real Dataset Model Comparison

### Row-Based

```python
!./bin/gaussian_elimination_cuda dataset "{A}" "{b}" 5
```

### 2D Grid

```python
!./bin/gaussian_elimination_cuda dataset "{A}" "{b}" 5 2d
```

## C18. CUDA — Thread Configuration Tuning

### Check Source Files

```python
!ls src/tuning
```

### Compile

```python
from pathlib import Path
import subprocess

Path("bin/tuning").mkdir(parents=True, exist_ok=True)

for t in [32,64,128,256,512,1024]:
    subprocess.run([
        "nvcc", "-O3", "-std=c++17", "-arch=sm_75",
        f"src/tuning/gaussian_cuda_{t}.cu",
        "-o", f"bin/tuning/gaussian_cuda_{t}"
    ], check=True)
```

### Row-Based

```python
for t in [32,64,128,256,512,1024]:
    !./bin/tuning/gaussian_cuda_{t} dataset "{A}" "{b}" 5
```

### 2D Grid

```python
for t in [32,64,128,256,512,1024]:
    !./bin/tuning/gaussian_cuda_{t} dataset "{A}" "{b}" 5 2d
```

## C19. Quick Live Demo

```python
!./bin/gaussian_elimination_sequential dataset "{A}" "{b}" 1

!./bin/gaussian_elimination_cuda dataset "{A}" "{b}" 1

!./bin/gaussian_elimination_cuda dataset "{A}" "{b}" 1 2d
```

---

# Part D — Automated Benchmark

## D1. CPU Benchmark — Working Directory

```powershell
cd "D:\Gaussian-Elimination"
```

## D2. Fresh Live Demo Folder

```powershell
$demo = "D:\Gaussian-Elimination-LiveDemo-$(Get-Date -Format 'yyyyMMdd_HHmmss')"

git clone "D:\Gaussian-Elimination" $demo

cd $demo

if (Test-Path results\benchmark_results.csv) {
    Rename-Item results\benchmark_results.csv benchmark_results_archived.csv
}

if (Test-Path results\benchmark_test.csv) {
    Rename-Item results\benchmark_test.csv benchmark_test_archived.csv
}
```

## D3. CPU — 3 Datasets (27 Configurations)

```powershell
py -u scripts\run_benchmark_resume.py --limit 3
```

## D4. CPU — 100 Datasets (900 Configurations)

```powershell
py -u scripts\run_benchmark_resume.py
```

## D5. CPU — Resume Benchmark

```powershell
py -u scripts\run_benchmark_resume.py
```

## D6. CPU — Benchmark Progress

```powershell
$cpu = Import-Csv results\benchmark_results.csv

"Completed: $($cpu.Count) / 900"

$cpu | Group-Object status | Select-Object Name, Count
```

## D7. CPU — Results Backup

```powershell
Copy-Item results\benchmark_results.csv "results\benchmark_backup_$(Get-Date -Format 'yyyyMMdd_HHmmss').csv"
```

## D8. CPU — Model Comparison Preflight

```powershell
py scripts\run_cpu_model_comparison.py --check
```

## D9. CPU — Model Comparison Test

```powershell
py -u scripts\run_cpu_model_comparison.py --test
```

## D10. CPU — Full Model Comparison

```powershell
py -u scripts\run_cpu_model_comparison.py
```

## D11. CUDA — Google Drive Backup

```python
from google.colab import drive
from pathlib import Path
import os

drive.mount("/content/drive")

backup = Path("/content/drive/MyDrive/Gaussian-Elimination")

backup.mkdir(parents=True, exist_ok=True)

os.environ["CUDA_BACKUP_DIR"] = str(backup)
```

## D12. CUDA — 3 Datasets (6 Configurations)

```python
!python -u scripts/run_cuda_benchmark_resume.py --limit 3
```

## D13. CUDA — 100 Datasets (200 Configurations)

```python
!python -u scripts/run_cuda_benchmark_resume.py
```

## D14. CUDA — Resume Benchmark

```python
!python -u scripts/run_cuda_benchmark_resume.py --run-folder CUDA_RUN_FOLDER_NAME
```

---

# Part E — Results and Graphs

## E1. Dataset Count

```powershell
cd "D:\Gaussian-Elimination"

$datasets = Import-Csv datasets\rhs_preparation_all.csv

"Total Datasets: $($datasets.Count)"

$datasets | Group-Object rhs_source | Select-Object Name, Count
```

## E2. Display All 100 Datasets

```powershell
Import-Csv datasets\rhs_preparation_all.csv |
Select-Object dataset_id,dataset_name,matrix_size,rhs_source,status |
Format-Table -AutoSize
```

## E3. Dataset Validation Results

```powershell
Import-Csv datasets\rhs_validation_results.csv |
Format-Table -AutoSize
```

## E4. CPU Benchmark Results

```powershell
$cpu = Import-Csv results\benchmark_results.csv

"Total Configurations: $($cpu.Count)"

$cpu | Group-Object implementation,status |
Select-Object Name, Count
```

## E5. CUDA Benchmark Results

```powershell
$cuda = Import-Csv results\cuda_benchmark_results_merged.csv

"Total Configurations: $($cuda.Count)"

$cuda | Group-Object implementation,status |
Select-Object Name, Count
```

## E6. Failed Dataset Diagnosis

```powershell
py scripts\diagnose_failed_datasets.py --results results/benchmark_results.csv --output results/cpu_failed_diagnostics.csv
```

## E7. Graph Generation Preflight

```powershell
py scripts\plot_results_final.py --check
```

## E8. Generate Final Tables and Graphs

```powershell
py scripts\plot_results_final.py
```

## E9. Open Results Folder

```powershell
explorer results
```

## E10. Open Graphs Folder

```powershell
explorer graphs
```

```powershell
explorer results\final_analysis\graphs
```

---

# Part F — Quick Presentation Reference

| Demonstration | Section |
|---|---|
| Visual Studio Sequential | A1 |
| Visual Studio OpenMP | A2 |
| Visual Studio MPI | A3 |
| Normal Matrix Sizes | A4 |
| Manual Input Example | A5 |
| OpenMP Thread Counts | A6 |
| MPI Process Counts | A7 |
| PowerShell Normal Benchmark | B3-B5 |
| Built-in Example | B6 |
| Manual Input | B7 |
| All Matrix Sizes | B8-B10 |
| Pivot Test | B11 |
| Normal Scalability | B12-B13 |
| Real Dataset Selection | B14 |
| Real Dataset Execution | B15-B17 |
| Real Dataset Scalability | B18-B19 |
| OpenMP Model Comparison | B20 |
| MPI Model Comparison | B21 |
| CPU Quick Live Demo | B22 |
| CUDA Setup and Compilation | C1-C6 |
| CUDA Normal Benchmark | C7-C8 |
| CUDA Built-in Example | C9 |
| CUDA Manual Input | C10 |
| CUDA All Matrix Sizes | C11 |
| CUDA Pivot Test | C12 |
| CUDA Normal Model Comparison | C13 |
| CUDA Real Dataset | C14-C16 |
| CUDA Real Dataset Model Comparison | C17 |
| CUDA Thread Configuration | C18 |
| CUDA Quick Live Demo | C19 |
| CPU Fresh Demo Folder | D2 |
| CPU 3 Datasets | D3 |
| CPU 100 Datasets | D4 |
| CPU Model Comparison | D8-D10 |
| CUDA 3 Datasets | D12 |
| CUDA 100 Datasets | D13 |
| Results and Graphs | Part E |