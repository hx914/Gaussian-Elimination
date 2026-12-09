
import argparse
import csv
import math
import os
import re
import subprocess
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

PROJECT = Path(r"D:\Gaussian Elimination")

SEQ = (
    PROJECT /
    "gaussian_elimination_sequential" /
    "x64/Release/gaussian_elimination_sequential.exe"
)

OMP = (
    PROJECT /
    "gaussian_elimination_openmp" /
    "x64/Release/gaussian_elimination_openmp.exe"
)

MPI = (
    PROJECT /
    "gaussian_elimination_mpi" /
    "x64/Release/gaussian_elimination_mpi.exe"
)

RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

REPEAT = 5
CONFIGURATIONS = [1, 2, 4, 8]
TIMEOUT = 1800

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit", type=int, default=0
)

args = parser.parse_args()

df = pd.read_csv(
    ROOT / "datasets/rhs_preparation_results.csv"
)

df = df[df["status"] == "READY"]

df = df.sort_values("matrix_size")

if args.limit > 0:
    df = df.head(args.limit)

output_csv = RESULTS / (
    "benchmark_test.csv"
    if args.limit > 0
    else "benchmark_results.csv"
)

FIELDS = [
    "dataset_id",
    "dataset_name",
    "matrix_size",
    "rhs_source",
    "implementation",
    "workers",
    "repetitions",
    "execution_time_seconds",
    "scaled_residual_error",
    "correctness",
    "speedup",
    "efficiency_percent",
    "status",
    "details"
]


def extract_number(pattern, output):

    match = re.search(
        pattern, output, re.IGNORECASE
    )

    if match:
        return float(match.group(1))

    return None


def run_program(method, workers, A, B):

    env = os.environ.copy()

    env["OMP_NUM_THREADS"] = str(workers)
    env["OMP_DYNAMIC"] = "FALSE"

    arguments = [
        "dataset",
        str(A),
        str(B),
        str(REPEAT)
    ]

    if method == "Sequential":

        command = [str(SEQ)] + arguments

    elif method == "OpenMP":

        command = [str(OMP)] + arguments

    else:

        command = [
            "mpiexec",
            "-n",
            str(workers),
            str(MPI)
        ] + arguments

    result = {
        "execution_time_seconds": None,
        "scaled_residual_error": None,
        "correctness": "UNKNOWN",
        "status": "FAILED",
        "details": ""
    }

    try:

        process = subprocess.run(
            command,
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=TIMEOUT
        )

        output = (
            process.stdout + "\n" +
            process.stderr
        )

        time_value = extract_number(
            r"Execution Time:\s*"
            r"([0-9.eE+-]+)",
            output
        )

        residual = extract_number(
            r"Scaled Residual Error:\s*"
            r"([0-9.eE+-]+)",
            output
        )

        correctness = re.search(
            r"Correctness Check:\s*(\w+)",
            output
        )

        result["execution_time_seconds"] = time_value
        result["scaled_residual_error"] = residual

        if correctness:
            result["correctness"] = (
                correctness.group(1).upper()
            )

        if method == "OpenMP":

            configured = extract_number(
                r"Configured Threads:\s*(\d+)",
                output
            )

            if configured != workers:

                result["details"] = (
                    "Incorrect thread configuration"
                )

                return result

        elif method == "MPI":

            configured = extract_number(
                r"Number of Processes:\s*(\d+)",
                output
            )

            if configured != workers:

                result["details"] = (
                    "Incorrect process configuration"
                )

                return result

        if (
            process.returncode == 0
            and time_value is not None
            and math.isfinite(time_value)
            and time_value > 0
            and residual is not None
            and math.isfinite(residual)
            and result["correctness"] == "PASSED"
        ):

            result["status"] = "SUCCESS"

        else:

            result["details"] = output[-1500:]

    except subprocess.TimeoutExpired:

        result["status"] = "TIMEOUT"

        result["details"] = (
            f"Exceeded {TIMEOUT} seconds"
        )

    except Exception as error:

        result["details"] = str(error)

    return result


def save_result(row):

    new_file = not output_csv.exists()

    with open(
        output_csv,
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file, fieldnames=FIELDS
        )

        if new_file:
            writer.writeheader()

        writer.writerow(row)


def main():

    for exe in [SEQ, OMP, MPI]:

        if not exe.is_file():

            print("Executable not found:", exe)
            return

    if output_csv.exists():

        print("Result file already exists:")
        print(output_csv)
        print("Rename or back up the file before rerunning.")
        return

    total = len(df) * 9

    completed = 0
    successful = 0

    print("=" * 65)
    print("GAUSSIAN ELIMINATION AUTOMATED BENCHMARK")
    print(f"Datasets: {len(df)}")
    print(f"Configurations: {total}")
    print(f"Repetitions: {REPEAT}")
    print("=" * 65)

    for _, dataset in df.iterrows():

        name = dataset["dataset_name"]
        size = int(dataset["matrix_size"])

        A = ROOT / dataset["matrix_path"]
        B = ROOT / dataset["rhs_path"]

        baseline = None

        configurations = [
            ("Sequential", 1)
        ]

        configurations += [
            ("OpenMP", n)
            for n in CONFIGURATIONS
        ]

        configurations += [
            ("MPI", n)
            for n in CONFIGURATIONS
        ]

        for method, workers in configurations:

            completed += 1

            print(
                f"\n[{completed}/{total}] "
                f"{name} | {size} x {size} | "
                f"{method} | Workers: {workers}",
                flush=True
            )

            result = run_program(
                method, workers, A, B
            )

            elapsed = result[
                "execution_time_seconds"
            ]

            speedup = None
            efficiency = None

            if result["status"] == "SUCCESS":

                successful += 1

                if method == "Sequential":
                    baseline = elapsed

                if baseline is not None:

                    speedup = baseline / elapsed

                    efficiency = (
                        speedup / workers * 100
                    )

            row = {
                "dataset_id": dataset["dataset_id"],
                "dataset_name": name,
                "matrix_size": size,
                "rhs_source": dataset["rhs_source"],
                "implementation": method,
                "workers": workers,
                "repetitions": REPEAT,
                "speedup": speedup,
                "efficiency_percent": efficiency
            }

            row.update(result)

            save_result(row)

            print(
                f"Execution Time: {elapsed}"
            )

            print(
                "Correctness:",
                result["correctness"]
            )

            print(
                "Status:",
                result["status"]
            )

    print("\n" + "=" * 65)
    print("BENCHMARK COMPLETED")
    print(f"Total configurations: {completed}")
    print(f"Successful: {successful}")
    print(f"Unsuccessful: {completed - successful}")
    print(f"Results saved to: {output_csv}")
    print("=" * 65)


if __name__ == "__main__":
    main()
