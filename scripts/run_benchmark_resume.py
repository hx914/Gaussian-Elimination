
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

manifest = (
    ROOT / "datasets/rhs_preparation_all.csv"
)

if not manifest.exists():

    manifest = (
        ROOT / "datasets/rhs_preparation_results.csv"
    )

df = pd.read_csv(
    manifest,
    dtype={"dataset_id": str}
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

        try:
            return float(match.group(1))
        except ValueError:
            return None

    return None


def load_existing_results():

    existing = {}

    if not output_csv.exists():
        return existing

    with open(
        output_csv,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames != FIELDS:

            raise RuntimeError(
                "Existing CSV format does not match."
            )

        for row in reader:

            if None in row or any(
                row.get(field) is None
                for field in FIELDS
            ):

                raise RuntimeError(
                    "Incomplete CSV row detected."
                )

            if row["status"] not in [
                "SUCCESS", "FAILED", "TIMEOUT"
            ]:

                raise RuntimeError(
                    "Invalid result status detected."
                )

            if int(row["repetitions"]) != REPEAT:

                raise RuntimeError(
                    "Repetition settings do not match."
                )

            key = (
                str(row["dataset_id"]),
                row["implementation"],
                int(row["workers"])
            )

            if key in existing:

                raise RuntimeError(
                    f"Duplicate result detected: {key}"
                )

            existing[key] = row

    return existing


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
                    "Incorrect thread configuration\n"
                    + output[-1500:]
                )

                return result

        elif method == "MPI":

            configured = extract_number(
                r"Number of Processes:\s*(\d+)",
                output
            )

            if configured != workers:

                result["details"] = (
                    "Incorrect process configuration\n"
                    + output[-1500:]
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

        file.flush()
        os.fsync(file.fileno())


def get_baseline(existing, dataset_id):

    key = (
        str(dataset_id),
        "Sequential",
        1
    )

    row = existing.get(key)

    if row is None:
        return None

    if row["status"] != "SUCCESS":
        return None

    try:

        value = float(
            row["execution_time_seconds"]
        )

        if math.isfinite(value) and value > 0:
            return value

    except (ValueError, TypeError):

        pass

    return None


def main():

    for exe in [SEQ, OMP, MPI]:

        if not exe.is_file():

            print("Executable not found:", exe)
            return

    existing = load_existing_results()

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

    expected_keys = set()

    for _, dataset in df.iterrows():

        dataset_id = str(
            dataset["dataset_id"]
        )

        for method, workers in configurations:

            expected_keys.add(
                (dataset_id, method, workers)
            )

    total = len(expected_keys)

    completed_keys = (
        expected_keys.intersection(existing)
    )

    completed = len(completed_keys)

    successful = sum(
        existing[key]["status"] == "SUCCESS"
        for key in completed_keys
    )

    previous_completed = completed

    # Verify existing result metadata.

    for _, dataset in df.iterrows():

        dataset_id = str(dataset["dataset_id"])

        for method, workers in configurations:

            key = (dataset_id, method, workers)

            if key not in existing:
                continue

            old = existing[key]

            if (
                old["dataset_name"]
                != str(dataset["dataset_name"])

                or int(old["matrix_size"])
                != int(dataset["matrix_size"])

                or old["rhs_source"]
                != str(dataset["rhs_source"])
            ):

                raise RuntimeError(
                    f"Dataset metadata changed: {key}"
                )

    print("=" * 65)
    print("GAUSSIAN ELIMINATION AUTOMATED BENCHMARK")
    print("Mode: RESUME")
    print("Manifest:", manifest.name)
    print(f"Datasets: {len(df)}")
    print(f"Configurations: {total}")
    print(f"Repetitions: {REPEAT}")
    print(f"Previously completed: {completed}")
    print(f"Remaining: {total - completed}")
    print("=" * 65)

    for _, dataset in df.iterrows():

        dataset_id = str(
            dataset["dataset_id"]
        )

        name = dataset["dataset_name"]

        size = int(
            dataset["matrix_size"]
        )

        A = ROOT / str(
            dataset["matrix_path"]
        ).replace("\\", "/")

        B = ROOT / str(
            dataset["rhs_path"]
        ).replace("\\", "/")

        baseline = get_baseline(
            existing,
            dataset_id
        )

        for method, workers in configurations:

            key = (
                dataset_id,
                method,
                workers
            )

            if key in existing:

                print(
                    f"[SKIPPED] {name} | "
                    f"{method} | Workers: {workers} | "
                    f"{existing[key]['status']}",
                    flush=True
                )

                continue

            if not A.is_file():

                raise FileNotFoundError(
                    f"Matrix A not found: {A}"
                )

            if not B.is_file():

                raise FileNotFoundError(
                    f"Vector B not found: {B}"
                )

            print(
                f"\n[{completed + 1}/{total}] "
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

                if method == "Sequential":

                    baseline = elapsed

                if baseline is not None:

                    speedup = baseline / elapsed

                    efficiency = (
                        speedup / workers * 100
                    )

            row = {
                "dataset_id": dataset_id,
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

            existing[key] = row

            completed += 1

            if result["status"] == "SUCCESS":

                successful += 1

            print("Execution Time:", elapsed)

            print(
                "Correctness:",
                result["correctness"]
            )

            print("Speedup:", speedup)

            print(
                "Efficiency (%):",
                efficiency
            )

            print(
                "Status:",
                result["status"]
            )

    print("\n" + "=" * 65)
    print("BENCHMARK COMPLETED")
    print(f"Total configurations: {completed}")
    print(f"Previously completed: {previous_completed}")
    print(f"Newly completed: {completed - previous_completed}")
    print(f"Successful: {successful}")
    print(f"Unsuccessful: {completed - successful}")
    print(f"Results saved to: {output_csv}")
    print("=" * 65)


if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\nBENCHMARK INTERRUPTED")
        print("Completed results are preserved.")
        print("Run the same command to resume.")

    except Exception as error:

        print("\nBENCHMARK STOPPED")
        print("Error:", error)

        raise SystemExit(1)
