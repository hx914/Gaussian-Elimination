
import argparse
import csv
import hashlib
import json
import math
import os
import platform
import re
import subprocess

from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

BACKUP = Path(
    os.environ.get("CUDA_BACKUP_DIR", str(ROOT / "results" / "cuda_runs"))
)

REPEAT = 5
TIMEOUT = 1800
THREADS = 256

parser = argparse.ArgumentParser()

parser.add_argument(
    "--limit",
    type=int,
    default=0
)

parser.add_argument(
    "--run-folder",
    type=str,
    default=None
)

parser.add_argument("--previous-results", required=True, type=Path)
args = parser.parse_args()
if args.limit < 0:
    parser.error("--limit must be nonnegative")

MANIFEST = ROOT / "datasets/rhs_preparation_all.csv"

if not MANIFEST.exists():

    MANIFEST = (
        ROOT / "datasets/rhs_preparation_results.csv"
    )

SEQ = ROOT / "bin/gaussian_elimination_sequential"

CUDA = ROOT / "bin/gaussian_elimination_cuda"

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
    "status",
    "details"
]


def command_output(command):

    return subprocess.check_output(
        command,
        text=True,
        stderr=subprocess.STDOUT
    ).strip()


def file_hash(path):

    digest = hashlib.sha256()

    with open(path, "rb") as file:

        for block in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def get_environment():

    cpu_info = Path("/proc/cpuinfo").read_text()

    cpu_match = re.search(
        r"model name\s*:\s*(.+)",
        cpu_info
    )

    gpu_info = command_output([
        "nvidia-smi",
        "--query-gpu=name,uuid,memory.total,driver_version",
        "--format=csv,noheader"
    ])

    return {
        "platform": platform.platform(),
        "cpu_model": (
            cpu_match.group(1).strip()
            if cpu_match
            else "Unknown"
        ),
        "logical_cpus": os.cpu_count(),
        "cpu_affinity": sorted(
            os.sched_getaffinity(0)
        ),
        "gpu": gpu_info,
        "cuda_version": command_output([
            "nvcc", "--version"
        ]),
        "compiler_version": command_output([
            "g++", "--version"
        ]),
        "boot_id": Path(
            "/proc/sys/kernel/random/boot_id"
        ).read_text().strip(),
        "sequential_sha256": file_hash(SEQ),
        "cuda_sha256": file_hash(CUDA),
        "repetitions": REPEAT,
        "threads_per_block": THREADS,
        "timeout_seconds": TIMEOUT
    }


def write_json(path, data):

    temporary = path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(data, indent=4),
        encoding="utf-8"
    )

    temporary.replace(path)


def prepare_run_folder(environment):

    if not BACKUP.is_dir():

        raise RuntimeError(
            "Google Drive backup folder not found."
        )

    if args.run_folder:

        folder = BACKUP / args.run_folder

        if not folder.is_dir():

            raise RuntimeError(
                "Requested run folder does not exist."
            )

        environment_file = (
            folder / "environment_signature.json"
        )

        if not environment_file.is_file():

            raise RuntimeError(
                "Previous environment signature missing. "
                "Start a new run instead."
            )

        previous = json.loads(
            environment_file.read_text()
        )

        if previous != environment:

            print("ENVIRONMENT MISMATCH")

            for key in environment:

                if previous.get(key) != environment[key]:

                    print("\nChanged:", key)
                    print("Previous:", previous.get(key))
                    print("Current:", environment[key])

            raise RuntimeError(
                "Environment changed. "
                "Start a new run folder."
            )

        print("Environment check: PASSED")

    else:

        session_id = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        folder = BACKUP / f"CUDA_Run_{session_id}"

        folder.mkdir(
            parents=True,
            exist_ok=False
        )

        write_json(
            folder / "environment_signature.json",
            environment
        )

    return folder


def get_dataset_signature(row):

    matrix = ROOT / str(
        row["matrix_path"]
    ).replace("\\", "/")

    rhs = ROOT / str(
        row["rhs_path"]
    ).replace("\\", "/")

    if not matrix.is_file():
        raise FileNotFoundError(matrix)

    if not rhs.is_file():
        raise FileNotFoundError(rhs)

    return {
        "dataset_name": str(row["dataset_name"]),
        "matrix_size": int(row["matrix_size"]),
        "rhs_source": str(row["rhs_source"]),
        "matrix_sha256": file_hash(matrix),
        "rhs_sha256": file_hash(rhs)
    }


def load_existing_results(output):

    completed = {}

    if not output.exists():
        return completed

    with output.open(
        newline="",
        encoding="utf-8-sig"
    ) as file:

        reader = csv.DictReader(file)

        if reader.fieldnames != FIELDS:

            raise RuntimeError(
                "CSV format mismatch."
            )

        for row in reader:

            if None in row or any(
                row.get(field) is None
                for field in FIELDS
            ):

                raise RuntimeError(
                    "Incomplete CSV row detected."
                )

            key = (
                str(row["dataset_id"]),
                row["implementation"]
            )

            if key in completed:

                raise RuntimeError(
                    f"Duplicate result: {key}"
                )

            if int(row["repetitions"]) != REPEAT:

                raise RuntimeError(
                    "Repetition settings changed."
                )

            if row["implementation"] not in [
                "Sequential", "CUDA"
            ]:

                raise RuntimeError(
                    "Unknown implementation."
                )

            expected_workers = (
                1
                if row["implementation"] == "Sequential"
                else THREADS
            )

            if int(row["workers"]) != expected_workers:

                raise RuntimeError(
                    "Worker configuration changed."
                )

            if row["status"] not in [
                "SUCCESS", "FAILED", "TIMEOUT"
            ]:

                raise RuntimeError(
                    "Invalid result status."
                )

            completed[key] = row

    return completed


def save_result(output, result):

    new_file = (
        not output.exists()
        or output.stat().st_size == 0
    )

    with output.open(
        "a",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        if new_file:
            writer.writeheader()

        writer.writerow(result)

        file.flush()
        os.fsync(file.fileno())


def extract_number(pattern, output):

    match = re.search(
        pattern,
        output,
        re.IGNORECASE
    )

    if match:

        try:
            return float(match.group(1))

        except ValueError:
            return None

    return None


def run_program(
    row,
    implementation,
    baseline=None
):

    matrix = ROOT / str(
        row["matrix_path"]
    ).replace("\\", "/")

    rhs = ROOT / str(
        row["rhs_path"]
    ).replace("\\", "/")

    executable = (
        SEQ
        if implementation == "Sequential"
        else CUDA
    )

    result = {
        "dataset_id": str(row["dataset_id"]),
        "dataset_name": row["dataset_name"],
        "matrix_size": int(row["matrix_size"]),
        "rhs_source": row["rhs_source"],
        "implementation": implementation,
        "workers": (
            1
            if implementation == "Sequential"
            else THREADS
        ),
        "repetitions": REPEAT,
        "execution_time_seconds": None,
        "scaled_residual_error": None,
        "correctness": "UNKNOWN",
        "speedup": None,
        "status": "FAILED",
        "details": ""
    }

    try:

        command = [
            str(executable),
            "dataset",
            str(matrix),
            str(rhs),
            str(REPEAT)
        ]

        process = subprocess.run(
            command,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=TIMEOUT,
            cwd=ROOT
        )

        output = (
            process.stdout + "\n" +
            process.stderr
        )

        elapsed = extract_number(
            r"Execution Time:\s*([0-9.eE+-]+)",
            output
        )

        residual = extract_number(
            r"Scaled Residual Error:\s*([0-9.eE+-]+)",
            output
        )

        correctness = re.search(
            r"Correctness Check:\s*(\w+)",
            output
        )

        result["execution_time_seconds"] = elapsed

        result["scaled_residual_error"] = residual

        if correctness:

            result["correctness"] = (
                correctness.group(1).upper()
            )

        if implementation == "CUDA":

            configured = extract_number(
                r"Threads per Block:\s*(\d+)",
                output
            )

            model = re.search(r"Execution Model:\s*([^\r\n]+)", output)
            if result["correctness"] == "PASSED" and (
                configured != THREADS or not model or model.group(1).strip() != "Row-Based"
            ):

                result["details"] = (
                    "Incorrect CUDA thread configuration or execution model\n"
                    + output[-1500:]
                )

                return result

        valid = (
            process.returncode == 0
            and result["correctness"] == "PASSED"
            and elapsed is not None
            and math.isfinite(elapsed)
            and elapsed > 0
            and residual is not None
            and math.isfinite(residual)
        )

        if valid:

            result["status"] = "SUCCESS"

            if implementation == "Sequential":

                result["speedup"] = 1.0

            elif baseline is not None and baseline > 0:

                result["speedup"] = baseline / elapsed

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


def main():

    for executable in [SEQ, CUDA]:

        if not executable.is_file():

            raise FileNotFoundError(executable)

    df = pd.read_csv(
        MANIFEST,
        dtype={"dataset_id": str}
    )

    df = df[df["status"] == "READY"]

    old = pd.read_csv(args.previous_results, dtype={"dataset_id": str})
    old_keys = set(zip(old["dataset_id"], old["implementation"]))
    old_ids = set(old["dataset_id"])
    if (len(old) != 62 or len(old_ids) != 31 or len(old_keys) != 62
            or old_keys != {(i, m) for i in old_ids for m in ["Sequential", "CUDA"]}):
        raise RuntimeError("Expected 31 previously attempted dataset pairs.")
    if len(df) != 100 or df["dataset_id"].nunique() != 100 or not old_ids <= set(df["dataset_id"]):
        raise RuntimeError("Expected 100 unique READY datasets including previous IDs.")
    df = df[~df["dataset_id"].isin(old_ids)].copy()
    if len(df) != 69 or not df["rhs_source"].eq("CONSTRUCTED_AX").all():
        raise RuntimeError("Unexpected remaining dataset selection.")
    df = df.sort_values(["matrix_size", "dataset_id"])

    if args.limit > 0:
        df = df.head(args.limit)

    if df["dataset_id"].duplicated().any():

        raise RuntimeError(
            "Duplicate dataset IDs in manifest."
        )

    environment = get_environment()
    environment["previous_results_sha256"] = file_hash(args.previous_results)
    environment["selected_ids"] = df["dataset_id"].tolist()
    environment["script_sha256"] = file_hash(Path(__file__))
    environment["execution_model"] = "Row-Based"

    folder = prepare_run_folder(environment)

    output = folder / (
        "cuda_benchmark_test.csv"
        if args.limit > 0
        else "cuda_benchmark_results.csv"
    )

    signature_file = (
        folder / "dataset_signatures.json"
    )

    signatures = {}

    if signature_file.exists():

        signatures = json.loads(
            signature_file.read_text()
        )

    completed = load_existing_results(output)

    for _, row in df.iterrows():

        dataset_id = str(row["dataset_id"])

        current = get_dataset_signature(row)

        if dataset_id in signatures:

            if signatures[dataset_id] != current:

                raise RuntimeError(
                    f"Dataset changed: {dataset_id}"
                )

        else:

            if any(
                key[0] == dataset_id
                for key in completed
            ):

                raise RuntimeError(
                    "Missing previous dataset signature."
                )

            signatures[dataset_id] = current

    write_json(
        signature_file,
        signatures
    )

    expected_keys = {
        (str(row["dataset_id"]), impl)
        for _, row in df.iterrows()
        for impl in ["Sequential", "CUDA"]
    }

    if set(completed) - expected_keys:
        raise RuntimeError("Unexpected results in run folder.")

    completed_keys = (
        expected_keys.intersection(completed)
    )

    total = len(expected_keys)

    counter = len(completed_keys)

    previous_count = counter

    print("=" * 65)
    print("CUDA GAUSSIAN ELIMINATION BENCHMARK")
    print("Mode: SAFE RESUME")
    print("Manifest:", MANIFEST.name)
    print("Datasets:", len(df))
    print("Configurations:", total)
    print("Repetitions:", REPEAT)
    print("Previously completed:", counter)
    print("Remaining:", total - counter)
    print("Run folder:", folder)
    print("=" * 65)

    for _, row in df.iterrows():

        dataset_id = str(row["dataset_id"])

        baseline = None

        for implementation in [
            "Sequential", "CUDA"
        ]:

            key = (
                dataset_id,
                implementation
            )

            if key in completed:

                result = completed[key]

                print(
                    f"[SKIPPED] "
                    f"{row['dataset_name']} | "
                    f"{implementation} | "
                    f"{result['status']}",
                    flush=True
                )

            else:

                print(
                    f"\n[{counter + 1}/{total}] "
                    f"{row['dataset_name']} | "
                    f"{row['matrix_size']} x "
                    f"{row['matrix_size']} | "
                    f"{implementation}",
                    flush=True
                )

                result = run_program(
                    row,
                    implementation,
                    baseline
                )

                save_result(output, result)

                completed[key] = result

                counter += 1

            if (
                implementation == "Sequential"
                and result["status"] == "SUCCESS"
            ):

                value = float(
                    result["execution_time_seconds"]
                )

                if math.isfinite(value) and value > 0:

                    baseline = value

            print(
                "Execution Time:",
                result["execution_time_seconds"]
            )

            print(
                "Correctness:",
                result["correctness"]
            )

            print("Speedup:", result["speedup"])

            print(
                "Status:",
                result["status"],
                flush=True
            )

    current_results = [
        completed[key]
        for key in expected_keys
        if key in completed
    ]

    successful = sum(
        row["status"] == "SUCCESS"
        for row in current_results
    )

    print("\n" + "=" * 65)
    print("CUDA BENCHMARK COMPLETED")
    print("Total configurations:", len(current_results))
    print("Previously completed:", previous_count)
    print("Newly completed:", counter - previous_count)
    print("Successful:", successful)
    print("Unsuccessful:", len(current_results) - successful)
    print("Results saved to:", output)
    print("=" * 65)


if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print("\nBENCHMARK INTERRUPTED")
        print("Completed results are preserved.")

    except Exception as error:

        print("\nBENCHMARK STOPPED")
        print("Error:", error)

        raise SystemExit(1)
