import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"


def run_script(name, arguments=None):
    command = [
        sys.executable,
        "-u",
        str(SCRIPTS / name)
    ]

    if arguments:
        command.extend(arguments)

    subprocess.run(
        command,
        cwd=ROOT,
        check=True
    )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["cpu", "cuda", "download"],
        default="cpu"
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0
    )

    args = parser.parse_args()

    if args.limit < 0 or args.limit > 100:
        parser.error("--limit must be between 0 and 100")

    print("=" * 60, flush=True)
    print("GAUSSIAN ELIMINATION AUTOMATED EXPERIMENT", flush=True)
    print("=" * 60, flush=True)

    print("\nSTEP 1: Dataset Download and Availability Check", flush=True)

    run_script("download_from_github.py")

    if args.mode == "download":
        print("\nDataset preparation completed.")
        return

    print("\nSTEP 2: Automated Benchmark", flush=True)

    benchmark_args = []

    if args.limit > 0:
        benchmark_args.extend([
            "--limit", str(args.limit)
        ])

    if args.mode == "cpu":
        run_script(
            "run_benchmark_resume.py",
            benchmark_args
        )

    elif args.mode == "cuda":
        run_script(
            "run_cuda_benchmark_resume.py",
            benchmark_args
        )

    print("\nExperiment script finished.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nExperiment interrupted.")
        raise SystemExit(130)
    except Exception as error:
        print("\nExperiment failed:", error)
        raise SystemExit(1)
