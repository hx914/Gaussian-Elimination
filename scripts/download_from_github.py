import argparse
import csv
import shutil
import subprocess
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent

REPOSITORY = "https://github.com/hx914/Gaussian-Elimination.git"

MANIFEST = ROOT / "datasets" / "rhs_preparation_all.csv"


def required_files(manifest):
    with manifest.open(
        encoding="utf-8-sig", newline=""
    ) as f:
        rows = list(csv.DictReader(f))

    if len(rows) != 100:
        raise RuntimeError("Expected 100 datasets.")

    if len({r["dataset_id"] for r in rows}) != 100:
        raise RuntimeError("Duplicate dataset IDs.")

    files = set()

    for row in rows:
        if row["status"] != "READY":
            raise RuntimeError(
                f"Dataset not ready: {row['dataset_name']}"
            )

        for column in ["matrix_path", "rhs_path"]:
            path = PurePosixPath(
                row[column].replace("\\", "/")
            )

            if (
                path.is_absolute()
                or ".." in path.parts
                or not path.parts
                or path.parts[0] != "datasets"
                or ":" in str(path)
            ):
                raise RuntimeError(f"Invalid path: {path}")

            files.add(Path(*path.parts))

    return sorted(files)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--check",
        action="store_true",
        help="Check local dataset availability."
    )

    args = parser.parse_args()

    print("=" * 60)
    print("GITHUB AUTOMATIC DATASET DOWNLOAD")
    print("=" * 60)

    print("Repository:", REPOSITORY)
    print("Local directory:", ROOT)

    if MANIFEST.is_file():
        files = required_files(MANIFEST)

        missing = [
            p for p in files
            if not (ROOT / p).is_file()
            or (ROOT / p).stat().st_size == 0
        ]

        print("Required files:", len(files))
        print("Available files:", len(files) - len(missing))
        print("Missing files:", len(missing))

        if not missing:
            print("All required dataset files are available.")
            print("Status: PASSED")
            return

    else:
        print("Local manifest is missing.")

    if args.check:
        print("Check only. No files downloaded.")
        raise SystemExit(1)

    if shutil.which("git") is None:
        raise RuntimeError("Git is not installed.")

    with tempfile.TemporaryDirectory() as temp:
        source = Path(temp) / "repository"

        print("\nDownloading datasets from GitHub...")

        subprocess.run(
            [
                "git", "clone",
                "--depth", "1",
                "--branch", "main",
                REPOSITORY,
                str(source)
            ],
            check=True
        )

        remote_manifest = (
            source / "datasets" / "rhs_preparation_all.csv"
        )

        files = required_files(remote_manifest)

        if MANIFEST.is_file():
            if MANIFEST.read_text(encoding="utf-8-sig") != remote_manifest.read_text(encoding="utf-8-sig"):
                raise RuntimeError(
                    "Local and GitHub manifests differ. "
                    "Please verify the dataset version."
                )

        for relative_path in files:
            origin = source / relative_path

            if not origin.is_file() or origin.stat().st_size == 0:
                raise RuntimeError(
                    f"Missing GitHub file: {relative_path}"
                )

        MANIFEST.parent.mkdir(parents=True, exist_ok=True)

        if not MANIFEST.exists():
            shutil.copy2(remote_manifest, MANIFEST)

        downloaded = 0
        skipped = 0

        for i, relative_path in enumerate(files, 1):
            origin = source / relative_path
            destination = ROOT / relative_path

            if destination.is_file() and destination.stat().st_size > 0:
                skipped += 1
                print(f"[{i}/{len(files)}] SKIPPED: {relative_path}")
                continue

            destination.parent.mkdir(
                parents=True, exist_ok=True
            )

            temporary = destination.with_name(
                destination.name + ".part"
            )

            shutil.copy2(origin, temporary)
            temporary.replace(destination)

            downloaded += 1

            print(
                f"[{i}/{len(files)}] DOWNLOADED: "
                f"{relative_path}"
            )

    print("\n" + "=" * 60)
    print("DATASET DOWNLOAD COMPLETED")
    print("Total datasets: 100")
    print("Required files:", len(files))
    print("Downloaded:", downloaded)
    print("Already available:", skipped)
    print("Status: PASSED")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("Status: FAILED")
        print("Error:", error)
        raise SystemExit(1)

