
import csv
import io
import shutil
import tarfile
from pathlib import Path

import numpy as np
import requests
from scipy.io import mmread
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import splu

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
DATASETS.mkdir(exist_ok=True)

INDEX_URL = "https://sparse.tamu.edu/files/ssstats.csv"
BASE_URL = "https://sparse.tamu.edu/MM"

SIZE_GROUPS = [
    (5, 100, 20),
    (101, 500, 20),
    (501, 1000, 20),
    (1001, 2000, 15),
    (2001, 4000, 15),
    (4001, 8000, 10)
]

TARGET = 100
MAX_DOWNLOAD = 100 * 1024 * 1024

session = requests.Session()
results = []


def get_matrix_list():
    print("Downloading SuiteSparse dataset index...")

    response = session.get(INDEX_URL, timeout=60)
    response.raise_for_status()

    matrices = []

    for row in csv.reader(io.StringIO(response.text)):
        try:
            group = row[0].strip()
            name = row[1].strip()
            rows = int(row[2])
            cols = int(row[3])
            nnz = int(row[4])

            if rows == cols and 5 <= rows <= 8000:
                matrices.append({
                    "group": group,
                    "name": name,
                    "size": rows,
                    "nnz": nnz
                })

        except (ValueError, IndexError):
            continue

    return sorted(matrices, key=lambda m: m["size"])


def download_matrix(matrix):
    group = matrix["group"]
    name = matrix["name"]

    folder = DATASETS / group / name
    folder.mkdir(parents=True, exist_ok=True)

    matrix_path = folder / f"{name}.mtx"
    archive_path = folder / f"{name}.tar.gz"

    url = f"{BASE_URL}/{group}/{name}.tar.gz"

    if not matrix_path.exists():
        try:
            with session.get(
                url, stream=True, timeout=120
            ) as response:

                response.raise_for_status()
                total = 0

                with open(archive_path, "wb") as file:
                    for chunk in response.iter_content(65536):
                        total += len(chunk)

                        if total > MAX_DOWNLOAD:
                            raise ValueError("Download too large")

                        file.write(chunk)

            with tarfile.open(archive_path, "r:gz") as tar:
                member = next(
                    m for m in tar.getmembers()
                    if m.isfile()
                    and Path(m.name).name == f"{name}.mtx"
                )

                with tar.extractfile(member) as source:
                    with open(matrix_path, "wb") as output:
                        shutil.copyfileobj(source, output)

        finally:
            archive_path.unlink(missing_ok=True)

    return matrix_path, url


def validate_matrix(matrix_path, expected_size):
    A = mmread(matrix_path)

    if np.iscomplexobj(A):
        raise ValueError("Complex matrix")

    A = csc_matrix(A, dtype=np.float64)

    if A.shape != (expected_size, expected_size):
        raise ValueError("Incorrect matrix dimensions")

    if not np.isfinite(A.data).all():
        raise ValueError("Invalid matrix values")

    if A.nnz == 0:
        raise ValueError("Empty matrix")

    # Reject singular matrices using sparse LU.
    splu(A)

    return A


def save_results():
    path = DATASETS / "dataset_list.csv"

    fields = [
        "dataset_id",
        "group",
        "dataset_name",
        "matrix_size",
        "nonzeros",
        "file_size_bytes",
        "dense_size_bytes",
        "source_url",
        "local_path",
        "validation"
    ]

    with open(
        path, "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)


def main():
    matrices = get_matrix_list()

    print(f"Candidate matrices: {len(matrices)}")
    print("=" * 60)
    print("SUITESPARSE DATASET COLLECTION")
    print("=" * 60)

    for minimum, maximum, quota in SIZE_GROUPS:
        count = 0

        candidates = [
            m for m in matrices
            if minimum <= m["size"] <= maximum
        ]

        # Spread candidates across the size range.
        if candidates:
            indices = np.linspace(
                0, len(candidates) - 1,
                min(quota, len(candidates)),
                dtype=int
            )

            selected = set(indices.tolist())

            candidates = (
                [candidates[i] for i in indices]
                + [
                    m for i, m in enumerate(candidates)
                    if i not in selected
                ]
            )

        print(f"\nSize range: {minimum}-{maximum}")

        for matrix in candidates:
            if count >= quota:
                break

            name = matrix["name"]
            size = matrix["size"]

            try:
                matrix_path, url = download_matrix(matrix)
                A = validate_matrix(matrix_path, size)

                results.append({
                    "dataset_id": len(results) + 1,
                    "group": matrix["group"],
                    "dataset_name": name,
                    "matrix_size": size,
                    "nonzeros": A.nnz,
                    "file_size_bytes": matrix_path.stat().st_size,
                    "dense_size_bytes": size * size * 8,
                    "source_url": url,
                    "local_path": str(
                        matrix_path.relative_to(ROOT)
                    ),
                    "validation": "PASSED"
                })

                count += 1
                save_results()

                print(
                    f"[{len(results)}/{TARGET}] "
                    f"{name} | {size} x {size} | PASSED"
                )

            except Exception as error:
                print(f"SKIPPED: {name} | {error}")

        print(f"Collected in this range: {count}/{quota}")

    save_results()

    print("\n" + "=" * 60)
    print("DATASET COLLECTION FINISHED")
    print(f"Valid datasets: {len(results)}/{TARGET}")
    print(f"Dataset list: {DATASETS / 'dataset_list.csv'}")

    if len(results) < TARGET:
        print("WARNING: Dataset target not reached.")

    print("=" * 60)


if __name__ == "__main__":
    main()
