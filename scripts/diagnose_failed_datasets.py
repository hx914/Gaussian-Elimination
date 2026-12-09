
import argparse
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.io import mmread
from scipy.sparse import issparse
from scipy.linalg import svdvals

ROOT = Path(__file__).resolve().parent.parent


def diagnose_matrix(path):

    A = mmread(path)

    if issparse(A):
        A = A.toarray()

    A = np.asarray(A, dtype=np.float64)

    n = A.shape[0]

    singular_values = svdvals(A)

    largest = singular_values[0]
    smallest = singular_values[-1]

    tolerance = largest * n * np.finfo(float).eps

    rank = int(
        np.sum(singular_values > tolerance)
    )

    condition = (
        largest / smallest
        if smallest > 0
        else np.inf
    )

    nonzero = np.abs(A[A != 0])

    return {
        "matrix_size": n,
        "numerical_rank": rank,
        "rank_deficiency": n - rank,
        "zero_rows": int(
            np.sum(np.all(A == 0, axis=1))
        ),
        "zero_columns": int(
            np.sum(np.all(A == 0, axis=0))
        ),
        "min_nonzero_value": (
            float(nonzero.min())
            if nonzero.size
            else 0.0
        ),
        "max_absolute_value": float(
            np.max(np.abs(A))
        ),
        "smallest_singular_value": smallest,
        "condition_number": condition,
        "rank_tolerance": tolerance
    }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--results",
        required=True,
        help="Benchmark CSV file"
    )

    parser.add_argument(
        "--output",
        default="results/failed_dataset_diagnostics.csv"
    )

    args = parser.parse_args()

    manifest_path = (
        ROOT / "datasets/rhs_preparation_all.csv"
    )

    if not manifest_path.exists():

        manifest_path = (
            ROOT / "datasets/rhs_preparation_results.csv"
        )

    manifest = pd.read_csv(manifest_path)

    results = pd.read_csv(
        ROOT / args.results
    )

    failed = results[
        results["status"] != "SUCCESS"
    ]

    failed_ids = failed["dataset_id"].unique()

    diagnostics = []

    print("=" * 65)
    print("FAILED DATASET DIAGNOSTICS")
    print("Datasets:", len(failed_ids))
    print("=" * 65)

    for index, dataset_id in enumerate(failed_ids, 1):

        row = manifest[
            manifest["dataset_id"] == dataset_id
        ]

        if row.empty:

            print("Dataset not found:", dataset_id)
            continue

        row = row.iloc[0]

        name = row["dataset_name"]

        path = ROOT / str(
            row["matrix_path"]
        ).replace("\\", "/")

        print(
            f"\n[{index}/{len(failed_ids)}] {name}"
        )

        try:

            diagnostic = diagnose_matrix(path)

            diagnostic["dataset_id"] = dataset_id
            diagnostic["dataset_name"] = name
            diagnostic["status"] = "COMPLETED"

            diagnostics.append(diagnostic)

            for key, value in diagnostic.items():
                print(f"{key}: {value}")

        except Exception as error:

            diagnostics.append({
                "dataset_id": dataset_id,
                "dataset_name": name,
                "status": "FAILED",
                "details": str(error)
            })

            print("Diagnostic failed:", error)

    output = ROOT / args.output

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(diagnostics).to_csv(
        output,
        index=False
    )

    print("\n" + "=" * 65)
    print("DIAGNOSTIC COMPLETED")
    print("Results saved to:", output)
    print("=" * 65)


if __name__ == "__main__":
    main()
