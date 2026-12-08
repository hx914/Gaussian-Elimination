
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.io import mmread, mmwrite
from scipy.sparse import issparse, coo_matrix

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"

df = pd.read_csv(DATASETS / "dataset_list.csv")
rhs_df = pd.read_csv(DATASETS / "rhs_check_results.csv")

results = []

MULTI_RHS = {
    "pivtol",
    "TSOPF_RS_b9_c6"
}


def download_original_rhs(row):

    name = row["dataset_name"]

    response = requests.get(
        row["source_url"], timeout=120
    )
    response.raise_for_status()

    with tarfile.open(
        fileobj=io.BytesIO(response.content),
        mode="r:gz"
    ) as archive:

        for member in archive.getmembers():

            if not member.isfile():
                continue

            filename = Path(member.name).name

            if filename.lower() == f"{name}_b.mtx".lower():

                with archive.extractfile(member) as file:
                    raw = file.read()

                matrix_path = ROOT / row["local_path"]
                original_path = matrix_path.parent / filename

                original_path.write_bytes(raw)

                return original_path

    raise ValueError("Original RHS file not found")


print("=" * 60)
print("PREPARING ORIGINAL RHS VECTORS")
print("=" * 60)

for _, row in df.iterrows():

    dataset_id = row["dataset_id"]
    name = row["dataset_name"]
    size = int(row["matrix_size"])

    rhs_row = rhs_df[
        rhs_df["dataset_id"] == dataset_id
    ].iloc[0]

    result = {
        "dataset_id": dataset_id,
        "dataset_name": name,
        "matrix_size": size,
        "matrix_path": row["local_path"],
        "rhs_source": "",
        "original_rhs_path": "",
        "rhs_path": "",
        "rhs_columns": "",
        "selected_column": "",
        "status": "PENDING",
        "details": ""
    }

    try:

        if rhs_row["rhs_status"] == "ORIGINAL_RHS_FOUND":

            original_path = ROOT / rhs_row["rhs_path"]

        elif name in MULTI_RHS:

            original_path = download_original_rhs(row)

        else:

            result["status"] = "WAITING_FOR_CONFIRMATION"
            results.append(result)

            print(
                f"[{dataset_id}/100] "
                f"{name} | WAITING"
            )

            continue

        B = mmread(original_path)

        if issparse(B):
            B = B.toarray()

        B = np.asarray(B)

        if np.iscomplexobj(B):
            raise ValueError("Complex RHS")

        if B.ndim == 1:
            B = B.reshape(-1, 1)

        if B.shape == (1, size):
            B = B.T

        if B.ndim != 2 or B.shape[0] != size:
            raise ValueError("Incorrect RHS dimensions")

        if B.shape[1] < 1:
            raise ValueError("Empty RHS")

        columns = B.shape[1]

        # Use the first original RHS column.
        b = B[:, 0].astype(np.float64)

        if not np.isfinite(b).all():
            raise ValueError("Invalid RHS values")

        matrix_path = ROOT / row["local_path"]

        output_path = (
            matrix_path.parent /
            f"{name}_rhs_prepared.mtx"
        )

        # Standard Matrix Market coordinate format.
        mmwrite(
            output_path,
            coo_matrix(b.reshape(-1, 1)),
            field="real",
            symmetry="general",
            precision=17
        )

        result["rhs_source"] = (
            "ORIGINAL_SINGLE"
            if columns == 1
            else "ORIGINAL_FIRST_COLUMN"
        )

        result["original_rhs_path"] = (
            original_path.relative_to(ROOT).as_posix()
        )

        result["rhs_path"] = (
            output_path.relative_to(ROOT).as_posix()
        )

        result["rhs_columns"] = columns
        result["selected_column"] = 1
        result["status"] = "READY"

        print(
            f"[{dataset_id}/100] "
            f"{name} | "
            f"{size} x 1 | "
            f"READY"
        )

    except Exception as error:

        result["status"] = "FAILED"
        result["details"] = str(error)

        print(
            f"[{dataset_id}/100] "
            f"{name} | FAILED | {error}"
        )

    results.append(result)

summary = pd.DataFrame(results)

output_csv = DATASETS / "rhs_preparation_results.csv"

summary.to_csv(output_csv, index=False)

ready = (summary["status"] == "READY").sum()

waiting = (
    summary["status"] == "WAITING_FOR_CONFIRMATION"
).sum()

failed = (summary["status"] == "FAILED").sum()

print("\n" + "=" * 60)
print("RHS PREPARATION SUMMARY")
print("=" * 60)
print(f"Ready datasets: {ready}")
print(f"Waiting datasets: {waiting}")
print(f"Failed datasets: {failed}")
print(f"Total datasets: {len(summary)}")
print(f"Results saved to: {output_csv}")
print("=" * 60)
