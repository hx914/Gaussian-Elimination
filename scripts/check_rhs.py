
import io
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.io import mmread
from scipy.sparse import issparse

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"

CSV_PATH = DATASETS / "dataset_list.csv"
OUTPUT_PATH = DATASETS / "rhs_check_results.csv"

df = pd.read_csv(CSV_PATH)
results = []

session = requests.Session()

print("=" * 60)
print("CHECKING ORIGINAL RHS VECTORS")
print(f"Total datasets: {len(df)}")
print("=" * 60)

for index, row in df.iterrows():

    name = str(row["dataset_name"])
    size = int(row["matrix_size"])
    url = str(row["source_url"])

    matrix_path = ROOT / row["local_path"]

    result = {
        "dataset_id": row["dataset_id"],
        "group": row["group"],
        "dataset_name": name,
        "matrix_size": size,
        "rhs_status": "NOT_CHECKED",
        "rhs_path": "",
        "details": ""
    }

    try:
        response = session.get(url, timeout=120)
        response.raise_for_status()

        with tarfile.open(
            fileobj=io.BytesIO(response.content),
            mode="r:gz"
        ) as archive:

            valid_rhs = False
            candidates = []

            expected_names = {
                f"{name}_b.mtx".lower(),
                f"{name}_rhs.mtx".lower(),
                "b.mtx",
                "rhs.mtx"
            }

            for member in archive.getmembers():

                if not member.isfile():
                    continue

                filename = Path(member.name).name

                if filename.lower() in expected_names:
                    candidates.append(member)

            for member in candidates:

                try:
                    with archive.extractfile(member) as file:
                        raw = file.read()

                    b = mmread(io.BytesIO(raw))

                    if issparse(b):
                        b = b.toarray()

                    b = np.asarray(b)

                    if np.iscomplexobj(b):
                        continue

                    if b.shape not in [
                        (size, 1),
                        (1, size),
                        (size,)
                    ]:
                        continue

                    if not np.isfinite(b).all():
                        continue

                    rhs_path = (
                        matrix_path.parent /
                        Path(member.name).name
                    )

                    rhs_path.write_bytes(raw)

                    result["rhs_status"] = "ORIGINAL_RHS_FOUND"
                    result["rhs_path"] = str(
                        rhs_path.relative_to(ROOT)
                    )

                    valid_rhs = True
                    break

                except Exception:
                    continue

            if not valid_rhs:

                if candidates:
                    result["rhs_status"] = "INCOMPATIBLE_RHS"
                else:
                    result["rhs_status"] = "NO_STANDARD_RHS_FOUND"

    except Exception as error:

        result["rhs_status"] = "CHECK_FAILED"
        result["details"] = str(error)

    results.append(result)

    pd.DataFrame(results).to_csv(
        OUTPUT_PATH, index=False
    )

    print(
        f"[{index + 1}/{len(df)}] "
        f"{name} | {size} x {size} | "
        f"{result['rhs_status']}"
    )

summary = pd.DataFrame(results)

print("\n" + "=" * 60)
print("RHS CHECK SUMMARY")
print("=" * 60)

statuses = [
    "ORIGINAL_RHS_FOUND",
    "NO_STANDARD_RHS_FOUND",
    "INCOMPATIBLE_RHS",
    "CHECK_FAILED"
]

for status in statuses:

    count = (
        summary["rhs_status"] == status
    ).sum()

    print(f"{status}: {count}")

print(f"Total datasets: {len(summary)}")
print(f"Results saved to: {OUTPUT_PATH}")
print("=" * 60)
