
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

previous = pd.read_csv(
    DATASETS / "rhs_preparation_results.csv"
)

OUTPUT = DATASETS / "rhs_preparation_all.csv"

for frame in (df, previous):
    for column in ("local_path", "matrix_path", "rhs_path", "original_rhs_path"):
        if column in frame.columns:
            frame[column] = frame[column].map(
                lambda v: v.replace(chr(92), "/") if isinstance(v, str) else v
            )

# Preserve completed rows from an interrupted run.
if OUTPUT.exists():
    checkpoint = pd.read_csv(OUTPUT)
    previous = pd.concat([previous, checkpoint[checkpoint["status"] == "READY"]], ignore_index=True)
    previous = previous.drop_duplicates("dataset_id", keep="last")

session = requests.Session()

results = []
if OUTPUT.exists():
    # Keep all completed rows on disk until replaced by a new result.
    results = pd.read_csv(OUTPUT).to_dict("records")


def record_result(result):
    results[:] = [r for r in results if str(r["dataset_id"]) != str(result["dataset_id"])]
    results.append(result)


def read_rhs(source, size):

    B = mmread(source)

    if issparse(B):
        B = B.toarray()

    B = np.asarray(B)

    if np.iscomplexobj(B):
        raise ValueError("Complex RHS")

    if B.ndim == 1:
        B = B.reshape(-1, 1)

    if B.shape == (1, size):
        B = B.T

    if B.ndim != 2:
        raise ValueError("Invalid RHS dimensions")

    if B.shape[0] != size or B.shape[1] < 1:
        raise ValueError("Incompatible RHS dimensions")

    b = B[:, 0].astype(np.float64)

    if not np.isfinite(b).all():
        raise ValueError("Invalid RHS values")

    return b, B.shape[1]


def find_original_rhs(row, matrix_path):

    name = str(row["dataset_name"])
    size = int(row["matrix_size"])

    response = session.get(
        row["source_url"], timeout=120
    )

    response.raise_for_status()

    rejected = []

    with tarfile.open(
        fileobj=io.BytesIO(response.content),
        mode="r:gz"
    ) as archive:

        members = [
            m for m in archive.getmembers()
            if m.isfile()
            and m.name.lower().endswith(".mtx")
        ]

        candidates = []

        for member in members:

            filename = Path(member.name).name.lower()

            if filename == f"{name.lower()}.mtx":
                continue

            stem = Path(filename).stem

            if (
                stem in ["b", "rhs"]
                or stem.startswith(name.lower() + "_b")
                or stem.startswith(name.lower() + "_rhs")
                or stem.endswith("_b")
                or stem.endswith("_rhs")
            ):
                candidates.append(member)

        candidates.sort(
            key=lambda m: (
                Path(m.name).name.lower()
                != f"{name.lower()}_b.mtx",
                m.name.lower()
            )
        )

        for member in candidates:

            try:

                with archive.extractfile(member) as file:
                    raw = file.read()

                b, columns = read_rhs(
                    io.BytesIO(raw), size
                )

                original_path = (
                    matrix_path.parent /
                    Path(member.name).name
                )

                if original_path.exists() and original_path.read_bytes() != raw:
                    raise ValueError("Existing original RHS differs; refusing overwrite")
                original_path.write_bytes(raw)

                return (
                    b,
                    columns,
                    original_path,
                    ""
                )

            except Exception as error:

                rejected.append(
                    f"{member.name}: {error}"
                )

        # Record all auxiliary files for auditing.
        auxiliary = [
            m.name for m in members
            if Path(m.name).name.lower()
            != f"{name.lower()}.mtx"
        ]

        details = (
            "Auxiliary files: "
            + ", ".join(auxiliary)
            + "; Rejected RHS: "
            + "; ".join(rejected)
        )

        return None, 0, None, details


def construct_rhs(matrix_path, size):

    A = mmread(matrix_path)

    if A.shape != (size, size):
        raise ValueError("Incorrect matrix dimensions")

    if np.iscomplexobj(A):
        raise ValueError("Complex matrix")

    # Known solution:
    # 1, 2, 3, ..., 10, 1, 2, ...
    x = (
        np.arange(size, dtype=np.float64) % 10
    ) + 1

    b = np.asarray(
        A @ x, dtype=np.float64
    ).reshape(-1)

    if b.size != size:
        raise ValueError("Incorrect RHS size")

    if not np.isfinite(b).all():
        raise ValueError("Invalid constructed RHS")

    return b


def save_rhs(path, b):

    mmwrite(
        path,
        coo_matrix(b.reshape(-1, 1)),
        field="real",
        symmetry="general",
        precision=17
    )


def save_results():

    temporary = OUTPUT.with_suffix(".csv.tmp")
    pd.DataFrame(results).to_csv(temporary, index=False)
    temporary.replace(OUTPUT)


print("=" * 65)
print("COMPLETE RHS PREPARATION")
print(f"Total datasets: {len(df)}")
print("=" * 65)

for _, row in df.iterrows():

    dataset_id = row["dataset_id"]
    name = str(row["dataset_name"])
    size = int(row["matrix_size"])

    matrix_path = ROOT / row["local_path"]

    result = {
        "dataset_id": dataset_id,
        "dataset_name": name,
        "matrix_size": size,
        "matrix_path": matrix_path.relative_to(
            ROOT
        ).as_posix(),
        "rhs_source": "",
        "original_rhs_path": "",
        "rhs_path": "",
        "rhs_columns": "",
        "selected_column": "",
        "status": "PENDING",
        "details": ""
    }

    try:

        if not matrix_path.is_file():
            raise FileNotFoundError(matrix_path)

        old = previous[
            previous["dataset_id"] == dataset_id
        ]

        # Preserve previously prepared RHS files.
        if not old.empty:

            old_row = old.iloc[0]

            if old_row["status"] == "READY":

                old_path = ROOT / old_row["rhs_path"]

                if old_path.is_file():

                    read_rhs(old_path, size)

                    preserved = old_row.to_dict()
                    preserved["matrix_path"] = matrix_path.relative_to(ROOT).as_posix()
                    record_result(preserved)

                    save_results()

                    print(
                        f"[{dataset_id}/100] "
                        f"{name} | "
                        f"EXISTING RHS PRESERVED"
                    )

                    continue

        # Search the original archive again.
        b, columns, original_path, details = (
            find_original_rhs(row, matrix_path)
        )

        result["details"] = details

        if b is not None:

            result["rhs_source"] = (
                "ORIGINAL_SINGLE"
                if columns == 1
                else "ORIGINAL_FIRST_COLUMN"
            )

            result["original_rhs_path"] = (
                original_path.relative_to(
                    ROOT
                ).as_posix()
            )

            result["rhs_columns"] = columns
            result["selected_column"] = 1

        else:

            # Only construct RHS when no usable
            # original RHS candidate was found.
            b = construct_rhs(matrix_path, size)

            result["rhs_source"] = "CONSTRUCTED_AX"

            result["rhs_columns"] = 1
            result["selected_column"] = 1

        output_path = (
            matrix_path.parent /
            f"{name}_rhs_prepared.mtx"
        )

        save_rhs(output_path, b)

        # Verify the saved file.
        saved_b, _ = read_rhs(
            output_path, size
        )

        if not np.array_equal(saved_b, b):
            raise ValueError(
                "Saved RHS values do not match"
            )

        result["rhs_path"] = (
            output_path.relative_to(ROOT).as_posix()
        )

        result["status"] = "READY"

        print(
            f"[{dataset_id}/100] "
            f"{name} | {size} x {size} | "
            f"{result['rhs_source']} | READY"
        )

    except Exception as error:

        result["status"] = "FAILED"
        result["details"] = str(error)

        print(
            f"[{dataset_id}/100] "
            f"{name} | FAILED | {error}"
        )

    record_result(result)

    save_results()


summary = pd.DataFrame(results)

ready = (
    summary["status"] == "READY"
).sum()

original_single = (
    (summary["rhs_source"] == "ORIGINAL_SINGLE")
    & (summary["status"] == "READY")
).sum()

original_multi = (
    (summary["rhs_source"] == "ORIGINAL_FIRST_COLUMN")
    & (summary["status"] == "READY")
).sum()

constructed = (
    (summary["rhs_source"] == "CONSTRUCTED_AX")
    & (summary["status"] == "READY")
).sum()

failed = (
    summary["status"] == "FAILED"
).sum()

print("\n" + "=" * 65)
print("COMPLETE RHS PREPARATION SUMMARY")
print("=" * 65)
print(f"Original single RHS: {original_single}")
print(f"Original first column: {original_multi}")
print(f"Constructed RHS: {constructed}")
print(f"Ready datasets: {ready}")
print(f"Failed datasets: {failed}")
print(f"Total datasets: {len(summary)}")
print(f"Results saved to: {OUTPUT}")
print("=" * 65)
