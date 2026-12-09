
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

FIRST = ROOT / "results/cuda_benchmark_batch1_original.csv"

SECOND = ROOT / "results/cuda_benchmark_batch2_recovered.csv"

MANIFEST = ROOT / "datasets/rhs_preparation_all.csv"

OUTPUT = ROOT / "results/cuda_benchmark_results_merged.csv"

a = pd.read_csv(FIRST)
b = pd.read_csv(SECOND)
m = pd.read_csv(MANIFEST)

# Verify original batch sizes
assert len(a) == 62
assert len(b) == 138
assert len(m) == 100

assert a["status"].value_counts().to_dict() == {
    "SUCCESS": 48, "FAILED": 14
}

assert b["status"].value_counts().to_dict() == {
    "SUCCESS": 126, "FAILED": 12
}

# Preserve experiment provenance
a["session_id"] = "CUDA_Run_20261208_095918"
a["record_source"] = "ORIGINAL_CSV"

b["session_id"] = "CUDA_Run_20261208_151553_413383"
b["record_source"] = "RECOVERED_CONSOLE_OUTPUT"

# Recover dataset IDs using the manifest
keys = ["dataset_name", "matrix_size"]

lookup = m[
    keys + ["dataset_id", "rhs_source"]
].copy()

assert not lookup.duplicated(keys).any()

b = b.drop(columns=["rhs_source"])

b = b.merge(
    lookup,
    on=keys,
    how="left",
    validate="many_to_one"
)

assert b["dataset_id"].notna().all()

# Verify that the batches do not overlap
assert not set(a["dataset_id"]) & set(b["dataset_id"])

# Merge both batches
df = pd.concat([a, b], ignore_index=True)

assert len(df) == 200
assert df["dataset_id"].nunique() == 100

assert not df.duplicated(
    ["dataset_id", "implementation"]
).any()

assert set(df["dataset_id"]) == set(m["dataset_id"])

# Validate paired sequential and CUDA records
for dataset_id, group in df.groupby("dataset_id"):

    assert len(group) == 2
    assert set(group["implementation"]) == {
        "Sequential", "CUDA"
    }

    assert group["session_id"].nunique() == 1

    seq = group[group["implementation"] == "Sequential"].iloc[0]
    cuda = group[group["implementation"] == "CUDA"].iloc[0]

    if seq["status"] == "SUCCESS" and cuda["status"] == "SUCCESS":

        assert seq["execution_time_seconds"] > 0
        assert cuda["execution_time_seconds"] > 0

        expected = (
            seq["execution_time_seconds"]
            / cuda["execution_time_seconds"]
        )

        assert np.isclose(
            expected,
            cuda["speedup"],
            rtol=1e-6,
            atol=1e-10
        ), f"Speedup mismatch: {dataset_id}"

# Missing recovered residuals remain blank
df.loc[
    df["record_source"] == "RECOVERED_CONSOLE_OUTPUT",
    "scaled_residual_error"
] = np.nan

df = df.sort_values(
    ["matrix_size", "dataset_id", "implementation"],
    ascending=[True, True, False]
)

if OUTPUT.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT}"
    )

df.to_csv(OUTPUT, index=False)

print("=" * 60)
print("CUDA RESULTS MERGE COMPLETED")
print("=" * 60)

print("Total configurations:", len(df))
print("Total datasets:", df["dataset_id"].nunique())

print("\nStatus:")
print(df["status"].value_counts().to_string())

print("\nImplementation summary:")
print(pd.crosstab(
    df["implementation"], df["status"]
).to_string())

print("\nRecord sources:")
print(df["record_source"].value_counts().to_string())

print("\nDuplicate configurations:",
      df.duplicated(
          ["dataset_id", "implementation"]
      ).sum())

print("Missing dataset IDs:",
      df["dataset_id"].isna().sum())

print("Speedup validation: PASSED")

print("\nResults saved to:", OUTPUT)
print("=" * 60)
