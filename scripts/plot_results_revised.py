
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

SOURCE = ROOT / "results" / "final_analysis" / "tables"
OUTPUT = ROOT / "results" / "revised_analysis"

GRAPHS = OUTPUT / "graphs"
TABLES = OUTPUT / "tables"

GRAPHS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

# Load existing experimental results
execution = pd.read_csv(
    SOURCE / "overall_execution_time_comparison.csv"
)

speedup = pd.read_csv(
    SOURCE / "speedup_comparison.csv"
)

colors = {
    "Sequential (Windows)": "#1f77b4",
    "OpenMP (4 threads)": "#ff7f0e",
    "MPI (4 processes)": "#2ca02c",
    "Sequential (Colab)": "#d62728",
    "CUDA (256 threads/block)": "#9467bd"
}

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "legend.fontsize": 9
})


def save_graph(name):
    plt.tight_layout()
    plt.savefig(
        GRAPHS / f"{name}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


# Validate existing results
for data, metric in [
    (execution, "execution_time_seconds"),
    (speedup, "speedup")
]:
    if not (
        data["status"].eq("SUCCESS")
        & data["correctness"].eq("PASSED")
        & np.isfinite(data[metric])
        & data[metric].gt(0)
    ).all():
        raise ValueError("Invalid experimental results")

    if data.duplicated(["dataset_id", "series"]).any():
        raise ValueError("Duplicate dataset results")


# ==========================================
# GRAPH 1: Overall Execution Time Comparison
# ==========================================

plt.figure(figsize=(11, 6))

for label, data in execution.groupby("series"):
    plt.scatter(
        data["matrix_size"],
        data["execution_time_seconds"],
        label=label,
        color=colors.get(label),
        s=24,
        alpha=0.75
    )

count = execution["dataset_id"].nunique()

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Matrix Size (n)")
plt.ylabel("Execution Time (seconds)")

plt.title(
    f"Overall Execution Time Comparison\n"
    f"Windows and Google Colab ({count} Matched Datasets)"
)

plt.grid(True, which="both", alpha=0.2)
plt.legend()

save_graph("overall_execution_time_revised")


# ==========================================
# GRAPH 2: Overall Speedup Comparison
# ==========================================

plt.figure(figsize=(11, 6))

for label, data in speedup.groupby("series"):
    plt.scatter(
        data["matrix_size"],
        data["speedup"],
        label=label,
        color=colors.get(label),
        s=28,
        alpha=0.8
    )

plt.axhline(
    y=1,
    color="black",
    linestyle="--",
    linewidth=1.5,
    label="Sequential Baseline (1x)"
)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Matrix Size (n)")
plt.ylabel("Speedup (x)")

plt.title(
    "Overall Speedup Comparison\n"
    "Relative to Respective Platform Baselines"
)

plt.grid(True, which="both", alpha=0.2)
plt.legend()

save_graph("overall_speedup_revised")


# ==========================================
# GRAPH 3: Speedup by Matrix Size Group
# ==========================================

speedup["size_group"] = pd.cut(
    speedup["matrix_size"],
    bins=[0, 100, 1999, np.inf],
    labels=["Small", "Medium", "Large"]
)

summary = speedup.groupby(
    ["size_group", "implementation"],
    observed=True
)["speedup"].median().unstack()

summary = summary.reindex(
    index=["Small", "Medium", "Large"],
    columns=["OpenMP", "MPI", "CUDA"]
)

summary.insert(0, "Sequential", 1.0)

summary.to_csv(
    TABLES / "grouped_median_speedup.csv"
)

ax = summary.plot(
    kind="bar",
    figsize=(11, 6),
    width=0.8,
    rot=0,
    color=[
        "#64748b",
        "#ff7f0e",
        "#2ca02c",
        "#9467bd"
    ]
)

ax.axhline(
    y=1,
    color="black",
    linestyle="--",
    linewidth=1.3
)

for container in ax.containers:
    ax.bar_label(
        container,
        fmt="%.3f",
        padding=3,
        fontsize=9
    )

ax.set_xlabel("Matrix Size Group")
ax.set_ylabel("Median Speedup (x)")

ax.set_title(
    "Median Speedup by Matrix Size Group"
)

ax.set_xticklabels([
    "Small\nn <= 100",
    "Medium\n101 <= n < 2000",
    "Large\nn >= 2000"
])

ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
ax.set_ylim(0, summary.max().max() * 1.25)

save_graph("grouped_speedup_comparison")


# ==========================================
# GRAPH 4: Large Matrix Speedup
# ==========================================

large = speedup[speedup["matrix_size"] >= 2000]

large_summary = large.groupby(
    "implementation"
)["speedup"].median().reindex(
    ["OpenMP", "MPI", "CUDA"]
)

large_summary = pd.concat([
    pd.Series({"Sequential": 1.0}),
    large_summary
])

large_summary.to_csv(
    TABLES / "large_matrix_speedup.csv",
    header=["median_speedup"]
)

plt.figure(figsize=(9, 5))

bars = plt.bar(
    large_summary.index,
    large_summary.values,
    color=[
        "#64748b",
        "#ff7f0e",
        "#2ca02c",
        "#9467bd"
    ],
    width=0.55
)

plt.axhline(
    y=1,
    color="black",
    linestyle="--",
    label="Sequential Baseline (1x)"
)

plt.bar_label(bars, fmt="%.3fx", padding=4)

plt.xlabel("Implementation")
plt.ylabel("Median Speedup (x)")

plt.title(
    "Median Speedup for Large Matrices\n"
    f"n >= 2000 ({large['dataset_id'].nunique()} Datasets)"
)

plt.ylim(0, large_summary.max() * 1.25)
plt.grid(axis="y", alpha=0.2)
plt.legend()

save_graph("large_matrix_speedup")


# Save dataset counts for transparency
counts = speedup.groupby(
    "size_group",
    observed=True
)["dataset_id"].nunique()

counts.to_csv(
    TABLES / "matrix_group_dataset_counts.csv",
    header=["dataset_count"]
)

print("\n========== REVISED ANALYSIS ==========")

print("\nMatrix Size Group Dataset Counts:")
print(counts)

print("\nMedian Speedup by Matrix Size:")
print(summary.round(3))

print("\nLarge Matrix Speedup:")
print(large_summary.round(3))

print("\nStatus: COMPLETED")
print("Output folder:", OUTPUT)
