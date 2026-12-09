
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent

RESULTS = ROOT / "results"
GRAPHS = ROOT / "graphs"
TABLES = RESULTS / "tables"

GRAPHS.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)

parser = argparse.ArgumentParser()

parser.add_argument(
    "--cpu",
    default="results/benchmark_results.csv"
)

parser.add_argument(
    "--cuda",
    default="results/cuda_benchmark_results_merged.csv"
)

args = parser.parse_args()

plt.rcParams.update({
    "font.size": 11,
    "figure.figsize": (10, 6),
    "figure.dpi": 120
})


def load_results(path):

    df = pd.read_csv(
        path,
        dtype={"dataset_id": str}
    )

    for column in [
        "matrix_size",
        "workers",
        "execution_time_seconds",
        "speedup",
        "efficiency_percent"
    ]:

        if column in df.columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    return df


def successful_results(df):

    return df[
        (df["status"] == "SUCCESS")
        & (df["correctness"] == "PASSED")
        & np.isfinite(df["execution_time_seconds"])
        & (df["execution_time_seconds"] > 0)
    ].copy()


def save_graph(filename):

    plt.grid(
        True,
        linestyle="--",
        alpha=0.3
    )

    plt.legend()
    plt.tight_layout()

    path = GRAPHS / filename

    plt.savefig(
        path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Graph saved:", path)


def plot_series(
    df,
    method,
    workers,
    metric,
    label
):

    selected = df[
        (df["implementation"] == method)
        & (df["workers"] == workers)
    ]

    selected = selected[
        np.isfinite(selected[metric])
        & (selected[metric] > 0)
    ]

    if selected.empty:
        return

    grouped = selected.groupby(
        "matrix_size"
    )[metric].median().sort_index()

    plt.plot(
        grouped.index,
        grouped.values,
        marker="o",
        markersize=4,
        linewidth=1.5,
        label=label
    )


def cpu_execution_graph(cpu):

    plt.figure()

    plot_series(
        cpu, "Sequential", 1,
        "execution_time_seconds",
        "Sequential"
    )

    plot_series(
        cpu, "OpenMP", 4,
        "execution_time_seconds",
        "OpenMP (4 Threads)"
    )

    plot_series(
        cpu, "MPI", 4,
        "execution_time_seconds",
        "MPI (4 Processes)"
    )

    plt.xlabel("Matrix Size (n)")
    plt.ylabel("Execution Time (seconds)")
    plt.title("CPU Execution Time Comparison")

    plt.xscale("log")
    plt.yscale("log")

    save_graph(
        "cpu_execution_time_comparison.png"
    )


def cuda_execution_graph(cuda):

    plt.figure()

    plot_series(
        cuda, "Sequential", 1,
        "execution_time_seconds",
        "Sequential (Colab CPU)"
    )

    plot_series(
        cuda, "CUDA", 256,
        "execution_time_seconds",
        "CUDA (256 Threads per Block)"
    )

    plt.xlabel("Matrix Size (n)")
    plt.ylabel("Execution Time (seconds)")
    plt.title("CUDA Execution Time Comparison")

    plt.xscale("log")
    plt.yscale("log")

    save_graph(
        "cuda_execution_time_comparison.png"
    )


def speedup_graph(cpu, cuda):

    plt.figure()

    plot_series(
        cpu, "OpenMP", 4,
        "speedup",
        "OpenMP (4 Threads)"
    )

    plot_series(
        cpu, "MPI", 4,
        "speedup",
        "MPI (4 Processes)"
    )

    plot_series(
        cuda, "CUDA", 256,
        "speedup",
        "CUDA"
    )

    plt.axhline(
        y=1,
        color="black",
        linestyle="--",
        label="Sequential Baseline"
    )

    plt.xlabel("Matrix Size (n)")
    plt.ylabel("Speedup")
    plt.title("Parallel Speedup Comparison")

    plt.xscale("log")
    plt.yscale("log")

    save_graph("speedup_comparison.png")


def scalability_graph(
    cpu,
    method,
    metric,
    filename
):

    selected = cpu[
        cpu["implementation"] == method
    ].copy()

    selected = selected[
        np.isfinite(selected[metric])
        & (selected[metric] > 0)
    ]

    if selected.empty:

        print("No valid data:", method, metric)
        return

    # Only use datasets with all four
    # worker configurations available.

    pivot = selected.pivot(
        index="dataset_id",
        columns="workers",
        values=metric
    )

    pivot = pivot.reindex(
        columns=[1, 2, 4, 8]
    ).dropna()

    if pivot.empty:

        print("No complete scalability data:", method)
        return

    plt.figure()

    summary = pivot.median(axis=0)

    plt.plot(
        summary.index,
        summary.values,
        marker="o",
        linewidth=2,
        label=f"{method} Median"
    )

    if metric == "speedup":

        plt.plot(
            [1, 2, 4, 8],
            [1, 2, 4, 8],
            linestyle="--",
            color="gray",
            label="Ideal Speedup"
        )

        plt.ylabel("Speedup")
        plt.title(f"{method} Scalability")

    else:

        plt.axhline(
            y=100,
            color="gray",
            linestyle="--",
            label="Ideal Efficiency"
        )

        plt.ylabel("Efficiency (%)")
        plt.title(f"{method} Efficiency")

    plt.xlabel(
        "Number of Threads"
        if method == "OpenMP"
        else "Number of Processes"
    )

    plt.xticks([1, 2, 4, 8])

    save_graph(filename)


def create_tables(cpu_raw, cuda_raw):

    cpu = successful_results(cpu_raw)
    cuda = successful_results(cuda_raw)

    cpu_table = cpu.pivot(
        index=[
            "dataset_id",
            "dataset_name",
            "matrix_size"
        ],
        columns=[
            "implementation",
            "workers"
        ],
        values="execution_time_seconds"
    )

    cpu_table.to_csv(
        TABLES / "cpu_execution_time_table.csv"
    )

    cuda_table = cuda.pivot(
        index=[
            "dataset_id",
            "dataset_name",
            "matrix_size"
        ],
        columns="implementation",
        values="execution_time_seconds"
    )

    cuda_table.to_csv(
        TABLES / "cuda_execution_time_table.csv"
    )

    cpu_speedup = cpu.pivot(
        index=[
            "dataset_id",
            "dataset_name",
            "matrix_size"
        ],
        columns=[
            "implementation",
            "workers"
        ],
        values="speedup"
    )

    cpu_speedup.to_csv(
        TABLES / "cpu_speedup_table.csv"
    )

    cuda[
        cuda["implementation"] == "CUDA"
    ][[
        "dataset_id",
        "dataset_name",
        "matrix_size",
        "execution_time_seconds",
        "speedup"
    ]].to_csv(
        TABLES / "cuda_speedup_table.csv",
        index=False
    )

    for name, raw in [
        ("cpu", cpu_raw),
        ("cuda", cuda_raw)
    ]:

        summary = raw.groupby([
            "implementation",
            "workers",
            "status"
        ]).size().reset_index(
            name="configurations"
        )

        summary.to_csv(
            TABLES / f"{name}_correctness_summary.csv",
            index=False
        )

    print("Tables saved:", TABLES)


def main():

    cpu_raw = load_results(ROOT / args.cpu)
    cuda_raw = load_results(ROOT / args.cuda)

    cpu = successful_results(cpu_raw)
    cuda = successful_results(cuda_raw)

    print("=" * 65)
    print("GAUSSIAN ELIMINATION RESULTS ANALYSIS")
    print("=" * 65)

    print("CPU configurations:", len(cpu_raw))
    print("CPU successful:", len(cpu))

    print("CUDA configurations:", len(cuda_raw))
    print("CUDA successful:", len(cuda))

    cpu_execution_graph(cpu)
    cuda_execution_graph(cuda)
    speedup_graph(cpu, cuda)

    scalability_graph(
        cpu,
        "OpenMP",
        "speedup",
        "openmp_scalability.png"
    )

    scalability_graph(
        cpu,
        "MPI",
        "speedup",
        "mpi_scalability.png"
    )

    scalability_graph(
        cpu,
        "OpenMP",
        "efficiency_percent",
        "openmp_efficiency.png"
    )

    scalability_graph(
        cpu,
        "MPI",
        "efficiency_percent",
        "mpi_efficiency.png"
    )

    create_tables(cpu_raw, cuda_raw)

    print("\n" + "=" * 65)
    print("RESULTS ANALYSIS COMPLETED")
    print("Graphs:", GRAPHS)
    print("Tables:", TABLES)
    print("=" * 65)


if __name__ == "__main__":
    main()

