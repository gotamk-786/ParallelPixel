"""Plot runtime, speedup and parallel efficiency from benchmark summary CSV."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRICS = (
    ("median_sec", "runtime", "Median runtime (seconds)", None),
    ("speedup", "speedup", "Speedup (sequential / parallel)", 1),
    ("efficiency_percent", "efficiency", "Parallel efficiency (%)", 100),
)


def plot(summary, output):
    with summary.open(encoding="utf-8", newline="") as data:
        grouped = defaultdict(list)
        for row in csv.DictReader(data):
            grouped[(row["width"], row["height"], row["input"], row["filter"])].append(row)
    if not grouped:
        raise ValueError("Summary has no results")

    output.mkdir(parents=True, exist_ok=True)
    oversubscribed = any(row["oversubscribed"] == "True" for entries in grouped.values()
                         for row in entries)
    columns = min(3, len(grouped))
    rows = (len(grouped) + columns - 1) // columns
    for column, filename, label, reference in METRICS:
        figure, panels = plt.subplots(rows, columns, figsize=(5 * columns, 3.6 * rows),
                                     squeeze=False, sharey=False)
        for ax, ((width, height, dataset, name), configurations) in zip(panels.flat, grouped.items()):
            labels = ["Seq" if entry["mode"] == "sequential" else
                      f'{entry["ranks"]}×{entry["threads"]}' +
                      ("*" if entry["oversubscribed"] == "True" else "")
                      for entry in configurations]
            values = [float(entry[column]) for entry in configurations]
            colors = ["#657487" if entry["mode"] == "sequential" else "#18796d"
                      for entry in configurations]
            ax.bar(labels, values, color=colors)
            if reference is not None:
                ax.axhline(reference, color="#657487", linestyle="--", linewidth=1)
            ax.set_title(f"{name.capitalize()} · {width}×{height}\n{dataset}", fontsize=11)
            ax.set_xlabel("MPI ranks × OpenMP threads")
            ax.set_ylabel(label)
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=0.22)
        for ax in list(panels.flat)[len(grouped):]:
            ax.set_visible(False)
        figure.suptitle(f"{label} · In-memory processing", fontweight="bold")
        if oversubscribed:
            figure.text(0.01, 0.01, "* More workers than available logical CPUs", color="#49525c")
        figure.text(0.99, 0.01, f"Source: {summary.name}", ha="right", color="#49525c")
        figure.tight_layout(rect=(0, 0.045, 1, 0.94))
        figure.savefig(output / f"{filename}.png", dpi=150)
        plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=Path("results/summary.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    plot(args.summary, args.output)
