"""Render the benchmark figures from the recorded JSON reports."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


POLICIES = {
    "static_ann": ("Static AlexNet", "#667085", "^"),
    "full_depth": ("Full depth", "#304e6c", "o"),
    "global_thresholds": ("Shared thresholds", "#007b73", "s"),
    "client_thresholds": ("Client-specific", "#ac551e", "D"),
}
TITLES = {"central": "Central training", "federated": "Simulated FedAvg"}
INK = "#182737"
MUTED = "#4b6072"
GRID = "#dce5ec"
PANEL = "#f7fafc"


def style(axis):
    axis.set_facecolor(PANEL)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(GRID)
    axis.tick_params(color=GRID, labelcolor=MUTED, labelsize=9)
    axis.set_axisbelow(True)


def plot_tradeoff(reports, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.0), layout="constrained")
    fig.suptitle("Latency and crack recall", x=0.012, ha="left", fontsize=16,
                 fontweight="bold", color=INK)
    for (run, policies), axis in zip(reports.items(), axes):
        style(axis)
        axis.grid(color=GRID, linewidth=0.7)
        axis.set_title(TITLES[run], loc="left", color=INK, fontweight="bold")
        axis.set_xlabel("Mean inference time (ms per crop)", color=MUTED)
        axis.set_ylabel("Crack recall (%)", color=MUTED)
        same_model = [row for key, row in policies.items() if key != "static_ann"]
        axis.plot([row["mean_latency_ms"] for row in same_model],
                  [row["crack_recall"] * 100 for row in same_model],
                  linewidth=1, color="#9aabb8", zorder=1)
        for key, row in policies.items():
            label, color, marker = POLICIES[key]
            x, y = row["mean_latency_ms"], row["crack_recall"] * 100
            axis.scatter(x, y, s=57, color=color, marker=marker, zorder=2)
            shift = (8, 9)
            if key == "static_ann":
                shift = (-8, 10)
            elif key == "client_thresholds" or (run == "federated" and key == "global_thresholds"):
                shift = (8, -13)
            axis.annotate(label, (x, y), xytext=shift, textcoords="offset points",
                          ha="right" if key == "static_ann" else "left", fontsize=8.5, color=INK)
        xmax = max(row["mean_latency_ms"] for row in policies.values())
        recall = [row["crack_recall"] * 100 for row in policies.values()]
        axis.set_xlim(0, xmax * 1.27)
        axis.set_ylim(min(recall) - 1.4, max(recall) + 1.6)
    fig.savefig(output / "latency-recall.png", dpi=170, facecolor="white")
    plt.close(fig)


def plot_exits(reports, output):
    fig, axes = plt.subplots(2, 1, figsize=(9.4, 4.8), sharex=True, layout="constrained")
    fig.suptitle("Where test crops exited", x=0.012, ha="left", fontsize=16,
                 fontweight="bold", color=INK)
    colors = ("#137e76", "#496da0", "#d3dfe9")
    labels = ("First exit", "Second exit", "Final exit")
    for (run, policies), axis in zip(reports.items(), axes):
        style(axis)
        axis.spines["left"].set_visible(False)
        axis.set_title(TITLES[run], loc="left", color=INK, fontweight="bold")
        axis.grid(axis="x", color=GRID, linewidth=0.7)
        keys = [key for key in policies if key != "static_ann"]
        for y, key in enumerate(keys):
            row = policies[key]
            left = 0.0
            for count, color, label in zip(row["exit_counts"], colors, labels):
                share = count / row["crops"]
                axis.barh(y, share, left=left, color=color, height=0.59,
                          label=label if y == 0 else None)
                if share >= 0.065:
                    axis.text(left + share / 2, y, str(count), ha="center", va="center",
                              fontsize=9, color=INK if label == "Final exit" else "white")
                left += share
        axis.set_yticks(range(len(keys)), [POLICIES[key][0] for key in keys])
        axis.invert_yaxis()
    axes[-1].set_xlim(0, 1)
    axes[-1].xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axes[-1].set_xlabel("Share of test crops per policy", color=MUTED)
    axes[0].legend(ncols=3, loc="upper right", bbox_to_anchor=(1.0, 1.24),
                   frameon=False, labelcolor=INK, fontsize=9)
    fig.savefig(output / "exit-distribution.png", dpi=170, facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    reports = {}
    for name in TITLES:
        report = json.loads((args.results / f"{name}.json").read_text())
        reports[name] = {key: row["overall"] for key, row in report["results"].items()}
    output = args.results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plot_tradeoff(reports, output)
    plot_exits(reports, output)


if __name__ == "__main__":
    main()
