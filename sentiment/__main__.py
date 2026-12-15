"""python -m sentiment  - download data, run every experiment, write results/"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

from . import data, experiments

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#84b9f3", "#257de0", "#0f4a96"])


def transfer_figure(table, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    values = table.to_numpy()
    ax.imshow(values, cmap=BLUES, vmin=0.15, vmax=0.85, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                    color="white" if values[i, j] > 0.5 else INK)
    ax.set_xticks(range(values.shape[1]), table.columns)
    ax.set_yticks(range(values.shape[0]), table.index)
    ax.set_xticks([x - 0.5 for x in range(1, values.shape[1])], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, values.shape[0])], minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="both", length=0, colors=MUTED)
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Tested on", color=MUTED)
    ax.set_ylabel("Trained on", color=MUTED)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def diacritics_figure(table, path):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 2.8), sharey=True)
    order = ["both", "stripped", "as written"]
    for ax, (language, part) in zip(axes, table.groupby("language", sort=False), strict=True):
        for offset, testing, color in [(0.13, "as written", BLUE), (-0.13, "stripped", ORANGE)]:
            p = part[part["test_text"] == testing].set_index("training_text").loc[order]
            y = [i + offset for i in range(3)]
            ax.hlines(y, p["f1_lo"], p["f1_hi"], color=color, lw=2)
            ax.plot(p["f1"], y, "o", ms=8, color=color, mec="white", label=f"Test text {testing}")
        ax.set_title(language, loc="left", fontsize=10)
        ax.set_yticks(range(3), [f"Trained on text\n{o}" if o != "both" else
                                 "Trained on\nboth versions" for o in order])
        ax.set_xlim(0.58, 0.84)  # same scale in both panels
        ax.set_xlabel("Weighted F1", color=MUTED)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c2c2c2")
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=2, labelcolor=MUTED,
               bbox_to_anchor=(0.5, 1.1))
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(prog="sentiment", description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.results.mkdir(exist_ok=True)
    corpus = data.load(args.data)
    for name in ("compare_models", "overlap_report", "transfer", "diacritics"):
        table = getattr(experiments, name)(corpus)
        table.round(4).to_csv(args.results / f"{name}.csv", index=name == "transfer")
        print(f"\n{name}\n{table.round(3).to_string()}", flush=True)
        if name == "transfer":
            transfer_figure(table, args.results / "transfer.png")
        if name == "diacritics":
            diacritics_figure(table, args.results / "diacritics.png")


if __name__ == "__main__":
    main()
