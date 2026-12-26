"""Vector reconstructions from the same releases, prefixes and host attempts."""

from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


BLUE, ORANGE, GRAY = "#005c77", "#a54c19", "#4c5660"


def save(fig, path):
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)


def benefits(records, excluded, path):
    fig = plt.figure(figsize=(5.4, 5.8), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=[0.64, 1, 1.1])
    ax = fig.add_subplot(gs[0, :])
    n = len(records)
    selected = [r for r in records if r["first"] is not None]
    k = len(selected)
    ax.barh([1], [excluded], color="#d6dade", edgecolor=GRAY)
    ax.barh([0], [k], color=BLUE)
    ax.barh([0], [n - k], left=[k], color="white", edgecolor=ORANGE, hatch="///")
    ax.text(excluded / 2, 1, f"{excluded} excluded at startup", va="center", ha="center")
    ax.text(k / 2, 0, f"{k} nonzero", va="center", ha="center", color="white")
    ax.text(n + 1, 0, f"{n - k} zero", va="center", color=ORANGE)
    ax.set(xlim=(0, n + 6), yticks=[1, 0], yticklabels=["Broad", "Conditional"], xticks=[])
    ax.spines["bottom"].set_visible(False)
    ax.set_title("(a) Startup and selection per 30 releases", loc="left")
    for j, (cost, title) in enumerate(
        [("gap", "(b) Spacing"), ("cmd", "(c) Weighted command")]
    ):
        ax = fig.add_subplot(gs[1, j])
        for key, tag, col, ls in [
            ("cert_", "Bound", GRAY, "--"),
            ("model_", "Model", BLUE, "-"),
        ]:
            x = np.sort([r[key + cost] * 1e6 for r in records])
            ax.step(
                np.r_[0, x],
                np.arange(n + 1) / n,
                where="post",
                ls=ls,
                color=col,
                lw=1.45,
                label=tag,
            )
        ax.set_title(title, loc="left")
        ax.set(xlabel=r"Gain ($10^{-6}$ m$^2$ s)", ylim=(-0.035, 1.05), yticks=[0, 0.5, 1])
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(alpha=0.13)
        if j == 0:
            ax.set_ylabel("Cumulative fraction")
        else:
            ax.legend(loc="lower right", frameon=False)
    ax = fig.add_subplot(gs[2, :])
    ax.axhline(0, color="#9da5a9", lw=0.65)
    ax.axvline(0, color="#9da5a9", lw=0.65)
    for group, c, m, txt in [
        (selected, BLUE, "o", "Nonzero plan"),
        ([r for r in records if r["first"] is None], ORANGE, "s", f"{n - k} zero fallbacks"),
    ]:
        ax.scatter(
            [r["delta_step"] * 1e3 for r in group],
            [r["delta_jerk"] for r in group],
            s=15 if m == "o" else 37,
            marker=m,
            edgecolor=c,
            facecolor=c if m == "o" else "none",
            label=txt,
        )
    ax.set_title("(d) Change in peaks, selected minus zero", loc="left")
    ax.set(xlabel=r"Peak command step ($10^{-3}$ m/s$^2$)", ylabel=r"Peak jerk (m/s$^3$)")
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    save(fig, path)


def stored_map(records, path):
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 4.05), layout="constrained")
    for i, setup in enumerate(("cold", "warm")):
        for j, load in enumerate(("quiet", "competitor")):
            ax = axes[i, j]
            for arm, col, ls in [("reference", "#23323b", "-"), ("ordered", "#086788", "--")]:
                ms = sorted(
                    (int(r["complete_ns"]) - int(r["start_ns"])) / 1e6
                    for r in records
                    if (r["thermal"], r["load"], r["arm"]) == (setup, load, arm)
                )
                ax.step(
                    ms,
                    np.arange(1, len(ms) + 1) / len(ms),
                    where="post",
                    color=col,
                    ls=ls,
                    label=arm.capitalize(),
                )
            ax.axvline(8, ls=":", color=ORANGE, lw=1)
            ax.axvline(10, ls="-", color=ORANGE, lw=0.8)
            ax.set(xscale="log", xlim=(1.4, 160), ylim=(-0.02, 1.05))
            ax.set_xticks([2, 5, 10, 30, 100], ["2", "5", "10", "30", "100"])
            ax.set_title(
                ("Cold", "Resident")[i] + " / " + ("quiet", "contended")[j], loc="left"
            )
            if not j:
                ax.set_ylabel("Fraction complete")
            if i:
                ax.set_xlabel("Elapsed time (ms)")
    axes[0, 0].legend(loc="upper left", fontsize=8, frameon=False)
    save(fig, path)


def complete(records, out):
    def values(code, mode):
        return [
            (int(r["return_ns"] or r["complete_ns"]) - int(r["start_ns"])) / 1e6
            for r in records
            if (r["path"], r["mode"]) == (code, mode)
        ]

    fig, ax = plt.subplots(figsize=(5.1, 2.45), layout="constrained")
    for y, setup, color, marker in [(1, "cold", "#23658E", "o"), (0, "warm", "#287C65", "^")]:
        x = sorted(values("E", setup))
        offsets = [y + 0.055 * ((i % 5) - 2) for i in range(len(x))]
        ax.scatter(
            x,
            offsets,
            s=16,
            facecolors="none",
            edgecolors=color,
            marker=marker,
            linewidths=0.65,
        )
        m = median(x)
        ax.scatter([m], [y + 0.19], marker="D", c=color, s=19)
        ax.annotate(
            f"{m:.2f} ms",
            (m, y + 0.19),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            color=color,
        )
    ax.axvline(10, color="#9C391C", linestyle="--", lw=1.1)
    ax.text(11, 1.30, "10 ms cutoff", color="#9C391C", va="center")
    ax.set(
        xscale="log",
        xlim=(8, 320),
        ylim=(-0.31, 1.55),
        xlabel="Host elapsed time (ms)",
        yticks=[0, 1],
        yticklabels=["Resident", "Cold"],
    )
    ax.grid(axis="x", alpha=0.4)
    save(fig, out / "figure4.svg")
    fig, ax = plt.subplots(figsize=(5.65, 3.55), layout="constrained")
    labels = []
    for code, title in zip(
        "ABCDE", ["Uncached", "Fixed columns", "Sparse final", "Point reset", "General reset"]
    ):
        for mode in ["cold"] if code == "A" else ["cold", "warm"]:
            x = values(code, mode)
            y = 8 - len(labels)
            labels.append(f"{code}  {title}, " + ("resident" if mode == "warm" else "cold"))
            ax.scatter(
                x,
                y + (np.arange(len(x)) % 7 - 3) * 0.037,
                s=8,
                color=BLUE if mode == "warm" else GRAY,
                alpha=0.53,
            )
            ax.plot(median(x), y, "D", ms=4.2, mec="black", mew=0.7, mfc="white")
    ax.axvline(10, color=ORANGE, ls="--", lw=1.25)
    ax.text(10.9, 8.4, "10 ms", color=ORANGE, fontsize=8.5)
    ax.set(
        xscale="log",
        xlim=(7, 7700),
        ylim=(-0.6, 8.9),
        xlabel="Complete host request (ms, logarithmic scale)",
    )
    ax.set_xticks([10, 100, 1000, 5000], ["10", "100", "1000", "5000"])
    ax.set_yticks(range(9), labels[::-1])
    ax.grid(axis="x", alpha=0.14)
    save(fig, out / "figureG1.svg")


def draw(out, fl, excluded, stored, paths):
    with plt.rc_context(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.3,
            "axes.titlesize": 10,
            "legend.fontsize": 8.4,
            "xtick.labelsize": 8.6,
            "ytick.labelsize": 8.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "svg.hashsalt": "platoon-verification",
        }
    ):
        benefits(fl, excluded, out / "figure2.svg")
        stored_map(stored, out / "figure3.svg")
        complete(paths, out)
