"""Plot matched gaps, rank ranges, and the 12 raw scores for each saved decision."""

import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, StrMethodFormatter


ACTION_COUNT = 12
RANK_PAIRS = list(combinations(range(ACTION_COUNT), 2))
ACTION_COLORS = plt.get_cmap("tab20")(list(range(0, 20, 2)) + [1, 9])
TEAL = "#087b80"
NAVY = "#233b50"


def plot_rank_by_action_id(destination, epoch, values, metric):
    ordered = np.sort(values, axis=1)[:, ::-1]
    frequencies = np.empty((ACTION_COUNT, ACTION_COUNT))
    for rank in range(ACTION_COUNT):
        tied = values == ordered[:, rank, None]
        # Split the rank equally among tied actions so ID order cannot favor an action.
        frequencies[rank] = 100 * (tied / tied.sum(axis=1, keepdims=True)).mean(axis=0)

    fig, ax = plt.subplots(figsize=(10, 7), layout="constrained")
    image = ax.imshow(frequencies, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (rank, action_id), pct in np.ndenumerate(frequencies):
        if pct > 0:
            label = f"{pct:.1f}" if pct >= .1 else "<0.1"
            ax.text(action_id, rank, label, ha="center", va="center", fontsize=8,
                    color="white" if pct >= 58 else NAVY)
    ax.set_xticks(range(ACTION_COUNT))
    ax.set_yticks(range(ACTION_COUNT), range(1, ACTION_COUNT + 1))
    ax.set(xlabel="Raw action ID", ylabel=f"{metric} rank (1 = highest)",
           title=f"PQL128 epoch {epoch:,}  ·  {metric} rank by action ID\n"
                 f"Percentage of {len(values):,} decisions  ·  ties split equally")
    fig.colorbar(image, ax=ax, label="Decisions (%)")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def plot_rank_ranges(destination, epoch, panels, xlabel):
    fig, axes = plt.subplots(1, len(panels), figsize=(6.8 * len(panels), 5.6),
                             squeeze=False, sharey=True, layout="constrained")
    ranks = np.arange(1, ACTION_COUNT + 1)
    for ax, (title, values) in zip(axes.flat, panels):
        low, lower, median, upper, high = np.quantile(values, [0, .25, .5, .75, 1], axis=0)
        ax.hlines(ranks, low, high, color="#83949c", linewidth=1.4, label="Minimum–maximum")
        ax.hlines(ranks, lower, upper, color=TEAL, linewidth=6, label="Middle 50%")
        ax.scatter(median, ranks, s=24, color=NAVY, zorder=3, label="Median")
        ax.set(title=title, xlabel=xlabel, yticks=ranks)
        ax.grid(axis="x", alpha=.18)
    axes[0, 0].set(ylabel="Action rank (1 = highest)", ylim=(12.6, .4))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, fontsize=9)
    fig.suptitle(f"PQL128 epoch {epoch:,}  ·  {len(values):,} decisions per rank")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def plot_decisions(destination, epoch, raw, label, start_rank, window_size):
    count = len(raw)
    order = np.argsort(np.median(raw, axis=1), kind="stable")
    window = order[start_rank - 1:start_rank - 1 + window_size]
    fig, (overview, detail) = plt.subplots(1, 2, figsize=(13, 6.5), layout="constrained")
    for ax, indices, first, size, opacity in (
        (overview, order, 1, 1.0, .18), (detail, window, start_rank, 16, .82)
    ):
        y = np.arange(first, first + len(indices))
        values = raw[indices]
        if ax is detail:
            ax.hlines(y, values.min(1), values.max(1), linewidth=.6, color="#c6cbd0")
        for action in range(ACTION_COUNT):
            ax.scatter(values[:, action], y, color=ACTION_COLORS[action], s=size,
                       alpha=opacity, edgecolors="none", label=str(action))
        ax.set(xlabel=f"Raw {label}", ylim=(y[0] - .5, y[-1] + .5))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(axis="x", alpha=.18)
    overview.set(title=f"All {count:,} decisions", ylabel=f"Decision index sorted by median {label} (ascending)")
    detail.set(title=f"Rows {start_rank:,}–{start_rank + len(window) - 1:,}  ·  magnified",
               ylabel="Same sorted decision index")
    handles = [Line2D([], [], marker="o", linestyle="", color=c, label=str(i), markersize=5)
               for i, c in enumerate(ACTION_COLORS)]
    fig.legend(handles=handles, title="Discrete action ID", loc="outside lower center", ncols=12)
    fig.suptitle(f"PQL128 epoch {epoch:,}  ·  12 raw {label} values per decision")
    fig.savefig(destination, dpi=160)
    plt.close(fig)


def plot_gaps(destination, logits, q_values, alpha, epoch):
    # Nonuniform bins resolve gaps near zero while retaining observations at both extremes.
    q_extent = max(float(np.ptp(q_values, axis=1).max()), alpha)
    z_extent = max(float(np.ptp(logits, axis=1).max()), 1.)
    x_edges = alpha * np.sinh(np.linspace(-np.arcsinh(q_extent / alpha),
                                           np.arcsinh(q_extent / alpha), 202))
    y_edges = np.sinh(np.linspace(0, np.arcsinh(z_extent), 142))
    x_edges[[0, -1]] = [-q_extent, q_extent]
    y_edges[-1] = z_extent
    histograms = []
    for higher, lower in RANK_PAIRS:
        q_gap = q_values[:, higher] - q_values[:, lower]
        z_gap = logits[:, higher] - logits[:, lower]
        hist, _, _ = np.histogram2d(q_gap, z_gap, bins=(x_edges, y_edges))
        if hist.sum() != len(logits):
            raise ValueError(f"Missing observations for ranks {higher + 1}, {lower + 1}")
        histograms.append(hist)

    def density(ax, counts, scale):
        mesh = ax.pcolormesh(x_edges, y_edges, np.ma.masked_less(counts.T, 1),
                             cmap="viridis", norm=scale, rasterized=True)
        ax.set_xscale("symlog", linthresh=alpha)
        ax.set_yscale("symlog", linthresh=1.)
        ticks = [tick for tick in (-1, -.01, 0, .01, 1) if abs(tick) <= q_extent]
        ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        ax.axvline(0, color="#71717a", linewidth=.7, linestyle=":")
        end = min(q_extent, alpha * z_extent)
        x = np.linspace(0, end, 512)
        ax.plot(x, x / alpha, "--", color="#d85e22", linewidth=1.1)
        ax.set(xlim=(-q_extent, q_extent), ylim=(0, z_extent))
        return mesh

    total = np.sum(histograms, axis=0)
    fig, ax = plt.subplots(figsize=(8.5, 6), layout="constrained")
    mesh = density(ax, total, LogNorm(1, max(2, total.max())))
    ax.set(xlabel="Signed raw Q difference (higher actor rank − lower actor rank)",
           ylabel="Raw logit difference (higher actor rank − lower actor rank)",
           title=f"PQL128 epoch {epoch:,}  ·  All 66 rank pairs\n"
                 f"{len(logits):,} decisions  ·  {int(total.sum()):,} paired differences")
    ax.legend([ax.lines[-1]], ["Actor–critic agreement: Δlogit = ΔQ / α"], loc="upper left")
    fig.colorbar(mesh, ax=ax, label="Pairs per bin")
    fig.savefig(destination / "logit_vs_q_gap.png", dpi=160)
    plt.close(fig)

    per_pair_scale = LogNorm(1, max(2, max(hist.max() for hist in histograms)))
    with PdfPages(destination / "logit_vs_q_by_pair.pdf") as pdf:
        for first in range(0, len(RANK_PAIRS), 6):
            fig, axes = plt.subplots(2, 3, figsize=(12, 8), sharex=True, sharey=True,
                                     layout="constrained")
            for offset, ax in enumerate(axes.flat):
                higher, lower = RANK_PAIRS[first + offset]
                mesh = density(ax, histograms[first + offset], per_pair_scale)
                ax.set_title(f"Rank {higher + 1} vs. rank {lower + 1}")
            fig.supxlabel("Signed raw Q difference")
            fig.supylabel("Raw logit difference")
            fig.suptitle(f"PQL128 epoch {epoch:,}  ·  {len(logits):,} decisions per pair\n"
                         "Dashed line: Δlogit = ΔQ / α")
            fig.colorbar(mesh, ax=list(axes.flat), label="Decisions per bin", shrink=.85)
            pdf.savefig(fig, dpi=140)
            plt.close(fig)


def plot_snapshot(snapshot, window_start):
    with np.load(snapshot / "action_values.npz") as data:
        logits = data["logits"].astype(np.float64)
        q_values = data["minimum_q"].astype(np.float64)
        alpha, epoch = float(data["alpha"]), int(data["epoch"])
    if logits.ndim != 2 or logits.shape[1] != ACTION_COUNT or logits.shape != q_values.shape or not len(logits):
        raise ValueError(f"Expected aligned rows with 12 logits and 12 Q-values in {snapshot}")
    if not (np.isfinite(logits).all() and np.isfinite(q_values).all() and np.isfinite(alpha) and alpha > 0):
        raise ValueError(f"Nonfinite values or invalid temperature in {snapshot}")
    size = min(25, len(logits))
    start = window_start if window_start is not None else (len(logits) - size) // 2 + 1
    if not 1 <= start <= len(logits):
        raise ValueError(f"Decision window start must be between 1 and {len(logits)}")

    suffix = "" if window_start is None else f"_from_{start:05d}"
    plot_decisions(snapshot / f"decision_logits{suffix}.png", epoch, logits, "logit", start, size)
    plot_decisions(snapshot / f"decision_q{suffix}.png", epoch, q_values, "Q", start, size)
    if window_start is not None:
        return

    plot_rank_by_action_id(snapshot / "logit_rank_by_action_id.png", epoch, logits, "Actor logit")
    plot_rank_by_action_id(snapshot / "q_rank_by_action_id.png", epoch, q_values, "Critic Q")
    order = np.argsort(-logits, axis=1, kind="stable")
    ranked_logits = np.take_along_axis(logits, order, axis=1)
    matched_q = np.take_along_axis(q_values, order, axis=1)
    plot_rank_ranges(snapshot / "logit_range_by_rank.png", epoch,
                     [("Logits by actor rank", ranked_logits)], "Raw logit")
    plot_rank_ranges(snapshot / "q_range_by_rank.png", epoch,
                     [("Q-values by actor rank", matched_q),
                      ("Q-values by critic rank", np.sort(q_values, axis=1)[:, ::-1])],
                     "Raw Q-value")
    plot_gaps(snapshot, ranked_logits, matched_q, alpha, epoch)
    print(f"{snapshot.name}: {len(logits):,} decisions, {len(logits) * 66:,} paired differences")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+", type=Path)
    parser.add_argument("--window-start", type=int, help="Render just the two decision plots with a custom 1-based zoom start")
    args = parser.parse_args()
    for path in args.snapshots:
        plot_snapshot(path, args.window_start)
