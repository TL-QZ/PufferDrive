"""Plot training collapse and the actor outputs on matched decisions."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

PROJECT = Path(__file__).resolve().parent
RESULTS = PROJECT / "results/collapsed_runs"
LOGS = {
    "PQL32": PROJECT.parent / "sac_gpu_4b_comparison/runs/pql32_2g_20261202T093121Z/trial_98/metrics.jsonl",
    "TES16": PROJECT.parent / "sac_multi_step_4b_round1/runs/tes16_4g_20261202T093121Z/trial_98/metrics.jsonl",
}
COLORS = {"PQL32": "#007c83", "TES16": "#8656a0", "PQL128": "#276798"}
WINDOW_EPOCHS = 15


def plot_training_entropy():
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.7), sharey=True, layout="constrained",
                             gridspec_kw={"width_ratios": [1.6, 1]})
    for (name, path), (overview, detail) in zip(LOGS.items(), axes):
        with path.open() as stream:
            rows = [row for row in map(json.loads, stream) if "losses/entropy" in row]
        epoch = np.array([row["epoch"] for row in rows])
        steps = np.array([row["agent_steps"] for row in rows]) / 1e9
        entropy = np.array([row["losses/entropy"] for row in rows])
        target = np.array([row["losses/target_entropy"] for row in rows])
        positive = np.flatnonzero(entropy > 0)
        if not len(positive) or positive[-1] == len(entropy) - 1:
            raise ValueError(f"No sustained zero-entropy tail in {path}")
        onset = positive[-1] + 1
        window = np.abs(epoch - epoch[onset]) <= WINDOW_EPOCHS
        for ax, x, indices in ((overview, steps, slice(None)), (detail, epoch, window)):
            ax.plot(x[indices], entropy[indices], lw=1.35, color=COLORS[name], label="Measured entropy")
            ax.plot(x[indices], target[indices], lw=1.2, linestyle="--", color="#6b7280", label="Target entropy")
            ax.axvline(x[onset], lw=1, ls=":", color="#565e68")
            ax.scatter(x[onset], 0, s=25, color=COLORS[name], zorder=3)
            ax.grid(axis="y", alpha=.2)
        overview.set(title=f"{name}  ·  full training log", ylabel="Actor entropy (nats)", xlim=(0, 4))
        detail.set_title(f"First sustained zero  ·  epoch {epoch[onset]:,} ({steps[onset]:.3f}B steps)")
    axes[0, 0].set_ylim(-.09, 2.55)
    axes[1, 0].set_xlabel("Agent steps (billions)")
    axes[1, 1].set_xlabel("Training epoch")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    fig.savefig(RESULTS / "entropy_over_training.png", dpi=170)
    plt.close(fig)


def plot_action_probabilities(directory=RESULTS, names=tuple(LOGS), stages=("Before collapse", "After collapse")):
    fig, axes = plt.subplots(len(names), 1, figsize=(10, 3.5 * len(names) + .5),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    with np.load(directory / "matched_logits.npz") as data:
        for name, ax in zip(names, axes[:, 0]):
            for stage, offset, color in (("earlier", -.19, "#91a2ad"), ("latest", .19, COLORS[name])):
                key = f"{name.lower()}_{stage}"
                logits = data[key]
                if logits.shape != (len(data["tick_slot"]), 12):
                    raise ValueError(f"Unmatched decisions or action count for {key}")
                weights = np.exp(logits - logits.max(axis=1, keepdims=True))
                probabilities = weights / weights.sum(axis=1, keepdims=True)
                checkpoint = Path(str(data[f"{key}_checkpoint"])).stem
                epoch = int(next(part for part in checkpoint.split("_") if part.isdigit()))
                label = f"{stages[0] if stage == 'earlier' else stages[1]}  ·  epoch {epoch:,}"
                ax.bar(np.arange(12) + offset, probabilities.mean(axis=0), width=.36,
                       color=color, label=label)
            ax.set(title=f"{name}  ·  {len(logits):,} matched decisions", ylabel="Mean action probability")
            ax.set_ylim(0, 1.06 if len(names) > 1 else ax.get_ylim()[1] * 1.1)
            ax.yaxis.set_major_formatter(PercentFormatter(1))
            ax.grid(axis="y", alpha=.18)
            ax.set_axisbelow(True)
            ax.legend(loc="upper left" if len(names) == 1 else "upper right", frameon=False)
    axes[-1, 0].set(xticks=np.arange(12), xlabel="Raw action ID")
    fig.savefig(directory / "action_probability_before_after.png", dpi=170)
    plt.close(fig)


def plot_raw_logits(directory=RESULTS, names=tuple(LOGS)):
    fig, axes = plt.subplots(len(names), 3, figsize=(14, 3.5 * len(names) + .5),
                             sharex=True, sharey="col", layout="constrained", squeeze=False)
    with np.load(directory / "matched_logits.npz") as data:
        for name, panels in zip(names, axes):
            prefix = name.lower()
            earlier = data[f"{prefix}_earlier"]
            latest = data[f"{prefix}_latest"]
            if earlier.shape != latest.shape or earlier.shape != (len(data["tick_slot"]), 12):
                raise ValueError(f"Expected paired 12-action logits for {name}")
            epochs = []
            for stage in ("earlier", "latest"):
                stem = Path(str(data[f"{prefix}_{stage}_checkpoint"])).stem
                epochs.append(int(next(part for part in stem.split("_") if part.isdigit())))
            titles = (f"Before · epoch {epochs[0]:,}", f"After · epoch {epochs[1]:,}", "Change · after minus before")
            action_ids = np.arange(earlier.shape[1])
            for ax, values, title in zip(panels, (earlier, latest, latest - earlier), titles):
                low, q1, median, q3, high = np.percentile(values, (5, 25, 50, 75, 95), axis=0)
                ax.axhline(0, color="#9ba5ad", linewidth=.8)
                ax.vlines(action_ids, low, high, colors=COLORS[name], linewidth=1.5, alpha=.55)
                ax.vlines(action_ids, q1, q3, colors=COLORS[name], linewidth=5)
                ax.scatter(action_ids, median, color="#162d3b", s=20, zorder=3)
                ax.set(title=f"{name}  ·  {title}", xticks=action_ids)
                ax.grid(axis="y", alpha=.18)
            panels[0].set_ylabel("Raw action-head logit")
            if len(names) == 1:
                low = min(ax.get_ylim()[0] for ax in panels[:2])
                high = max(ax.get_ylim()[1] for ax in panels[:2])
                for ax in panels[:2]:
                    ax.set_ylim(low, high)
        fig.suptitle(f"Action logits on {len(data['tick_slot']):,} matched decisions\n"
                     "Dot: median    ·    Thick band: middle 50%    ·    Thin line: 5th–95th percentiles")
    fig.supxlabel("Raw action ID")
    fig.savefig(directory / "action_logits_before_after.png", dpi=170)
    plt.close(fig)


def plot_pql_logit_range():
    with LOGS["PQL32"].open() as stream:
        rows = [row for row in map(json.loads, stream) if "diagnostics/policy/logit_range_mean" in row]
    epochs = np.array([row["epoch"] for row in rows])
    entropy = np.array([row["losses/entropy"] for row in rows])
    onset = epochs[np.flatnonzero(entropy > 0)[-1] + 1]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True, layout="constrained")
    for ax, mask, title in zip(axes, (np.ones(len(epochs), dtype=bool), abs(epochs - onset) <= WINDOW_EPOCHS),
                               ("Full training log", "Collapse window")):
        for stat, label, color in (("mean", "Mean across decisions", COLORS["PQL32"]),
                                   ("max", "Maximum across decisions", "#a45223")):
            series = np.array([row[f"diagnostics/policy/logit_range_{stat}"] for row in rows])
            ax.plot(epochs[mask], series[mask], color=color, label=label, lw=1.4)
        ax.axvline(onset, color="#414b53", ls=":", label=f"Entropy stays zero · epoch {onset}")
        ax.set(title=title, xlabel="Training epoch", yscale="log")
        ax.grid(axis="y", alpha=.2)
    axes[0].set_ylabel("Highest minus lowest logit (log scale)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    fig.suptitle("PQL32  ·  Logit range during training")
    fig.savefig(RESULTS / "pql32_logit_range_over_training.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pql128-matched", type=Path, help="Directory with paired PQL128 actor logits")
    args = parser.parse_args()
    if args.pql128_matched:
        plot_action_probabilities(args.pql128_matched, ("PQL128",), ("Earlier", "Later"))
        plot_raw_logits(args.pql128_matched, ("PQL128",))
    else:
        plot_training_entropy()
        plot_action_probabilities()
        plot_raw_logits()
        plot_pql_logit_range()
