"""Calculate per-rank statistics, all paired log-odds gaps, and an annotated heatmap."""

import argparse
import csv
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import SymLogNorm


ACTION_COUNT = 12


def summarize(columns):
    summary = {}
    for name, values in columns.items():
        summary[f"{name}_mean"] = values.mean()
        quartiles = np.quantile(values, [0.25, 0.5, 0.75])
        for label, value in zip(("p25", "median", "p75"), quartiles):
            summary[f"{name}_{label}"] = value
    return summary


def write_csv(path, records):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def rank_profiles(logits, q_values):
    probabilities = np.exp(logits - logits[:, :1])
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    best_q = q_values.max(axis=1)
    records = []
    for rank in range(ACTION_COUNT):
        record = dict(actor_rank=rank + 1, rows=len(logits))
        record.update(summarize(dict(logit=logits[:, rank], minimum_q=q_values[:, rank],
                                     probability=probabilities[:, rank],
                                     gap_to_critic_best_raw=best_q - q_values[:, rank])))
        records.append(record)
    return records


def pairwise_gaps(logits, q_values, alpha):
    records = []
    for higher, lower in combinations(range(ACTION_COUNT), 2):
        logit_gap = logits[:, higher] - logits[:, lower]
        q_gap = q_values[:, higher] - q_values[:, lower]
        scaled_q_gap = q_gap / alpha
        residual = logit_gap - scaled_q_gap
        record = dict(higher_actor_rank=higher + 1, lower_actor_rank=lower + 1, rows=len(logits),
                      actor_tie_pct=100 * (logit_gap == 0).mean(),
                      critic_tie_pct=100 * (q_gap == 0).mean(),
                      strict_reversal_pct=100 * ((logit_gap > 0) & (q_gap < 0)).mean(),
                      positive_residual_pct=100 * (residual > 0).mean())
        record.update(summarize(dict(logit_gap=logit_gap, q_gap_raw=q_gap,
                                     q_gap_over_alpha=scaled_q_gap, log_odds_residual=residual)))
        records.append(record)
    return records


def plot_heatmap(path, pairs, epoch):
    heatmap = np.full((ACTION_COUNT, ACTION_COUNT), np.nan)
    for pair in pairs:
        higher = pair["higher_actor_rank"] - 1
        lower = pair["lower_actor_rank"] - 1
        heatmap[higher, lower] = pair["log_odds_residual_median"]
    limit = max(1.0, np.nanmax(np.abs(heatmap)))
    norm = SymLogNorm(linthresh=1, vmin=-limit, vmax=limit)
    fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
    image = ax.imshow(heatmap, cmap="RdBu_r", norm=norm)
    for higher, lower in combinations(range(ACTION_COUNT), 2):
        value = heatmap[higher, lower]
        color = "white" if abs(norm(value) - 0.5) > 0.30 else "black"
        ax.text(lower, higher, f"{value:.1f}", ha="center", va="center", fontsize=8, color=color)
    ranks = range(1, ACTION_COUNT + 1)
    ax.set_xticks(range(ACTION_COUNT), ranks)
    ax.set_yticks(range(ACTION_COUNT), ranks)
    ax.set_xlabel("Lower-ranked action (by actor logit)")
    ax.set_ylabel("Higher-ranked action (by actor logit)")
    ax.set_title(f"PQL128 epoch {epoch:,}  |  Median pairwise log-odds difference\n"
                 "Actor logit gap minus signed critic Q gap / α", pad=14)
    fig.colorbar(image, ax=ax, shrink=0.7, label="Log-odds difference (symmetric log scale)")
    fig.savefig(path, dpi=160)
    plt.close(fig)


def analyze(snapshot):
    with np.load(snapshot / "action_values.npz") as data:
        logits = data["logits"].astype(np.float64)
        q_values = data["minimum_q"].astype(np.float64)
        alpha, epoch = float(data["alpha"]), int(data["epoch"])
    if logits.ndim != 2 or logits.shape[1] != ACTION_COUNT or q_values.shape != logits.shape or not len(logits):
        raise ValueError(f"Expected aligned observations with {ACTION_COUNT} actions in {snapshot}")
    if not (np.isfinite(alpha) and alpha > 0 and np.isfinite(logits).all() and np.isfinite(q_values).all()):
        raise ValueError(f"Invalid alpha or action values in {snapshot}")
    # Stable ordering resolves equal actor logits by the original action index.
    order = np.argsort(-logits, axis=1, kind="stable")
    logits = np.take_along_axis(logits, order, axis=1)
    q_values = np.take_along_axis(q_values, order, axis=1)
    ranks = rank_profiles(logits, q_values)
    pairs = pairwise_gaps(logits, q_values, alpha)
    write_csv(snapshot / "rank_profiles.csv", ranks)
    write_csv(snapshot / "pairwise_gaps.csv", pairs)
    plot_heatmap(snapshot / "pairwise_gaps.png", pairs, epoch)
    print(f"{snapshot.name}: {len(logits):,} observations, {len(ranks)} ranks, {len(pairs)} pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshots", nargs="+", type=Path, help="Directories containing action_values.npz")
    for snapshot in parser.parse_args().snapshots:
        analyze(snapshot)
