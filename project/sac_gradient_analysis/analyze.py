"""Summarize unnormalized PQL actor-logit derivatives, retaining every decision and action."""

import argparse
import csv
import gzip
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt


def export_actions(directory, data, ranks, q_advantage):
    fields = ("seed", "tick", "slot", "action_id", "actor_rank", "logit", "probability", "q1",
              "q2", "minimum_q", "q_minus_policy_mean", "dL_dlogit")
    with gzip.open(directory / "actions.csv.gz", "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        for row, key in enumerate(data["keys"]):
            for action in range(ranks.shape[1]):
                writer.writerow((*key, action, ranks[row, action], data["logits"][row, action],
                                 data["probability"][row, action], data["q1"][row, action],
                                 data["q2"][row, action], data["minimum_q"][row, action],
                                 q_advantage[row, action], data["logit_gradient"][row, action]))


def distribution(values):
    absolute = np.abs(values)
    p10, median, p90 = np.quantile(absolute, [.1, .5, .9])
    return dict(mean_signed=values.mean(), median_signed=np.median(values),
                mean_abs=absolute.mean(), p10_abs=p10, median_abs=median, p90_abs=p90,
                max_abs=absolute.max(), negative_count=int((values < 0).sum()),
                zero_count=int((values == 0).sum()), positive_count=int((values > 0).sum()))


def summarize_groups(data, order):
    gradient = data["logit_gradient"]
    probability = data["probability"]
    summaries = []
    for group in ("action_id", "actor_rank"):
        ranked = group == "actor_rank"
        values = np.take_along_axis(gradient, order, axis=1) if ranked else gradient
        probs = np.take_along_axis(probability, order, axis=1) if ranked else probability
        for column in range(values.shape[1]):
            summaries.append(dict(group=group, index=column + int(ranked), decisions=len(values),
                                  mean_probability=probs[:, column].mean(),
                                  median_probability=np.median(probs[:, column]),
                                  **distribution(values[:, column])))
    return summaries


def plot_gradients(directory, summaries, epoch, decisions):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharex=True, layout="constrained")
    for ax, group, label in zip(axes, ("action_id", "actor_rank"), ("Raw action ID", "Actor rank (1 = highest)")):
        subset = [row for row in summaries if row["group"] == group]
        positions = [row["index"] for row in subset]
        ax.hlines(positions, [row["p10_abs"] for row in subset], [row["p90_abs"] for row in subset],
                  color="#56849a", linewidth=2.2, label="10th–90th percentile")
        ax.scatter([row["median_abs"] for row in subset], positions, color="#162e48", s=28,
                   clip_on=False, zorder=3, label="Median")
        ax.set(yticks=positions, ylabel=label, xlabel="Absolute per-decision gradient |∂L/∂z|")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.20)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2)
    title = f"PQL128 epoch {epoch:,}  ·  {decisions:,} decisions"
    largest_p90 = max(row["p90_abs"] for row in summaries)
    axes[0].set_xlim(0, 1.05 * largest_p90)
    axes[0].ticklabel_format(axis="x", style="sci", scilimits=(0, 0), useMathText=True)
    fig.suptitle(f"{title}\nAbsolute actor-logit gradients on a linear scale")
    fig.savefig(directory / "gradient_distributions_linear.png", dpi=160)

    axes[0].set_xscale("symlog", linthresh=1e-30)
    axes[0].set_xlim(0, 2 * largest_p90)
    axes[0].set_xticks([0, 1e-25, 1e-20, 1e-15, 1e-10, 1e-5, 1e-3])
    fig.suptitle(f"{title}\nAbsolute actor-logit gradients on a symmetric log scale")
    fig.savefig(directory / "gradient_distributions.png", dpi=160)
    plt.close(fig)


def plot_action_logits(directory, logits, epoch, policy_name="PQL128"):
    action_ids = np.arange(logits.shape[1])
    edges = np.arange(np.floor(logits.min()) - .5, np.ceil(logits.max()) + 1.5)
    counts = np.stack([np.histogram(logits[:, action], bins=edges)[0] for action in action_ids])
    np.testing.assert_array_equal(counts.sum(axis=1), np.full(len(action_ids), len(logits)))
    widths = .44 * counts / counts.max()
    median = np.median(logits, axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), sharex=True, layout="constrained")
    for ax in axes:
        ax.axhline(0, color="#88959d", linestyle="--", linewidth=.8)
        for action in action_ids:
            half_width = np.repeat(widths[action], 2)
            ax.fill_betweenx(np.repeat(edges, 2)[1:-1], action - half_width, action + half_width,
                             color="#357d88", linewidth=0)
        ax.vlines(action_ids, logits.min(axis=0), logits.max(axis=0), color="#357d88", alpha=.35, lw=.8)
        ax.scatter(action_ids, median, s=19, color="#182d46", zorder=3, label="Median")
        ax.set(xticks=action_ids, xlabel="Raw action ID", ylabel="Raw action-head logit")
        ax.grid(axis="y", alpha=.18)
    axes[0].set_title("Full observed range")
    axes[1].set_title("Detail · pooled 1st–99th percentiles")
    axes[1].set_ylim(*np.percentile(logits, [1, 99]))
    axes[0].legend(loc="lower right")
    fig.suptitle(f"{policy_name} epoch {epoch:,} · {len(logits):,} decisions per action\n"
                 "Width shows the number of decisions per one-logit bin")
    fig.savefig(directory / "logit_distributions_by_action.png", dpi=160)
    plt.close(fig)


def analyze(directory):
    with np.load(directory / "decision_gradients.npz") as archive:
        data = dict(archive)
    logits = data["logits"].astype(np.float64)
    q = data["minimum_q"].astype(np.float64)
    gradient = data["logit_gradient"].astype(np.float64)
    if logits.shape != (len(data["keys"]), 12) or gradient.shape != logits.shape:
        raise ValueError("Expected 12 measured logit derivatives per decision")
    np.testing.assert_array_equal(q, np.minimum(data["q1"], data["q2"]))
    assert len(np.unique(data["keys"], axis=0)) == len(logits)
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    probabilities = weights / weights.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(data["probability"], probabilities, atol=2e-7, rtol=1e-5)
    centered_q = q - (probabilities * q).sum(axis=1, keepdims=True)
    centered_logits = logits - (probabilities * logits).sum(axis=1, keepdims=True)
    analytic = probabilities * (float(data["alpha"]) * centered_logits - centered_q)
    # The measured backward uses FP32 loss arithmetic and returns a BF16 head gradient.
    np.testing.assert_allclose(gradient, analytic, rtol=.004, atol=1e-6)

    order = np.argsort(-logits, axis=1, kind="stable")
    ranks = np.argsort(order, axis=1) + 1
    export_actions(directory, data, ranks, centered_q)
    summaries = summarize_groups(data, order)
    with (directory / "gradient_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=summaries[0])
        writer.writeheader()
        writer.writerows(summaries)
    plot_gradients(directory, summaries, int(data["epoch"]), len(logits))
    plot_action_logits(directory, logits, int(data["epoch"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Directory containing decision_gradients.npz")
    analyze(parser.parse_args().directory)
