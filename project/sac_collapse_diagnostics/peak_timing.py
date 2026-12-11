"""Compare entropy peak timing with blockwise shifted Q-gap peaks in local PQL8 runs."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent / "results" / "pql8_peak_timing"
CADENCE = 89_600
START_STEP = 100_000_000
SURROGATES = 999
RUNS = [
    ("pql8_constant_80_a0p1", "80% target"),
    ("pql8_constant_75_a0p1_higher_lr", "75% target, higher learning rate"),
    ("pql8_constant_85_a0p1", "85% target"),
    ("pql8_constant_75_a0p1", "75% target"),
]


def load_series(name):
    paths = list(PROJECT.glob(f"*/runs/*/{name}/trial_98/metrics.jsonl"))
    paths.extend(PROJECT.glob(f"*/runs/{name}_20*/trial_98/metrics.jsonl"))
    path, = paths
    rows = []
    with path.open() as source:
        for line in source:
            row = json.loads(line)
            if "diagnostics/policy/q_action_gap_over_alpha_mean" in row:
                rows.append((row["agent_steps"], row["diagnostics/policy/q_action_gap_over_alpha_mean"],
                             row["losses/entropy"]))
    steps, gap, entropy = np.asarray(rows).T
    if 0 < steps[-1] - steps[-2] < CADENCE:
        steps, gap, entropy = steps[:-1], gap[:-1], entropy[:-1]
    assert np.all(np.diff(steps) == CADENCE)
    low = np.convolve((entropy <= 0.01).astype(int), np.ones(10, dtype=int), mode="valid")
    at = np.flatnonzero(low == 10)
    end = int(at[0]) if len(at) else len(steps)
    start = np.searchsorted(steps, START_STEP)
    return steps[start:end], gap[start:end], entropy[start:end], bool(len(at))


def peaks(values, smoothing):
    smooth = uniform_filter1d(values, size=smoothing, mode="nearest")
    prominence = np.diff(np.quantile(smooth, [0.25, 0.75])).item()
    points, _ = find_peaks(smooth, prominence=max(prominence, 1e-12), distance=2 * smoothing)
    return points


def block_scores(gap, entropy, steps, smoothing, bin_width, rng):
    radius = 6 * bin_width
    offsets = np.arange(-radius, radius + 1)
    margin = radius + smoothing
    centers = np.arange(margin, len(steps) - margin)
    gap_peaks = peaks(gap, smoothing)
    selected = gap_peaks[(gap_peaks >= centers[0]) & (gap_peaks <= centers[-1])]
    entropy_peaks = peaks(entropy, smoothing)
    peak_flags = np.zeros(len(steps), dtype=bool)
    peak_flags[entropy_peaks] = True
    neighbor_idx = centers[:, None] + offsets
    nearby_peaks = peak_flags[neighbor_idx]
    bins = list(range(-radius, 0, bin_width)) + list(range(1, radius + 1, bin_width))
    categories = [(offsets >= left) & (offsets < left + bin_width) for left in bins]
    categories.extend([(offsets >= 1) & (offsets <= radius // 2),
                       (offsets <= -1) & (offsets >= -radius // 2)])
    bin_hits = np.column_stack([nearby_peaks[:, mask].any(axis=1) for mask in categories])
    profiles = entropy[neighbor_idx]
    profiles -= profiles.mean(axis=1, keepdims=True)
    features = np.column_stack([bin_hits, profiles])
    # Each surrogate rotates all eligible Q event times together within this block.
    # Every resulting center has a full, unwrapped entropy window from the original trace.
    event_mask = np.isin(centers, selected)
    correlations = np.fft.irfft(
        np.fft.rfft(event_mask).conj()[:, None] * np.fft.rfft(features, axis=0),
        n=len(centers), axis=0,
    )
    assert np.allclose(correlations[0], features[event_mask].sum(axis=0), atol=1e-8)
    shifts = rng.integers(len(centers), size=SURROGATES)
    controls = correlations[shifts]
    return len(selected), features[event_mask].sum(axis=0), controls


def analyze(name, label, smoothing, bin_width, seed):
    steps, gap, entropy, collapsed = load_series(name)
    rng = np.random.default_rng(seed)
    block_size = 128 * bin_width
    radius = 6 * bin_width
    observed = np.zeros(14 + 2 * radius + 1)
    null = np.zeros((SURROGATES, len(observed)))
    count = 0
    for start in range(0, len(steps), block_size):
        stop = min(start + block_size, len(steps))
        if stop - start < block_size // 2:
            continue
        events, data, controls = block_scores(gap[start:stop], entropy[start:stop], steps[start:stop],
                                              smoothing, bin_width, rng)
        count += events
        observed += data
        null += controls
    observed /= count
    null /= count
    diff = observed[12] - observed[13]
    null_diff = null[:, 12] - null[:, 13]
    p_direction = (1 + (null_diff >= diff - 1e-12).sum()) / (SURROGATES + 1)
    p_after = (1 + (null[:, 12] >= observed[12] - 1e-12).sum()) / (SURROGATES + 1)
    null_bins = null[:, :12].mean(axis=0)
    delayed_bin = 6 + np.argmax(observed[6:12] - null_bins[6:])
    delayed_excess = observed[delayed_bin] - null_bins[delayed_bin]
    null_max_deviation = np.abs(null[:, :12] - null_bins).max(axis=1)
    p_delayed = (1 + (null_max_deviation >= delayed_excess - 1e-12).sum()) / (SURROGATES + 1)
    summary = dict(run=name, smoothing_records=smoothing, bin_width_records=bin_width,
                   after_window_steps=radius // 2 * CADENCE, collapsed=collapsed,
                   eligible_q_peaks=count, fraction_after=observed[12], fraction_before=observed[13],
                   null_after=null[:, 12].mean(), p_after=p_after, p_after_minus_before=p_direction,
                   delayed_bin_start_steps=((delayed_bin - 6) * bin_width + 1) * CADENCE,
                   delayed_bin_end_steps=(delayed_bin - 5) * bin_width * CADENCE,
                   delayed_fraction=observed[delayed_bin], delayed_null=null_bins[delayed_bin],
                   p_delayed_across_bins=p_delayed)
    return summary, label, observed, null


def plot(results, bin_width, profile=False):
    radius = 6 * bin_width
    if profile:
        x = np.arange(-radius, radius + 1) * CADENCE / 1e6
        columns = slice(14, None)
        scale = 1
    else:
        x = np.r_[np.arange(-radius, 0, bin_width), np.arange(1, radius + 1, bin_width)]
        x = (x + (bin_width - 1) / 2) * CADENCE / 1e6
        columns = slice(0, 12)
        scale = 100
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.65), sharex=True, sharey=True)
    plot_rows = []
    for ax, (row, label, observed, null) in zip(axes.flat, results, strict=True):
        actual = observed[columns] * scale
        controls = null[:, columns] * scale
        center = controls.mean(axis=0)
        error = np.quantile(np.max(abs(controls - center), axis=1), 0.95)
        lo, hi = center - error, center + error
        if not profile:
            lo, hi = lo.clip(0, 100), hi.clip(0, 100)
        ax.fill_between(x, lo, hi, color="#c5cbd2", alpha=0.65, label="95% time-shift envelope")
        ax.plot(x, center, color="#637482", linestyle="--", linewidth=1.2, label="Time-shift average")
        ax.axvline(0, color="#323b43", linestyle=":", linewidth=1)
        color = "#ad4f2b" if row["collapsed"] else "#186d76"
        ax.plot(x, actual, color=color, marker=None if profile else "o", markersize=3.8,
                linewidth=2, label="Observed")
        status = "eventually collapsed" if row["collapsed"] else "no collapse"
        ax.set_title(f"{label}  ·  {status}", loc="left", fontsize=11.2, fontweight="bold")
        ax.text(0.02, 0.97, f"{row['eligible_q_peaks']:,} Q-gap peaks", transform=ax.transAxes,
                va="top", fontsize=9)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.17)
        plot_rows.extend(dict(run=row["run"], lag_million_steps=t, observed=y, null_mean=m,
                              null_lower=l, null_upper=u) for t, y, m, l, u in zip(x, actual, center, lo, hi))
    fig.suptitle("Entropy around a Q-gap peak" if profile else "When do entropy peaks occur around a Q-gap peak?",
                 fontsize=17, fontweight="bold", y=0.99)
    fig.supxlabel("Million agent steps relative to a Q-gap peak   (positive = entropy follows)", y=0.079, fontsize=11)
    fig.supylabel("Entropy relative to the event-window mean (nats)" if profile else
                  "Q-gap peaks with an entropy peak in the lag bin (%)", x=0.017, fontsize=10.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.004))
    fig.tight_layout(rect=(0.035, 0.115, 1, 0.96), h_pad=1.65)
    stem = "entropy_profile" if profile else "peak_coincidence"
    fig.savefig(OUTPUT / f"{stem}.png", dpi=165, bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(plot_rows).to_csv(OUTPUT / f"{stem}.csv", index=False)


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    for smoothing, bin_width in [(5, 4), (1, 4), (51, 40)]:
        results = [analyze(name, label, smoothing, bin_width, 2301 + i)
                   for i, (name, label) in enumerate(RUNS)]
        summaries.extend(item[0] for item in results)
        if smoothing == 5:
            plot(results, bin_width)
            plot(results, bin_width, profile=True)
    table = pd.DataFrame(summaries)
    table.to_csv(OUTPUT / "peak_timing_summary.csv", index=False)
    print(table.to_string(index=False))
