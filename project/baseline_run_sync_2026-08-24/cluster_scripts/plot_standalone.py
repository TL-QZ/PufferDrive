#!/usr/bin/env python3
"""Universal standalone-evaluation plotter for the PufferDrive baseline experiments.

Same four figures, metric groups, units, and bar layout as the author's
project/metric_analysis/plot_finetune_comparison.py, extended to any number of
model families and any set of seeds, with run discovery instead of hand-typed paths.

Usage:
  python plot_standalone.py --seeds 0                      # one seed
  python plot_standalone.py --seeds 0 1 2                  # mean over seeds, min/max range bars
  python plot_standalone.py --seeds 0 --models carla_baseline sdc_finetune selfplay_1goal
  python plot_standalone.py --list                         # show what was found, no plots

One call writes everything to <out>/seed<...>/:
  infraction_metrics.png, goal_completion_metrics.png, motion_lane_comfort_metrics.png,
  puffer_score_metrics.png            (the author's four metric groups, all metrics)
  persistence_metrics.png             (persistence_rate_<k>_goals for k = 1..5, plus score)
  persistence_curve.png               (persistence versus goal threshold k, one line per model, one panel per benchmark)
  headline_puffer_score.png           (puffer score only)
  headline_summary.png                (goal completion, collision rate, off-road rate)
  standalone_table.tsv                (every plotted value)

  python plot_standalone.py --flops --seeds 0            # training compute per run (calflops + wandb), no plots
  python plot_standalone.py --table --seeds 0            # LaTeX table (+ PDF) of the Nov 2026 from-scratch runs, no plots
  python plot_standalone.py --poster --seeds 0 --models carla_short nuplan_selfplay_short nuplan_city_short \
      --benchmarks carla nuplan_single nuplan_multi nuplan_city   # poster_composite.pdf/.png only, sized for print

Only runs with final_model.pt and standalone eval/<benchmark>_final_model_mean_metrics/*/evaluation_summary.json
are used. The persistence_rate_<k>_goals metrics exist only in evaluations run after the metric was added to
drive.h/binding.c; older evaluations show n/a for them and are left out of persistence_curve.png. In-run evaluations are never read. Add a family by appending one line to FAMILIES.
"""
from __future__ import annotations

import argparse, glob, json, math, os, sys, tempfile
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "pufferdrive-matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path("/projects/csail/p01-crowd/simulators/PufferDrive/experiments/baseline_run_sync_2026-08-24")
DEFAULT_OUT = Path("/projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24/output/standalone_plots")
EXPECTED_SCENARIO_COUNT = 1_000
EVAL_SUFFIX = ""       # --suffix: evaluation name infix for families without their own (see FAMILIES)

BENCHMARKS = OrderedDict([("carla", "CARLA"), ("nuplan_single", "nuPlan single"), ("nuplan_multi", "nuPlan multi")])

# family key -> (legend label, glob under ROOT with {seed}, colour[, eval suffix]). Order here is plot order.
# The optional fourth element selects a differently named evaluation of the same run, e.g. "_10m" reads
# eval/<bench>_<checkpoint>_model_10m_mean_metrics (the 10 m goal-spacing benchmark copy) instead of the author's 30 m one.
FAMILIES = OrderedDict([
    ("carla_baseline",    ("CARLA baseline",                      "baseline_run_sync_*_seed{seed}",                           "#2a78d6")),
    ("sdc_finetune",      ("Replay SDC fine-tune",                "nuplan_sdc_finetune_dt03/*_seed{seed}",                    "#eb6834")),
    ("selfplay_finetune", ("Self-play fine-tune (CARLA init)",    "nuplan_selfplay_finetune_dt03/*_seed{seed}",      "#1baf7a")),
    ("selfplay_finetune_match", ("Self-play fine-tune, matched",      "nuplan_selfplay_finetune_match_dt03/*_seed{seed}",         "#6b4c9a")),
    ("selfplay_1goal",    ("Self-play from scratch, 1 goal",      "nuplan_selfplay_dt03/*_seed{seed}",                        "#eda100")),
    ("selfplay_3goal",    ("Self-play from scratch, 3 goals",     "nuplan_selfplay_3goal_dt03/*_seed{seed}",                  "#e87ba4")),
    ("selfplay_author",   ("Self-play from scratch, author config", "nuplan_selfplay_author_dt03/*_seed{seed}",               "#4a3aa7")),
    ("selfplay_3goal_short", ("Self-play from scratch, 3 goals, 4 to 7 m", "nuplan_selfplay_3goal_short_dt03/*_seed{seed}",      "#8c564b")),
    ("selfplay_3goal_short_10m", ("Self-play from scratch, 3 goals, 4 to 7 m, evaluated at 10 m goals", "nuplan_selfplay_3goal_short_dt03/*_seed{seed}", "#bcbd22", "_10m")),
    # Nov 2026 from-scratch runs: 3 goals, 4 to 10 m, finite regeneration, 10B steps, all evaluated at 10 m spacing.
    ("carla_short",           ("CARLA, 3 goals, 4 to 10 m",           "carla_short_dt03/*_seed{seed}",                            "#17becf")),
    ("nuplan_selfplay_short", ("nuPlan self-play, 3 goals, 4 to 10 m", "nuplan_selfplay_short_dt03/*_seed{seed}",                  "#d62728")),
    ("nuplan_city_short",     ("nuPlan City, 3 goals, 4 to 10 m",     "nuplan_city_short_dt03/*_seed{seed}",                      "#2ca02c")),
])


def family_fields(fam):
    """-> (label, pattern, colour, eval_suffix); the suffix falls back to the global --suffix."""
    entry = FAMILIES[fam]
    suffix = entry[3] if len(entry) > 3 else EVAL_SUFFIX
    return entry[0], entry[1], entry[2], suffix

METRIC_GROUPS = OrderedDict([
    ("infraction_metrics", ["offroad_rate", "collision_rate", "at_fault_collision_rate", "red_light_violation_rate",
                            "infractions_per_scenario", "avg_distance_per_infraction"]),
    ("goal_completion_metrics", ["num_goals_reached", "score", "dnf_rate", "n"]),
    ("motion_lane_comfort_metrics", ["avg_speed_per_agent", "velocity_progress_sum", "lane_center_rate", "comfort_violation_count"]),
    ("puffer_score_metrics", ["progress_ratio", "making_progress_rate", "driving_direction_score", "speed_limit_compliance",
                              "multi_lane_time", "multi_lane_score", "comfort_score", "puffer_score"]),
    ("persistence_metrics", ["persistence_rate_1_goals", "persistence_rate_2_goals", "persistence_rate_3_goals",
                             "persistence_rate_4_goals", "persistence_rate_5_goals", "score"]),
])
# Persistence at a fixed goal threshold k: fraction of agents with at least k goals reached and never stopped.
# Independent of each model's training num_goals, unlike score (which needs the model's own full goal set).
PERSISTENCE_GOAL_COUNTS = [1, 2, 3, 4, 5]
PERSISTENCE_METRICS = [f"persistence_rate_{k}_goals" for k in PERSISTENCE_GOAL_COUNTS]
# Metrics that older evaluations (before the persistence metric existed) do not have; plotted as missing, not an error.
OPTIONAL_METRICS = set(PERSISTENCE_METRICS)
GROUP_TITLES = {
    "infraction_metrics": "Infraction Metrics",
    "goal_completion_metrics": "Goal and Completion Metrics",
    "motion_lane_comfort_metrics": "Motion, Lane, and Comfort Metrics",
    "puffer_score_metrics": "Puffer-Score Metrics",
    "persistence_metrics": "Simulation Persistence at Fixed Goal Thresholds",
}
METRIC_UNITS = {
    "offroad_rate": "fraction of agents", "collision_rate": "fraction of agents",
    "at_fault_collision_rate": "fraction of agents", "red_light_violation_rate": "fraction of agents",
    "infractions_per_scenario": "affected-agent infractions per scenario", "avg_distance_per_infraction": "meters",
    "num_goals_reached": "goals per agent", "score": "fraction of agents", "dnf_rate": "fraction of agents",
    "n": "controlled agents per scenario", "avg_speed_per_agent": "m/s", "velocity_progress_sum": "normalized score",
    "lane_center_rate": "fraction of agent-timesteps", "comfort_violation_count": "violations per agent-step",
    "progress_ratio": "ratio", "making_progress_rate": "fraction of agents", "driving_direction_score": "score",
    "speed_limit_compliance": "score", "multi_lane_time": "seconds per agent", "multi_lane_score": "score",
    "comfort_score": "score (known broken metric)", "puffer_score": "score",
    "persistence_rate_1_goals": "fraction of agents", "persistence_rate_2_goals": "fraction of agents",
    "persistence_rate_3_goals": "fraction of agents", "persistence_rate_4_goals": "fraction of agents",
    "persistence_rate_5_goals": "fraction of agents",
}
ALL_METRICS = [m for ms in METRIC_GROUPS.values() for m in ms]
# Display titles for panels whose metric key should not be shown verbatim.
METRIC_TITLES = {"score": "Simulation Persistence Rate / Score (model's own goal count)"}
METRIC_TITLES.update({f"persistence_rate_{k}_goals": f"Persistence at >= {k} goal{'s' if k > 1 else ''}" for k in PERSISTENCE_GOAL_COUNTS})


def load_record(path: Path) -> dict[str, float]:
    with path.open(encoding="utf-8") as f:
        summary = json.load(f)
    n_scen, n_ep = summary.get("num_scenarios"), summary.get("num_episodes")
    if n_scen != EXPECTED_SCENARIO_COUNT or n_ep != EXPECTED_SCENARIO_COUNT:
        raise ValueError(f"expected {EXPECTED_SCENARIO_COUNT} scenarios/episodes, found {n_scen}/{n_ep}")
    mm = summary.get("metrics_mean")
    if not isinstance(mm, dict):
        raise ValueError("missing metrics_mean")
    rec = {}
    for m in ALL_METRICS:
        if m == "infractions_per_scenario":
            rec[m] = float(mm["total_infractions"]) / n_scen
        elif m in OPTIONAL_METRICS and m not in mm:
            rec[m] = math.nan
        else:
            v = mm[m]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"metric {m} not a finite number")
            rec[m] = float(v)
    return rec


CHECKPOINT = "final"   # "final" reads eval/<bench>_final_model..., "best" reads eval/<bench>_best_model...

def discover(seeds: list[int], families: list[str]):
    """-> {family: {seed: {benchmark: record}}}, and a list of (family, seed, benchmark, path) used."""
    found: dict[str, dict[int, dict[str, dict[str, float]]]] = {}
    used = []
    for fam in families:
        label, pattern, _, suffix = family_fields(fam)
        for seed in seeds:
            dirs = [Path(d) for d in glob.glob(str(ROOT / pattern.format(seed=seed))) if Path(d).is_dir()]
            dirs = [d for d in dirs if (d / "final_model.pt").is_file()]
            if not dirs:
                continue
            if len(dirs) > 1:
                print(f"[warn] {fam} seed {seed}: {len(dirs)} finished runs match, using newest", file=sys.stderr)
            run = sorted(dirs)[-1]
            per_bench = {}
            for bench in BENCHMARKS:
                paths = sorted(run.glob(f"eval/{bench}_{CHECKPOINT}_model{suffix}_mean_metrics/*/evaluation_summary.json"))
                if not paths:
                    continue
                if len(paths) > 1:
                    print(f"[warn] {fam} seed {seed} {bench}: {len(paths)} standalone summaries, using newest", file=sys.stderr)
                try:
                    per_bench[bench] = load_record(paths[-1])
                    used.append((fam, seed, bench, paths[-1]))
                except (ValueError, KeyError) as e:
                    print(f"[skip] {fam} seed {seed} {bench}: {paths[-1]}: {e}", file=sys.stderr)
            if len(per_bench) == len(BENCHMARKS):
                found.setdefault(fam, {})[seed] = per_bench
            elif per_bench:
                print(f"[skip] {fam} seed {seed}: only {sorted(per_bench)} evaluated, need all of {list(BENCHMARKS)}", file=sys.stderr)
    return found, used


def agg(found, fam, bench, metric):
    vals = [found[fam][s][bench][metric] for s in found[fam]]
    if any(math.isnan(v) for v in vals):
        return math.nan, 0.0, 0.0, vals
    mean = sum(vals) / len(vals)
    return mean, mean - min(vals), max(vals) - mean, vals


def fmt(value):
    return "n/a" if math.isnan(value) else f"{value:.3g}"


BAR_WIDTH = 0.24          # x units per bar
BAR_GAP = 0.04            # x units between bars of one benchmark group
GROUP_PAD = 0.6           # x units of empty space on each side of a benchmark group
GROUP_BAND_COLOURS = ("#f3f3f1", "#ffffff")  # alternating background bands, one per benchmark
INCHES_PER_BAR = 0.34     # panel width scales with the number of bars so labels never overlap


def group_span(n_families):
    return n_families * (BAR_WIDTH + BAR_GAP) - BAR_GAP + 2 * GROUP_PAD


def panel_width_inches(n_families, n_groups=None):
    if n_groups is None:
        n_groups = len(BENCHMARKS)
    return max(7.0, n_groups * n_families * INCHES_PER_BAR + 1.5)


def add_metric_bars(axis, found, families, metric, multi_seed):
    n = len(families)
    span = group_span(n)
    positions0 = [g * span + span / 2 for g in range(len(BENCHMARKS))]   # centre of each benchmark group
    width = BAR_WIDTH
    offsets = {fam: (i - (n - 1) / 2) * (width + BAR_GAP) for i, fam in enumerate(families)}
    # One shaded band per benchmark and a separator line between bands, so the groups read as separate boxes.
    for g in range(len(BENCHMARKS)):
        axis.axvspan(g * span, (g + 1) * span, color=GROUP_BAND_COLOURS[g % 2], zorder=0, linewidth=0)
        if g > 0:
            axis.axvline(g * span, color="#9a9a9a", linewidth=1.0, zorder=1)
    axis.set_xlim(0, len(BENCHMARKS) * span)
    maximum = 0.0
    for fam in families:
        label, _, colour, _ = family_fields(fam)
        means, lo, hi = [], [], []
        for bench in BENCHMARKS:
            m, l, h, _ = agg(found, fam, bench, metric)
            means.append(m); lo.append(l); hi.append(h)
        pos = [p + offsets[fam] for p in positions0]
        bars = axis.bar(pos, means, width=width, color=colour, edgecolor=colour, alpha=0.75,
                        yerr=[lo, hi] if multi_seed else None,
                        error_kw={"elinewidth": 1, "capsize": 2, "ecolor": "#52514e"})
        axis.bar_label(bars, labels=[fmt(v) for v in means], padding=3, fontsize=6.5, rotation=90)
        maximum = max([maximum] + [m + h for m, h in zip(means, hi) if not math.isnan(m)])
    axis.set_title(METRIC_TITLES.get(metric, metric), fontsize=11, pad=22 if metric == "comfort_score" else None)
    axis.set_ylabel(METRIC_UNITS[metric])
    axis.set_xticks(positions0, list(BENCHMARKS.values()), fontsize=10, fontweight="bold")
    axis.tick_params(axis="x", length=0)
    axis.grid(axis="y", alpha=0.25); axis.set_axisbelow(True)
    axis.set_ylim(0, maximum * 1.35 if maximum > 0 else 1.0)
    if metric == "comfort_score":
        axis.text(0.5, 1.01, "Known broken metric: currently always 1", transform=axis.transAxes,
                  ha="center", va="bottom", color="#B22222", fontsize=9)


def plot_group(found, families, group, metrics, out_dir, seeds, multi_seed):
    cols = 2
    rows = math.ceil(len(metrics) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * panel_width_inches(len(families)), 5.0 * rows), squeeze=False)
    for axis, metric in zip(axes.flat, metrics):
        add_metric_bars(axis, found, families, metric, multi_seed)
    for unused in list(axes.flat)[len(metrics):]:
        unused.set_visible(False)
    handles = [Patch(facecolor=FAMILIES[f][2], edgecolor=FAMILIES[f][2], alpha=0.75, label=FAMILIES[f][0]) for f in families]
    seed_txt = ", ".join(map(str, seeds))
    how = "mean over seeds, bars = min to max" if multi_seed else "single seed"
    fig.suptitle(f"Standalone evaluation: {GROUP_TITLES[group]} (seed {seed_txt}, {how})", fontsize=15, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.955), ncol=min(len(families), 4))
    legend.set_zorder(1000)
    path = out_dir / f"{group}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


HEADLINE_SUMMARY = ["score", "collision_rate", "offroad_rate"]
HEADLINE_TITLES = {"score": "Simulation Persistence Rate / Score (fraction of agents)", "collision_rate": "Collision rate (fraction of agents)",
                   "offroad_rate": "Off-road rate (fraction of agents)", "puffer_score": "Puffer score"}


def plot_headline(found, families, out_dir, seeds, multi_seed):
    seed_txt = ", ".join(map(str, seeds))
    how = "mean over seeds, bars = min to max" if multi_seed else "single seed"
    handles = [Patch(facecolor=FAMILIES[f][2], edgecolor=FAMILIES[f][2], alpha=0.75, label=FAMILIES[f][0]) for f in families]
    # 1. puffer score alone
    fig, ax = plt.subplots(1, 1, figsize=(panel_width_inches(len(families)), 5.2))
    add_metric_bars(ax, found, families, "puffer_score", multi_seed)
    ax.set_title(""); ax.set_ylabel("puffer score"); ax.set_ylim(0, 1.0)
    fig.suptitle(f"Puffer score, standalone evaluation of the final model (seed {seed_txt}, {how})", fontsize=12, y=0.99)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.93), ncol=min(len(families), 3), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    p = out_dir / "headline_puffer_score.png"; fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); print(f"Wrote {p}")
    # 2. three supporting metrics
    fig, axes = plt.subplots(1, len(HEADLINE_SUMMARY), figsize=(panel_width_inches(len(families)) * len(HEADLINE_SUMMARY), 5.0))
    for ax, metric in zip(axes, HEADLINE_SUMMARY):
        add_metric_bars(ax, found, families, metric, multi_seed)
        ax.set_title(HEADLINE_TITLES[metric], fontsize=11); ax.set_ylabel("")
    fig.suptitle(f"Simulation persistence and infractions, standalone (seed {seed_txt}, {how})", fontsize=12, y=0.99)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=min(len(families), 3), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    p = out_dir / "headline_summary.png"; fig.savefig(p, dpi=200, bbox_inches="tight"); plt.close(fig); print(f"Wrote {p}")


COMPARE_METRICS = ["puffer_score", "score", "persistence_rate_3_goals", "dnf_rate", "collision_rate"]
COMPARE_TITLES = {"puffer_score": "Puffer score", "score": "Simulation Persistence Rate / Score (own goal count)",
                  "persistence_rate_3_goals": "Persistence at >= 3 goals",
                  "dnf_rate": "dnf rate", "collision_rate": "Collision rate"}


def plot_best_vs_final(found_final, found_best, families, out_dir, seeds, multi_seed):
    """One row per metric, one panel per benchmark; for each model a final bar (muted) next to a best bar (full)."""
    families = [f for f in families if f in found_final and f in found_best]
    if not families:
        print("[skip] best_vs_final: no family has both final and best evaluations", file=sys.stderr)
        return
    rows, cols = len(COMPARE_METRICS), len(BENCHMARKS)
    panel_w = max(4.8, 0.9 * len(families) + 1.0)
    fig, axes = plt.subplots(rows, cols, figsize=(panel_w * cols, 3.8 * rows), squeeze=False)
    width = 0.38
    for row, metric in enumerate(COMPARE_METRICS):
        for col, bench in enumerate(BENCHMARKS):
            axis = axes[row][col]
            for index, fam in enumerate(families):
                label, _, colour, _ = family_fields(fam)
                final_mean = agg(found_final, fam, bench, metric)[0]
                best_mean = agg(found_best, fam, bench, metric)[0]
                final_bar = axis.bar(index - width / 2, final_mean, width=width, color=colour, alpha=0.35, edgecolor=colour)
                best_bar = axis.bar(index + width / 2, best_mean, width=width, color=colour, alpha=0.9, edgecolor=colour)
                axis.bar_label(final_bar, labels=[fmt(final_mean)], padding=2, fontsize=6.5, rotation=90)
                axis.bar_label(best_bar, labels=[fmt(best_mean)], padding=2, fontsize=6.5, rotation=90)
            axis.set_xticks(range(len(families)), [FAMILIES[f][0] for f in families], rotation=30, ha="right", fontsize=7)
            axis.set_title(f"{COMPARE_TITLES[metric]}, {BENCHMARKS[bench]}", fontsize=10)
            axis.set_ylabel(METRIC_UNITS[metric], fontsize=8)
            axis.grid(axis="y", alpha=0.25); axis.set_axisbelow(True)
            tops = [v for f in families for v in (agg(found_final, f, bench, metric)[0], agg(found_best, f, bench, metric)[0])
                    if not math.isnan(v)]
            top = max(tops) if tops else 0.0
            axis.set_ylim(0, top * 1.4 if top > 0 else 1.0)
    handles = [Patch(facecolor="#52514e", alpha=0.35, edgecolor="#52514e", label="final checkpoint"),
               Patch(facecolor="#52514e", alpha=0.9, edgecolor="#52514e", label="best checkpoint (highest training puffer score during the run)")]
    seed_txt = ", ".join(map(str, seeds))
    how = "mean over seeds" if multi_seed else "single seed"
    fig.suptitle(f"Best versus final checkpoint, standalone evaluation (seed {seed_txt}, {how})", fontsize=13, y=0.995)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.965), ncol=2, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    path = out_dir / "best_vs_final.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")
    table = out_dir / "best_vs_final.tsv"
    with table.open("w") as handle:
        handle.write("model\tbenchmark\tmetric\tfinal\tbest\tdelta\n")
        for fam in families:
            for bench in BENCHMARKS:
                for metric in COMPARE_METRICS:
                    final_mean = agg(found_final, fam, bench, metric)[0]
                    best_mean = agg(found_best, fam, bench, metric)[0]
                    handle.write(f"{FAMILIES[fam][0]}\t{BENCHMARKS[bench]}\t{metric}\t{final_mean:.4f}\t{best_mean:.4f}\t{best_mean - final_mean:+.4f}\n")
    print(f"Wrote {table}")


def plot_persistence_curve(found, families, out_dir, seeds, multi_seed):
    """Persistence versus goal threshold k, one line per model, one panel per benchmark.
    Reads persistence_rate_<k>_goals; models whose evaluations predate the metric are skipped."""
    families = [f for f in families
                if all(not math.isnan(agg(found, f, b, m)[0]) for b in BENCHMARKS for m in PERSISTENCE_METRICS)]
    if not families:
        print("[skip] persistence_curve: no family has the persistence metrics in all benchmarks", file=sys.stderr)
        return
    fig, axes = plt.subplots(1, len(BENCHMARKS), figsize=(6.0 * len(BENCHMARKS), 5.2), squeeze=False)
    for axis, bench in zip(axes[0], BENCHMARKS):
        for fam in families:
            label, _, colour, _ = family_fields(fam)
            values = [agg(found, fam, bench, m)[0] for m in PERSISTENCE_METRICS]
            axis.plot(PERSISTENCE_GOAL_COUNTS, values, marker="o", color=colour, label=label, linewidth=1.8)
            for k, v in zip(PERSISTENCE_GOAL_COUNTS, values):
                axis.annotate(fmt(v), (k, v), textcoords="offset points", xytext=(0, 5), ha="center", fontsize=6.5, color=colour)
        axis.set_title(BENCHMARKS[bench], fontsize=11)
        axis.set_xlabel("goal threshold k (agents with at least k goals reached, never stopped)")
        axis.set_ylabel("fraction of agents")
        axis.set_xticks(PERSISTENCE_GOAL_COUNTS)
        axis.set_ylim(0, 1.0)
        axis.grid(alpha=0.25); axis.set_axisbelow(True)
    handles = [Patch(facecolor=FAMILIES[f][2], edgecolor=FAMILIES[f][2], label=FAMILIES[f][0]) for f in families]
    seed_txt = ", ".join(map(str, seeds))
    how = "mean over seeds" if multi_seed else "single seed"
    checkpoint_txt = "best checkpoint" if CHECKPOINT == "best" else "final checkpoint"
    fig.suptitle(f"Simulation persistence versus goal threshold, standalone evaluation ({checkpoint_txt}, seed {seed_txt}, {how})",
                 fontsize=12, y=0.99)
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.92), ncol=min(len(families), 3), fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    path = out_dir / "persistence_curve.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {path}")


def write_table(found, families, out_dir, multi_seed):
    path = out_dir / "standalone_table.tsv"
    with path.open("w") as f:
        f.write("model\tbenchmark\tseeds\t" + "\t".join(ALL_METRICS) + "\n")
        for fam in families:
            for bench in BENCHMARKS:
                cells = []
                for metric in ALL_METRICS:
                    m, l, h, vals = agg(found, fam, bench, metric)
                    cells.append(f"{m:.3f} [{min(vals):.3f}, {max(vals):.3f}]" if multi_seed else f"{m:.3f}")
                f.write(f"{FAMILIES[fam][0]}\t{BENCHMARKS[bench]}\t{','.join(map(str, sorted(found[fam])))}\t" + "\t".join(cells) + "\n")
    print(f"Wrote {path}")


# ---------------------------------------------------------------------------------------------------------------
# --table: one LaTeX table (settings block + results block) for the Nov 2026 from-scratch runs.
# Settings come from the run's override config (dotted keys) on top of the base puffer_drive.yaml, GPU names and
# train hours from timing_seed<N>.txt written by pufferdrive_train_worker.sh, metrics from the standalone
# evaluation_summary.json files. Anything not on disk yet prints as "pending", so the table compiles before every
# run has finished. Training compute is left pending until --flops exists.
# ---------------------------------------------------------------------------------------------------------------
PROJECT_DIR = Path("/projects/csail/p01-crowd/simulators/PufferDrive/project/baseline_run_sync_2026-08-24")
BASE_CONFIG = Path("/projects/csail/p01-crowd/simulators/PufferDrive/pufferlib/config/puffer_drive.yaml")
PENDING = "pending"

TABLE_BENCHMARKS = OrderedDict([("carla", "CARLA"), ("nuplan_single", "nuPlan single"),
                                ("nuplan_multi", "nuPlan multi"), ("nuplan_city", "nuPlan City")])
# family -> (column label, training data description). Only families listed here appear in the table.
TABLE_FAMILIES = OrderedDict([
    ("carla_short",           ("CARLA",       "CARLA, 8 towns")),
    ("nuplan_selfplay_short", ("nuPlan Clips", "nuPlan, 169\\,715 clips")),
    ("nuplan_city_short",     ("nuPlan City", "nuPlan, 4 full maps")),
])
# metric key -> (column header, "max" or "min" is better or None for no bolding, scale, decimals).
# Raw values as in evaluation_summary.json, 3 decimals.
TABLE_METRICS = OrderedDict([
    ("puffer_score",             ("Puffer",      "max", 1.0, 3)),
    ("score",                    ("Score",       "max", 1.0, 3)),
    ("num_goals_reached",        ("Goals",       "max", 1.0, 3)),
    ("avg_speed_per_agent",      ("Speed [m/s]", None,  1.0, 3)),
    ("collision_rate",           ("Coll.",       "min", 1.0, 3)),
    ("offroad_rate",             ("Offroad",     "min", 1.0, 3)),
    ("red_light_violation_rate", ("Red light",   "min", 1.0, 3)),
    ("dnf_rate",                 ("DNF",         "min", 1.0, 3)),
])
GPU_SHORT_NAMES = {"NVIDIA L40S": "L40S", "NVIDIA RTX A5000": "RTX A5000"}


def flatten_config(mapping, prefix=""):
    """{'env': {'num_goals': 3}} -> {'env.num_goals': 3}; already-dotted keys pass through unchanged."""
    flat = {}
    for key, value in mapping.items():
        full = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten_config(value, full + "."))
        else:
            flat[full] = value
    return flat


def load_run_settings(family: str) -> dict:
    """Resolved env/train settings for a family: base puffer_drive.yaml overlaid with override_config/<family>.yaml."""
    import yaml
    settings = {}
    for path in (BASE_CONFIG, PROJECT_DIR / "override_config" / f"{family}.yaml"):
        if path.is_file():
            with path.open(encoding="utf-8") as handle:
                loaded = yaml.safe_load(handle) or {}
            settings.update(flatten_config(loaded))
        else:
            print(f"[warn] settings: {path} not found", file=sys.stderr)
    return settings


def parse_gpu_sample_end(csv_path: Path):
    """Last timestamp in a gpu_samples CSV (nvidia-smi 'YYYY/MM/DD HH:MM:SS.mmm'), as a unix time, or None."""
    from datetime import datetime
    last = None
    try:
        with csv_path.open(encoding="utf-8") as handle:
            for line in handle:
                if line.count(",") >= 6:
                    last = line.split(",")[0].strip()
    except OSError:
        return None
    if not last:
        return None
    try:
        return datetime.strptime(last, "%Y/%m/%d %H:%M:%S.%f").timestamp()
    except ValueError:
        return None


def load_timing(family: str, seed: int) -> dict:
    """GPU names and summed training hours from experiments/<family>_dt03/timing_seed<seed>.txt.
    A chunk runs from its train_chunk_start to the next train_chunk_requeue/train_end with the same job id. A chunk
    that was cancelled (no requeue line) is closed with the last timestamp of its gpu_samples CSV instead."""
    exp_dir = ROOT / f"{family}_dt03"
    timing_path = exp_dir / f"timing_seed{seed}.txt"
    result = {"gpus": [], "hours": None, "finished": False, "chunks": []}
    if not timing_path.is_file():
        return result
    # Lines are in time order. A requeued job keeps its SLURM id, so chunks are matched by order: each start is
    # closed by the next requeue/end line, and a start that is followed by another start (cancelled chunk) is closed
    # with the last gpu sample of that job id.
    chunks = []   # [job, start, end or None]
    with timing_path.open(encoding="utf-8") as handle:
        for raw in handle:
            fields = raw.rstrip("\n").split("\t")
            kind = fields[0]
            job = next((f.split("=", 1)[1] for f in fields if f.startswith("job=")), None)
            if kind == "gpu" and len(fields) >= 2:
                for name in fields[1].split(","):
                    short = GPU_SHORT_NAMES.get(name.strip(), name.strip())
                    if short and short != "unknown" and short not in result["gpus"]:
                        result["gpus"].append(short)
            elif kind == "train_chunk_start" and job:
                chunks.append([job, float(fields[1]), None])
            elif kind in ("train_chunk_requeue", "train_end") and job and chunks and chunks[-1][2] is None:
                chunks[-1][2] = float(fields[1])
                if kind == "train_end":
                    result["finished"] = True
    total = 0.0
    for job, start, end in chunks:
        if end is None:
            end = parse_gpu_sample_end(exp_dir / f"gpu_samples_seed{seed}_job{job}.csv")
            if end is None or end < start:
                print(f"[warn] timing {family}: job {job} chunk has no end line and no usable gpu samples, skipped", file=sys.stderr)
                continue
        total += (end - start) / 3600.0
        result["chunks"].append((job, round((end - start) / 3600.0, 2)))
    result["hours"] = total if chunks else None
    return result


def format_steps(value) -> str:
    try:
        steps = int(value)
    except (TypeError, ValueError):
        return PENDING
    if steps % 1_000_000_000 == 0:
        return f"{steps // 1_000_000_000}B"
    return f"{steps / 1e9:.1f}B"


def format_spacing(settings) -> str:
    low, high = settings.get("env.min_goal_spacing"), settings.get("env.max_goal_spacing")
    if low is None or high is None:
        return PENDING
    return f"{low:g} to {high:g}"


def settings_rows(families: list[str], seed: int, out_dir: Path) -> list[tuple[str, list[str]]]:
    """[(row label, [one cell per family])] for the settings block."""
    per_family = {fam: load_run_settings(fam) for fam in families}
    timing = {fam: load_timing(fam, seed) for fam in families}
    for fam in families:
        print(f"[settings] {fam}: " + ", ".join(f"{k}={per_family[fam].get(k)}" for k in
              ("env.simulation_mode", "env.num_goals", "env.min_goal_spacing", "env.max_goal_spacing",
               "env.goal_regen_mode", "train.total_timesteps")) +
              f", gpus={timing[fam]['gpus']}, hours={timing[fam]['hours']}, chunks={timing[fam]['chunks']}", file=sys.stderr)
    rows = [
        ("Training data",             [TABLE_FAMILIES[f][1] for f in families]),
        ("Scenario mode",             [str(per_family[f].get("env.simulation_mode", PENDING)) for f in families]),
        ("Goals per agent",           [str(per_family[f].get("env.num_goals", PENDING)) for f in families]),
        ("Goal spacing [m]",          [format_spacing(per_family[f]) for f in families]),
        ("Goal regeneration",         [str(per_family[f].get("env.goal_regen_mode", PENDING)) for f in families]),
        ("Training steps",            [format_steps(per_family[f].get("train.total_timesteps")) for f in families]),
        ("Seed",                      [str(seed) for f in families]),
        ("GPU",                       [" / ".join(f"2 x {g}" for g in timing[f]["gpus"]) or PENDING for f in families]),
        ("Train time [h]",            [f"{timing[f]['hours']:.1f}" if timing[f]["finished"] and timing[f]["hours"] else PENDING
                                       for f in families]),
        ("Training compute [EFLOPs]", [flops_cell(f, seed, out_dir, "total_eflops", "{:.2f}") for f in families]),
        ("Throughput [TFLOP/s]",      [flops_cell(f, seed, out_dir, "throughput_tflops_per_s", "{:.2f}") for f in families]),
    ]
    return rows


def flops_cell(family: str, seed: int, out_dir: Path, key: str, pattern: str) -> str:
    """One settings cell from the --flops summary JSON of a finished run, or pending."""
    path = out_dir / f"flops_{family}_seed{seed}.json"
    if not path.is_file():
        return PENDING
    with path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    if not summary.get("run_finished") or summary.get(key) is None:
        return PENDING
    return pattern.format(summary[key])


def format_cell(value, metric, bold):
    if value is None or math.isnan(value):
        return PENDING
    _, _, scale, decimals = TABLE_METRICS[metric]
    text = f"{value * scale:.{decimals}f}"
    return f"\\textbf{{{text}}}" if bold else text


def discover_for_table(families: list[str], seed: int, checkpoint: str) -> dict:
    """{family: {benchmark: {metric: value}}} through the same discover/load_record/agg path as the plots and
    standalone_table.tsv, with the four table benchmarks in place of the plot's three for the duration of the call."""
    global BENCHMARKS, CHECKPOINT
    saved_benchmarks, saved_checkpoint = BENCHMARKS, CHECKPOINT
    BENCHMARKS, CHECKPOINT = TABLE_BENCHMARKS, checkpoint
    try:
        found, used = discover([seed], families)
    finally:
        BENCHMARKS, CHECKPOINT = saved_benchmarks, saved_checkpoint
    for fam, used_seed, bench, path in used:
        print(f"[table] {fam} {checkpoint} {bench}: {path}", file=sys.stderr)
    return {fam: {bench: {metric: agg(found, fam, bench, metric)[0] for metric in TABLE_METRICS}
                  for bench in TABLE_BENCHMARKS} for fam in found}


def write_latex_table(families: list[str], seed: int, checkpoints: list[str], out_path: Path) -> str:
    metrics = {}
    for ckpt in checkpoints:
        found = discover_for_table(families, seed, ckpt)
        metrics[ckpt] = {fam: found.get(fam, {}) for fam in families}
    lines = []
    lines.append("% generated by plot_standalone.py --table. Complete document; the table alone is in the _body.tex file next to it.")
    lines.append("\\documentclass[10pt]{article}")
    lines.append("\\usepackage[margin=0.75in]{geometry}")
    lines.append("\\usepackage{booktabs}")
    lines.append("\\usepackage{multirow}")
    lines.append("\\pagestyle{empty}")
    lines.append("\\begin{document}")
    body_start = len(lines)
    lines.append("\\begin{table}[t]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append("\\setlength{\\tabcolsep}{4pt}")
    lines.append("\\caption{Three self-play policies trained from scratch with three goals spaced 4 to 10 m apart, "
                 "evaluated on four benchmarks at 10 m goal spacing. Values as reported by the evaluator (rates are fractions of agents, "
                 "speed is the mean agent speed). Bold marks the best policy per benchmark.}")
    lines.append("\\label{tab:short_policies}")
    # settings block
    lines.append("\\begin{tabular}{l" + "c" * len(families) + "}")
    lines.append("\\toprule")
    lines.append(" & " + " & ".join(TABLE_FAMILIES[f][0] for f in families) + " \\\\")
    lines.append("\\midrule")
    for label, cells in settings_rows(families, seed, out_path.parent):
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\vspace{6pt}")
    # results block
    show_checkpoint = len(checkpoints) > 1
    lines.append("\\begin{tabular}{ll" + ("c" if show_checkpoint else "") + "r" * len(TABLE_METRICS) + "}")
    lines.append("\\toprule")
    lines.append("Benchmark & Policy & " + ("Ckpt & " if show_checkpoint else "")
                 + " & ".join(TABLE_METRICS[m][0] for m in TABLE_METRICS) + " \\\\")
    lines.append("\\midrule")
    rows_per_bench = len(families) * len(checkpoints)
    for index, (bench, bench_label) in enumerate(TABLE_BENCHMARKS.items()):
        # best final value per metric within this benchmark, compared at the printed precision so that two policies
        # that round to the same number are both bolded
        best = {}
        for metric, (_, direction, scale, decimals) in TABLE_METRICS.items():
            if direction is None:
                continue
            values = [round(metrics["final"][f][bench][metric] * scale, decimals) for f in families
                      if "final" in metrics and bench in metrics["final"][f] and not math.isnan(metrics["final"][f][bench][metric])]
            if len(values) >= 2:
                best[metric] = max(values) if direction == "max" else min(values)
        if index > 0:
            lines.append("\\midrule")
        lines.append(f"\\multirow{{{rows_per_bench}}}{{*}}{{{bench_label}}}")
        for fam in families:
            for ckpt_index, ckpt in enumerate(checkpoints):
                if show_checkpoint:
                    policy_cell = f"\\multirow{{{len(checkpoints)}}}{{*}}{{{TABLE_FAMILIES[fam][0]}}}" if ckpt_index == 0 else ""
                else:
                    policy_cell = TABLE_FAMILIES[fam][0]
                record = metrics[ckpt][fam].get(bench)
                cells = []
                for metric in TABLE_METRICS:
                    value = record[metric] if record else None
                    bold = (ckpt == "final" and metric in best and value is not None and not math.isnan(value)
                            and round(value * TABLE_METRICS[metric][2], TABLE_METRICS[metric][3]) == best[metric])
                    cells.append(format_cell(value, metric, bold))
                lines.append(f" & {policy_cell} & " + (f"{ckpt} & " if show_checkpoint else "") + " & ".join(cells) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    body_end = len(lines)
    lines.append("\\end{document}")
    text = "\n".join(lines) + "\n"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    body_path = out_path.with_name(out_path.stem + "_body.tex")
    body_path.write_text("% table only, for \\input into a document that loads booktabs and multirow\n"
                         + "\n".join(lines[body_start:body_end]) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}", file=sys.stderr)
    print(f"Wrote {body_path}", file=sys.stderr)
    compile_table_pdf(out_path)
    return text


def compile_table_pdf(table_path: Path):
    """Run pdflatex on the complete document so <stem>.pdf sits beside it. Uses bare pdflatex if present, otherwise
    ELSA's texlive-run wrapper (Singularity image with /projects bound inside). Skipped with a warning if neither
    exists or the compile fails; .aux and .log are removed on success."""
    import shutil, subprocess
    if shutil.which("pdflatex"):
        pdflatex_command = [shutil.which("pdflatex")]
    elif shutil.which("texlive-run"):
        pdflatex_command = [shutil.which("texlive-run"), "pdflatex"]
    else:
        print("[warn] neither pdflatex nor texlive-run on PATH, no PDF written (module add texlive/default, then rerun)", file=sys.stderr)
        return
    run = subprocess.run(pdflatex_command + ["-interaction=nonstopmode", "-halt-on-error", table_path.name],
                         cwd=table_path.parent, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    pdf_path = table_path.with_suffix(".pdf")
    if run.returncode != 0 or not pdf_path.is_file():
        print(f"[warn] pdflatex failed (exit {run.returncode}); see {table_path.with_suffix('.log')}", file=sys.stderr)
        print(run.stdout[-2000:], file=sys.stderr)
        return
    for extension in (".aux", ".log"):
        table_path.with_suffix(extension).unlink(missing_ok=True)
    for line in run.stdout.splitlines():
        if line.startswith("Overfull"):
            print(f"[warn] {line}", file=sys.stderr)
    print(f"Wrote {pdf_path}", file=sys.stderr)


# ---------------------------------------------------------------------------------------------------------------
# --flops: post-hoc training compute per run, no change to the training code.
#   FLOPs per environment step = F_forward * (1 + update_epochs * (1 + backward_ratio) * (1 - masked) * kept)
#   F_forward       forward FLOPs of the policy per observation, counted by calflops on the uncompiled CPU policy
#   backward_ratio  backward / forward FLOPs of one training forward+backward, torch FlopCounterMode, measured once (constant)
#   update_epochs   from the resolved config
#   masked, kept    losses/masked_fraction and losses/kept_fraction per epoch from wandb (advantage filter)
# Validated against torch.profiler ground truth on carla_short: 311.5 vs 305.0 MFLOPs/step (epoch 2), 299.6 vs 297.0
# (epoch 4); the profiler JSON is in experiments/stale_experiments/flops_reference/.
# Run total = sum over epochs of steps_in_epoch * FLOPs_per_step. Wall time per epoch from wandb uptime; each epoch
# is assigned to the SLURM chunk (and so GPU type) whose time window contains its wandb timestamp.
# ---------------------------------------------------------------------------------------------------------------
FLOPS_HISTORY_KEYS = ["epoch", "agent_steps", "SPS", "uptime", "losses/kept_fraction", "losses/masked_fraction", "_timestamp"]
FLOPS_MEASURE_BATCH = 512
BACKWARD_TO_FORWARD_RATIO = 1.977   # FlopCounterMode, training forward+backward over forward, measured 2026-11-11
FLOPS_MEASURE_OVERRIDES = ["vec.backend=Serial", "vec.num_envs=1", "vec.batch_size=1", "vec.num_workers=1",
                           "wandb=False", "train.device=cpu", "train.compile=False"]


def measure_policy_flops(family: str) -> dict:
    """Forward FLOPs per sample by calflops for the policy built from this family's config, on CPU, uncompiled, same
    procedure as the hand-run measurement of 2026-11-11. The backward/forward ratio is the constant measured that day
    with torch FlopCounterMode on the training forward (BACKWARD_TO_FORWARD_RATIO); calflops agreed with
    FlopCounterMode on the forward to within 0.8 percent, so only calflops is run here."""
    import subprocess, torch, torch.nn as nn
    from calflops import calculate_flops
    from pufferlib import pufferl
    override_lines = subprocess.run([sys.executable, str(PROJECT_DIR / "yaml_overrides.py"),
                                     str(PROJECT_DIR / "override_config" / f"{family}.yaml")],
                                    check=True, stdout=subprocess.PIPE, text=True).stdout.splitlines()
    saved_argv = sys.argv
    sys.argv = ["pufferl"] + override_lines + FLOPS_MEASURE_OVERRIDES
    try:
        args = pufferl.load_config("puffer_drive")
        vecenv = pufferl.load_env("puffer_drive", args)
        policy = pufferl.load_policy(args, vecenv).to("cpu")
    finally:
        sys.argv = saved_argv
    update_epochs = int(args["train"]["update_epochs"])
    obs, _ = vecenv.reset(seed=0)
    obs = torch.as_tensor(obs)[:FLOPS_MEASURE_BATCH]
    batch = obs.shape[0]

    class ObservationOnly(nn.Module):
        def __init__(self, wrapped):
            super().__init__()
            self.wrapped = wrapped

        def forward(self, observations):
            forward_function = self.wrapped.forward_eval if hasattr(self.wrapped, "forward_eval") else self.wrapped
            try:
                return forward_function(observations, {})
            except TypeError:
                return forward_function(observations)

    policy.eval()
    calflops_total, _, params = calculate_flops(model=ObservationOnly(policy), args=[obs], print_results=False, output_as_string=False)
    forward_calflops = calflops_total / batch
    try:
        vecenv.close()
    except Exception:
        pass
    return {"family_measured": family, "batch": int(batch), "params": int(params),
            "forward_flops_per_sample_calflops": float(forward_calflops),
            "backward_to_forward": BACKWARD_TO_FORWARD_RATIO, "update_epochs": update_epochs}


FLOPS_HISTORY_SAMPLES = 4000   # one history() request; returns every row when this exceeds the run's row count


def fetch_wandb_history(family: str, run_name: str) -> list[dict]:
    """Logged rows of the run (wandb run id = run name) with the keys in FLOPS_HISTORY_KEYS, sorted by epoch.
    One history() request with FLOPS_HISTORY_SAMPLES samples: all rows when the run has fewer epochs than that,
    otherwise an even subsample. The FLOPs sum differences agent_steps between consecutive rows, and kept/masked
    fractions drift slowly, so a subsample changes the total by well under one percent."""
    import wandb
    settings = load_run_settings(family)
    project = settings.get("wandb_project", "pufferlib")
    api = wandb.Api()
    entity = settings.get("wandb_entity") or api.default_entity
    run = api.run(f"{entity}/{project}/{run_name}")
    rows = run.history(samples=FLOPS_HISTORY_SAMPLES, keys=FLOPS_HISTORY_KEYS, pandas=False)
    rows = [dict(r) for r in rows if r.get("epoch") is not None and r.get("agent_steps") is not None]
    rows.sort(key=lambda r: (r["epoch"], r["agent_steps"]))
    logged_epochs = run.summary.get("epoch")
    print(f"[flops] {family}: wandb {entity}/{project}/{run_name} state={run.state} rows={len(rows)} "
          f"last_epoch_in_summary={logged_epochs}", file=sys.stderr)
    return rows


def chunk_windows(family: str, seed: int) -> list[tuple[float, float, str, str]]:
    """[(start, end, job, gpu_name)] per SLURM chunk from the timing file, in time order; open chunks end at +inf."""
    exp_dir = ROOT / f"{family}_dt03"
    timing_path = exp_dir / f"timing_seed{seed}.txt"
    windows = []
    if not timing_path.is_file():
        return windows
    with timing_path.open(encoding="utf-8") as handle:
        for raw in handle:
            fields = raw.rstrip("\n").split("\t")
            job = next((f.split("=", 1)[1] for f in fields if f.startswith("job=")), None)
            if fields[0] == "train_chunk_start" and job:
                windows.append([float(fields[1]), math.inf, job, "unknown"])
            elif fields[0] == "gpu" and windows and len(fields) >= 2:
                first = fields[1].split(",")[0].strip()
                windows[-1][3] = GPU_SHORT_NAMES.get(first, first)
            elif fields[0] in ("train_chunk_requeue", "train_end") and windows and windows[-1][1] == math.inf:
                windows[-1][1] = float(fields[1])
    for index in range(len(windows) - 1):
        if windows[index][1] == math.inf:
            windows[index][1] = windows[index + 1][0]
    return [tuple(w) for w in windows]


def compute_flops_report(family: str, seed: int, measurement: dict, out_dir: Path) -> dict:
    """Per-epoch CSV and summary JSON for one run. Returns the summary."""
    dirs = sorted(Path(d) for d in glob.glob(str(ROOT / FAMILIES[family][1].format(seed=seed))) if Path(d).is_dir())
    if not dirs:
        print(f"[flops] {family}: no run directory for seed {seed}", file=sys.stderr)
        return {}
    run_dir = dirs[-1]
    rows = fetch_wandb_history(family, run_dir.name)
    if not rows:
        print(f"[flops] {family}: no wandb history rows", file=sys.stderr)
        return {}
    forward = measurement["forward_flops_per_sample_calflops"]
    ratio = measurement["backward_to_forward"]
    update_epochs = measurement["update_epochs"]
    windows = chunk_windows(family, seed)
    timing = load_timing(family, seed)
    settings = load_run_settings(family)
    csv_path = out_dir / f"flops_{family}_seed{seed}_epochs.csv"
    total_flops = 0.0
    total_steps = 0
    per_gpu = {}   # gpu name -> [flops, seconds, steps]
    previous_steps, previous_uptime = 0, 0.0
    with csv_path.open("w", encoding="utf-8") as csv:
        csv.write("epoch\tagent_steps\tsteps_in_epoch\tkept_fraction\tmasked_fraction\tflops_per_step\tflops_epoch\tepoch_seconds\tgflops_per_s\tSPS\tgpu\tjob\n")
        for row in rows:
            steps = int(row["agent_steps"])
            steps_in_epoch = steps - previous_steps
            previous_steps = steps
            kept = row.get("losses/kept_fraction")
            masked = row.get("losses/masked_fraction")
            if kept is None or masked is None or steps_in_epoch <= 0:
                continue
            flops_per_step = forward * (1 + update_epochs * (1 + ratio) * (1 - masked) * kept)
            flops_epoch = flops_per_step * steps_in_epoch
            uptime = row.get("uptime")
            seconds = (uptime - previous_uptime) if (uptime is not None and previous_uptime is not None and uptime > previous_uptime) else math.nan
            previous_uptime = uptime if uptime is not None else previous_uptime
            stamp = row.get("_timestamp")
            gpu, job = "unknown", ""
            if stamp is not None:
                for start, end, window_job, window_gpu in windows:
                    if start <= stamp <= end:
                        gpu, job = window_gpu, window_job
                        break
            total_flops += flops_epoch
            total_steps += steps_in_epoch
            bucket = per_gpu.setdefault(gpu, [0.0, 0.0, 0])
            bucket[0] += flops_epoch
            bucket[2] += steps_in_epoch
            if not math.isnan(seconds):
                bucket[1] += seconds
            gflops = flops_epoch / seconds / 1e9 if not math.isnan(seconds) and seconds > 0 else math.nan
            csv.write(f"{int(row['epoch'])}\t{steps}\t{steps_in_epoch}\t{kept:.4f}\t{masked:.4f}\t{flops_per_step:.0f}\t{flops_epoch:.6e}\t{seconds:.1f}\t{gflops:.1f}\t{row.get('SPS', math.nan):.0f}\t{gpu}\t{job}\n")
    configured = settings.get("train.total_timesteps")
    coverage = total_steps / configured if configured else None
    hours = timing["hours"]
    summary = {
        "family": family, "seed": seed, "run": run_dir.name, "run_finished": bool(timing["finished"]),
        "measurement": measurement,
        "epochs": len(rows), "agent_steps_logged": total_steps, "configured_total_timesteps": configured,
        "steps_coverage": coverage,
        "total_flops": total_flops, "total_pflops": total_flops / 1e15, "total_eflops": total_flops / 1e18,
        "mean_flops_per_step": total_flops / total_steps if total_steps else None,
        "train_hours": hours, "gpus": timing["gpus"], "chunks": timing["chunks"],
        "throughput_tflops_per_s": (total_flops / (hours * 3600) / 1e12) if hours else None,
        "per_gpu": {gpu: {"flops": v[0], "pflops": v[0] / 1e15, "seconds": v[1], "steps": v[2],
                          "tflops_per_s": (v[0] / v[1] / 1e12) if v[1] > 0 else None} for gpu, v in per_gpu.items()},
    }
    json_path = out_dir / f"flops_{family}_seed{seed}.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[flops] {family}: steps={total_steps:,} ({'%.2f' % coverage if coverage else '?'} of configured) "
          f"total={summary['total_pflops']:.2f} PFLOPs mean={summary['mean_flops_per_step'] / 1e6:.1f} MFLOPs/step "
          f"hours={hours} throughput={summary['throughput_tflops_per_s']} TFLOP/s finished={summary['run_finished']}", file=sys.stderr)
    for gpu, v in summary["per_gpu"].items():
        rate = f"{v['tflops_per_s']:.2f}" if v["tflops_per_s"] is not None else "?"
        print(f"[flops] {family}: {gpu}: {v['pflops']:.2f} PFLOPs over {v['seconds'] / 3600:.2f} h = {rate} TFLOP/s", file=sys.stderr)
    print(f"Wrote {csv_path}", file=sys.stderr)
    print(f"Wrote {json_path}", file=sys.stderr)
    return summary


def run_flops(families: list[str], seed: int, out_dir: Path, measure_family: str, remeasure: bool):
    out_dir.mkdir(parents=True, exist_ok=True)
    measurement_path = out_dir / "flops_policy_measurement.json"
    if measurement_path.is_file() and not remeasure:
        measurement = json.loads(measurement_path.read_text(encoding="utf-8"))
        print(f"[flops] using cached policy measurement {measurement_path}", file=sys.stderr)
    else:
        measurement = measure_policy_flops(measure_family)
        measurement_path.write_text(json.dumps(measurement, indent=2), encoding="utf-8")
        print(f"Wrote {measurement_path}", file=sys.stderr)
    print(f"[flops] forward={measurement['forward_flops_per_sample_calflops'] / 1e6:.2f} MFLOPs/sample (calflops), "
          f"backward/forward={measurement['backward_to_forward']:.3f} (constant), update_epochs={measurement['update_epochs']}", file=sys.stderr)
    for family in families:
        compute_flops_report(family, seed, measurement, out_dir)


# ---------------------------------------------------------------------------------------------------------------
# --poster: one composite figure for the capstone poster, several metric panels in one file.
# The bars are drawn by add_metric_bars, the same as every other figure; only the text is changed afterwards.
# The figure is made at its printed width (--poster-width, inches), so the font sizes in POSTER_FONT are the sizes
# on the printed poster. No figure title (the poster text carries it), short policy names in the legend
# (TABLE_FAMILIES), benchmark names on two lines so that they do not collide, PDF and PNG output.
# ---------------------------------------------------------------------------------------------------------------
POSTER_METRICS = list(TABLE_METRICS)   # the same eight metrics as the results table, in the table's column order
POSTER_TITLES = {
    "score": "Score", "puffer_score": "Puffer score", "num_goals_reached": "Goals reached",
    "avg_speed_per_agent": "Speed", "collision_rate": "Collision rate", "offroad_rate": "Off-road rate",
    "red_light_violation_rate": "Red light rate", "dnf_rate": "Did not finish rate",
}
POSTER_WIDTH_INCHES = 12.0     # printed width of the figure: the 25 percent column of the 54 in poster
POSTER_ROW_INCHES = 3.9        # printed height of one row of panels
POSTER_LEGEND_INCHES = 0.6     # strip at the top of the figure for the legend
POSTER_FONT = {"title": 20, "benchmark": 14, "axis": 13, "value": 11, "legend": 17}   # points on the printed poster
# Poster-only bar colours (TCNJ navy, gold, light blue). A family that is not listed keeps its FAMILIES colour, and
# every other figure of this script is unaffected.
POSTER_COLOURS = {"carla_short": "#0C2340", "nuplan_selfplay_short": "#C99700", "nuplan_city_short": "#9FB3D1"}
# Panels in one group get the same axis top (the largest of the group), so that their bar heights can be compared
# by eye. A metric that is in no group keeps the axis top add_metric_bars gave it.
POSTER_SHARED_AXIS_GROUPS = [["collision_rate", "offroad_rate"]]
# --poster-axis-top: every panel gets the same y axis, with its last tick at the given value (for example 1.0), so that
# bar heights can be compared across all panels. The axis itself runs a little further (POSTER_AXIS_HEADROOM), because
# the rotated value labels sit above the bars and need that room under the panel title.
POSTER_AXIS_HEADROOM = 1.4
POSTER_AXIS_TICK_INTERVALS = 5   # ticks at 0, 1/5, 2/5, ... of the axis top (0.0, 0.2, ..., 1.0 for a top of 1.0)


def poster_family_label(family):
    """Short policy name for the poster legend: the table's column label when the family has one."""
    if family in TABLE_FAMILIES:
        return f"{TABLE_FAMILIES[family][0]} policy"
    return FAMILIES[family][0]


def poster_value_text(metric, value):
    """Bar label with the same scale and decimals as the results table cell (TABLE_METRICS), so that the figure and
    the table print the same number; metrics that are not in the table keep the usual fmt()."""
    if math.isnan(value) or metric not in TABLE_METRICS:
        return fmt(value)
    _, _, scale, decimals = TABLE_METRICS[metric]
    return f"{value * scale:.{decimals}f}"


def poster_family_colour(family):
    return POSTER_COLOURS.get(family, FAMILIES[family][2])


def plot_poster_composite(found, families, metrics, cols, width_inches, out_dir, multi_seed, name, row_inches=POSTER_ROW_INCHES,
                          axis_top=None):
    from matplotlib.container import BarContainer
    rows = math.ceil(len(metrics) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(width_inches, row_inches * rows + POSTER_LEGEND_INCHES), squeeze=False)
    for axis, metric in zip(axes.flat, metrics):
        add_metric_bars(axis, found, families, metric, multi_seed)
        axis.set_title(POSTER_TITLES.get(metric, metric), fontsize=POSTER_FONT["title"], fontweight="bold")
        axis.set_ylabel(METRIC_UNITS[metric], fontsize=POSTER_FONT["axis"])
        axis.set_xticks(axis.get_xticks(), [label.replace(" ", "\n") for label in BENCHMARKS.values()],
                        fontsize=POSTER_FONT["benchmark"], fontweight="bold")
        axis.tick_params(axis="y", labelsize=POSTER_FONT["axis"])
        # add_metric_bars labels the bars family by family, benchmark by benchmark; rewrite them in the table format.
        values = [agg(found, family, bench, metric)[0] for family in families for bench in BENCHMARKS]
        for value_label, value in zip(axis.texts, values):
            value_label.set_text(poster_value_text(metric, value))
        for value_label in axis.texts:
            value_label.set_fontsize(POSTER_FONT["value"])
        # add_metric_bars draws one bar container per family, in family order; recolour them for the poster.
        bar_containers = [container for container in axis.containers if isinstance(container, BarContainer)]
        for container, family in zip(bar_containers, families):
            for bar in container:
                bar.set_facecolor(poster_family_colour(family))
                bar.set_edgecolor(poster_family_colour(family))
                bar.set_alpha(1.0)
    axis_of_metric = dict(zip(metrics, axes.flat))
    for group in POSTER_SHARED_AXIS_GROUPS:
        group_axes = [axis_of_metric[metric] for metric in group if metric in axis_of_metric]
        if len(group_axes) > 1:
            shared_top = max(axis.get_ylim()[1] for axis in group_axes)
            for axis in group_axes:
                axis.set_ylim(0, shared_top)
    if axis_top is not None:
        tick_values = [axis_top * interval / POSTER_AXIS_TICK_INTERVALS for interval in range(POSTER_AXIS_TICK_INTERVALS + 1)]
        for axis in axis_of_metric.values():
            axis.set_ylim(0, axis_top * POSTER_AXIS_HEADROOM)
            axis.set_yticks(tick_values)
    for unused in list(axes.flat)[len(metrics):]:
        unused.set_visible(False)
    handles = [Patch(facecolor=poster_family_colour(f), edgecolor=poster_family_colour(f), label=poster_family_label(f)) for f in families]
    fig.tight_layout(rect=(0, 0, 1, 1 - POSTER_LEGEND_INCHES / fig.get_figheight()))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=len(families),
               fontsize=POSTER_FONT["legend"], frameon=False)
    for extension in ("pdf", "png"):
        path = out_dir / f"{name}.{extension}"
        fig.savefig(path, dpi=200)
        print(f"Wrote {path}")
    plt.close(fig)


def main():
    global EVAL_SUFFIX, CHECKPOINT, BENCHMARKS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--models", nargs="+", default=list(FAMILIES), choices=list(FAMILIES))
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--benchmarks", nargs="+", choices=list(TABLE_BENCHMARKS), default=list(BENCHMARKS),
                    help="benchmark groups for the plots (default: carla nuplan_single nuplan_multi; add nuplan_city for the Nov 2026 runs)")
    ap.add_argument("--suffix", default="")
    ap.add_argument("--checkpoint", choices=["final", "best"], default="final",
                    help="which standalone evaluation to plot: final_model (default) or best_model")
    ap.add_argument("--compare-best", action="store_true",
                    help="write best_vs_final.png and .tsv (final and best evaluations side by side) and exit")
    ap.add_argument("--table", action="store_true",
                    help="write the LaTeX results table for the Nov 2026 from-scratch runs to --table-out, print it, and exit")
    ap.add_argument("--table-out", type=Path, default=None,
                    help="where the complete .tex goes (default <out>/seed<N>/results_table.tex; _body.tex and .pdf go next to it)")
    ap.add_argument("--table-checkpoints", nargs="+", choices=["final", "best"], default=["final"],
                    help="checkpoint rows per policy in the table (default: final only; add best for a second row per policy)")
    ap.add_argument("--flops", action="store_true",
                    help="measure the policy FLOPs, pull wandb history, write flops_<family>_seed<N>.json/.csv to <out>/seed<N>/, and exit")
    ap.add_argument("--flops-measure-family", default="carla_short",
                    help="family whose config builds the policy for the FLOPs measurement (same network for all three)")
    ap.add_argument("--flops-remeasure", action="store_true", help="ignore the cached flops_policy_measurement.json")
    ap.add_argument("--poster", action="store_true",
                    help="write only the poster composite (<out>/seed<N>/<name>.pdf and .png, sized for print) and exit")
    ap.add_argument("--poster-metrics", nargs="+", choices=ALL_METRICS, default=POSTER_METRICS,
                    help="one panel per metric, in this order (default: the eight metrics of the results table)")
    ap.add_argument("--poster-cols", type=int, default=2, help="panels per row in the poster composite (default 2)")
    ap.add_argument("--poster-width", type=float, default=POSTER_WIDTH_INCHES,
                    help="printed width of the poster composite in inches (default 12, the 25 percent column)")
    ap.add_argument("--poster-name", default="poster_composite", help="file name of the poster composite, without extension")
    ap.add_argument("--poster-row-height", type=float, default=POSTER_ROW_INCHES,
                    help="printed height of one row of panels in inches (default 3.9); raise or lower it to fit the poster column")
    ap.add_argument("--poster-axis-top", type=float, default=None,
                    help="give every panel of the poster composite the same y axis, with its last tick at this value "
                         "(for example 1.0); default: each panel keeps its own axis")
    args = ap.parse_args()

    EVAL_SUFFIX = args.suffix
    BENCHMARKS = OrderedDict((b, TABLE_BENCHMARKS[b]) for b in args.benchmarks)
    if args.table or args.flops:
        if len(args.seeds) != 1:
            raise SystemExit("--table and --flops take exactly one seed")
        seed = args.seeds[0]
        out_dir = args.out / f"seed{seed}"
        families = [f for f in TABLE_FAMILIES if f in args.models]
        if args.flops:
            run_flops(families, seed, out_dir, args.flops_measure_family, args.flops_remeasure)
            return
        table_out = args.table_out or out_dir / "results_table.tex"
        print(write_latex_table(families, seed, args.table_checkpoints, table_out), end="")
        return
    if args.compare_best:
        CHECKPOINT = "final"
        found_final, _ = discover(args.seeds, args.models)
        CHECKPOINT = "best"
        found_best, _ = discover(args.seeds, args.models)
        out_dir = args.out / ("seed" + "-".join(map(str, args.seeds)) + args.suffix)
        out_dir.mkdir(parents=True, exist_ok=True)
        plot_best_vs_final(found_final, found_best, args.models, out_dir, args.seeds, len(args.seeds) > 1)
        return
    CHECKPOINT = args.checkpoint
    found, used = discover(args.seeds, args.models)
    families = [f for f in args.models if f in found]
    for fam in args.models:
        if fam in found:
            print(f"{fam:20s} seeds {sorted(found[fam])}")
        else:
            print(f"{fam:20s} no finished run with all {len(BENCHMARKS)} standalone evaluations for seeds {args.seeds}")
    if args.list:
        for fam, seed, bench, p in used:
            print(f"  {fam} seed{seed} {bench}: {p}")
        return
    if not families:
        raise SystemExit("nothing to plot")

    out_dir = args.out / ("seed" + "-".join(map(str, args.seeds)) + args.suffix + ("_best" if CHECKPOINT == "best" else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    multi = len(args.seeds) > 1
    if args.poster:
        plot_poster_composite(found, families, args.poster_metrics, args.poster_cols, args.poster_width, out_dir, multi,
                              args.poster_name, args.poster_row_height, args.poster_axis_top)
        return
    for group, metrics in METRIC_GROUPS.items():
        plot_group(found, families, group, metrics, out_dir, args.seeds, multi)
    plot_headline(found, families, out_dir, args.seeds, multi)
    plot_persistence_curve(found, families, out_dir, args.seeds, multi)
    write_table(found, families, out_dir, multi)


if __name__ == "__main__":
    main()