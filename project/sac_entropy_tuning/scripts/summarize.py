"""Compile and independently verify the matched CARLA evaluations."""

import argparse
import csv
import json
import math
from pathlib import Path

import yaml

PROJECT = Path(__file__).resolve().parents[1]


def verify_episodes(directory, count):
    summary = json.loads((directory / "evaluation_summary.json").read_text())
    with (directory / "episode_metrics.csv").open() as stream:
        episodes = list(csv.DictReader(stream))
    keys = {(r["map_name"], r["scenario_id"], r["seed"]) for r in episodes}
    if (len(keys), len(episodes), summary["num_episodes"], summary["num_scenarios"]) != (count,) * 4:
        raise ValueError(f"Incomplete or duplicated scenarios in {directory}")
    distance = math.fsum(float(r["total_distance_travelled_sum"]) for r in episodes)
    infractions = math.fsum(float(r["total_infraction_count"]) for r in episodes)
    pooled = dict(total_distance_travelled=distance, total_infractions=infractions,
                  avg_distance_per_infraction=distance / max(infractions, 1))
    metrics = summary["metrics_mean"]
    for name, reported in metrics.items():
        if name in pooled:
            measured = pooled[name]
        else:
            measured = math.fsum(float(r[name]) for r in episodes) / count
        if not math.isclose(measured, reported, rel_tol=1e-8, abs_tol=1e-9):
            raise ValueError(f"{directory}: {name}: {measured} vs {reported}")
    return keys, metrics


def summarize(training_fast):
    output = PROJECT / "results" / ("training_carla_fast" if training_fast else "carla_1000")
    count, length = (250, 500) if training_fast else (1000, 6000)
    benchmark = "carla_fast" if training_fast else "carla"
    rows = []
    previous_keys = previous_protocol = None
    for run in sorted((PROJECT / "runs").iterdir()):
        learner = run / "trial_98/learner"
        job = output / run.name
        if training_fast:
            matches = list(job.glob("*_step_2000006400/evaluation_summary.json"))
        else:
            if (job / "exit_code").read_text().strip() != "0":
                raise ValueError(f"Evaluation failed: {run.name}")
            matches = list(job.glob("carla/*/evaluation_summary.json"))
        if len(matches) != 1:
            raise ValueError(f"Expected one complete evaluation for {run.name}, found {matches}")
        directory = matches[0].parent
        resolved = yaml.safe_load((directory / "resolved_benchmark.yaml").read_text())
        args = resolved["args"]
        env = args["env"]
        if not training_fast:
            checkpoint = learner / "final_model.pt"
            # The original benchmark records the absolute checkpoint path at evaluation time.
            old_checkpoint = PROJECT / "entropy_horizon" / checkpoint.relative_to(PROJECT)
            if not checkpoint.is_file() or Path(args["load_model_path"]).resolve() not in (checkpoint, old_checkpoint):
                raise ValueError(f"Wrong checkpoint: {run.name}")
        settings = (resolved["benchmark"]["name"], resolved["benchmark"]["num_scenarios"],
                    args["train"]["seed"], env["dt"], env["scenario_length"], env["min_goal_spacing"],
                    env["max_goal_spacing"], args["eval"]["action_selection"])
        if settings != (benchmark, count, 42, .1, length, 30, 30, "mean"):
            raise ValueError(f"Wrong protocol for {run.name}: {settings}")
        protocol = (env, args["vec"], args["policy"], args["train"]["precision"])
        keys, metrics = verify_episodes(directory, count)
        if rows and (keys != previous_keys or protocol != previous_protocol):
            raise ValueError(f"Scenario identities or settings differ for {run.name}")
        previous_keys, previous_protocol = keys, protocol
        train = yaml.safe_load((learner / "config.yaml").read_text())["train"]
        rows.append(dict(run=run.name, horizon=train["bptt_horizon"], critic_entropy=train["critic_entropy_in_target"],
                         actor_q="standardized" if train["normalize_actor_q"] else "raw",
                         alpha_mode="learned" if train["learn_alpha"] else "fixed",
                         initial_alpha=train["initial_alpha"],
                         entropy_schedule=train["target_entropy_schedule"] if train["learn_alpha"] else "unused",
                         initial_target_pct=round(100*train["target_entropy"]/math.log(12)) if train["learn_alpha"] else "",
                         episodes=count, source=str(directory.relative_to(PROJECT)), **metrics))
    if not rows:
        raise ValueError("No runs to summarize")
    rows.sort(key=lambda r: -r["puffer_score"])
    output.mkdir(parents=True, exist_ok=True)
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    title = "Final training CARLA-fast evaluations" if training_fast else f"Full CARLA evaluation of {len(rows)} final PQL checkpoints"
    report = [f"# {title}", "", f"Each final policy reached 2,000,006,400 training rows. "
              f"Evaluations used the same {count:,} map/scenario/seed combinations, seed 42, "
              f"{length:,} ticks at 0.1 s, 30 m goal spacing, and probability-weighted mean actions.",
              "", "Sorted by mean Puffer score. All reported metrics were verified against the episode CSVs. "
              "[All metrics and source directories](metrics.csv).", "",
              "| Rank | Horizon | Critic entropy | Actor Q | Entropy target | Initial α | Puffer score ↑ | Progress ratio ↑ | "
              "Goals reached ↑ | Making progress ↑ | DNF ↓ | Collision ↓ | At-fault collision ↓ | Off-road ↓ | "
              "Red-light ↓ | Total distance (km) ↑ | Distance/infraction (m) ↑ |",
              "|---:|---:|---|---|---|" + "---:|" * 12]
    original_report = output / "REPORT_20261206.md"
    if not training_fast:
        report.append("| [PPO 4B (baseline)](../../../sac_all_evaluations/RESULTS.md) | — | — | — | — | — | "
                      "0.18289 | 0.17282 | 16.366 | 25.92% | 4.98% | 2.82% | 1.82% | 3.46% | "
                      "11.57% | 51,845.3 | 5,809 |")
    if not training_fast and original_report.is_file():
        baseline = next(line for line in original_report.read_text().splitlines() if line.startswith("| PQL 4B (baseline) |"))
        report.append(baseline.replace("(baseline) |", "(baseline) | — |", 1))
    previous_score = None
    for position, r in enumerate(rows, 1):
        if r["puffer_score"] != previous_score:
            rank = position
            previous_score = r["puffer_score"]
        target = f"{r['initial_target_pct']}% {r['entropy_schedule']}" if r["alpha_mode"] == "learned" else "Fixed α"
        report.append(f"| {rank} | {r['horizon']} | {'On' if r['critic_entropy'] else 'Off'} | {r['actor_q']} | {target} | "
                      f"{r['initial_alpha']} | {r['puffer_score']:.6f} | {r['progress_ratio']:.4f} | "
                      f"{r['num_goals_reached']:.2f} | {r['making_progress_rate']:.2%} | {r['dnf_rate']:.2%} | "
                      f"{r['collision_rate']:.2%} | {r['at_fault_collision_rate']:.2%} | {r['offroad_rate']:.2%} | "
                      f"{r['red_light_violation_rate']:.2%} | {r['total_distance_travelled'] / 1000:,.1f} | "
                      f"{r['avg_distance_per_infraction']:,.0f} |")
    report.extend(["", "Goals reached is the mean per agent. Total distance sums all agents and scenarios."])
    if not training_fast and original_report.is_file():
        report.extend(["", "[Original 15-run report and hand-edited baseline comparisons](REPORT_20261206.md)."])
    (output / "REPORT.md").write_text("\n".join(report) + "\n")
    print(f"Verified {len(rows)} policies × {count} scenarios. Report: {output / 'REPORT.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-fast", action="store_true", help="Compile the saved final training evaluations")
    parser.add_argument("--entropy-horizon", action="store_true", help="Legacy invocation. Reports now include every run.")
    args = parser.parse_args()
    if args.entropy_horizon:
        print("The combined benchmark report includes the entropy and horizon runs.")
    summarize(args.training_fast)
