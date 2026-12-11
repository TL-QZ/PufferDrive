"""Plot raw action logits for the entropy sweep's critic-entropy-on final actors."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
import yaml

from analyze import plot_action_logits
from pufferlib.ocean.drive.drive import Drive
from pufferlib.pufferl_sac import DriveSAC
from project.sac_entropy_tuning.scripts.evaluate import ENTROPY_HORIZON_RECIPES, RUN_PATTERN


PROJECT = Path(__file__).resolve().parent
RUNS = PROJECT.parent / "sac_entropy_tuning/runs"
OUTPUT = PROJECT / "results/entropy_sweep_critic_entropy_on"
SEEDS = (50, 51, 52, 53)
AGENT_SLOTS = 256
FINAL_TICK = 96
SAMPLE_INTERVAL = 8


@torch.inference_mode()
def collect(run, config, output):
    trial = run / "trial_98"
    weights = torch.load(trial / "learner/final_model.pt", map_location="cpu", weights_only=True)
    with (trial / "metrics.jsonl").open() as stream:
        for line in stream:
            last_line = line
    metrics = json.loads(last_line)
    train = config["train"]
    if train["learn_alpha"]:
        target = 100 * train["target_entropy"] / math.log(12)
        entropy_label = f"{train['target_entropy_schedule']} {target:.0f}% · initial α {train['initial_alpha']}"
    else:
        entropy_label = f"fixed α {train['initial_alpha']}"
    label = (f"PQL{train['bptt_horizon']} · {entropy_label}"
             f" · {'standardized' if train['normalize_actor_q'] else 'raw'} Q")
    keys, batches = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        env = Drive(**dict(config["env"], num_agents=AGENT_SLOTS, seed=seed))
        try:
            if seed == SEEDS[0]:
                actor = DriveSAC(env, **config["policy"])
                actor.load_state_dict(weights)
                actor.cuda().eval()
            obs, _ = env.reset(seed=seed)
            for tick in range(FINAL_TICK + 1):
                inputs = torch.as_tensor(obs.copy(), device="cuda")
                with torch.autocast("cuda", dtype=getattr(torch, train["precision"]), enabled=train["amp"]):
                    logits = actor(inputs)
                probabilities = logits.float().log_softmax(-1).exp()
                actions = torch.multinomial(probabilities, 1).squeeze(-1)
                obs, *_ = env.step(actor.discrete_actions_to_continuous(actions).cpu().numpy())
                if tick % SAMPLE_INTERVAL == 0:
                    slots = np.flatnonzero(env.masks[:int(env.agent_offsets[-1])])
                    keys.extend((seed, tick, slot) for slot in slots)
                    batches.append(logits.float().cpu().numpy()[slots])
        finally:
            env.close()
    logits = np.concatenate(batches)
    if logits.shape != (len(keys), 12) or not np.isfinite(logits).all():
        raise ValueError(f"Invalid actor outputs for {run.name}: {logits.shape}")
    directory = output / run.name
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "decision_logits.npz", keys=keys, logits=logits,
                        epoch=metrics["epoch"], agent_steps=metrics["agent_steps"],
                        action_table_physical=actor.action_table_physical.cpu().numpy())
    plot_action_logits(directory, logits, metrics["epoch"], policy_name=f"{label} ·")
    print(f"{run.name}: {len(keys):,} decisions", flush=True)
    return (f"| {label} | {len(keys):,} | {np.median(np.ptp(logits, axis=1)):.2f} | "
            f"[Plot]({run.name}/logit_distributions_by_action.png) · [Raw logits]({run.name}/decision_logits.npz) |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entropy-horizon", action="store_true")
    args = parser.parse_args()
    output = OUTPUT.parent / "entropy_horizon" if args.entropy_horizon else OUTPUT
    expected = 8 if args.entropy_horizon else 7
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    rows = []
    for path in sorted(RUNS.glob("*/trial_98/learner/config.yaml")):
        recipe = RUN_PATTERN.fullmatch(path.parents[2].name)[1]
        if (recipe in ENTROPY_HORIZON_RECIPES) != args.entropy_horizon:
            continue
        config = yaml.safe_load(path.read_text())
        if config["train"]["critic_entropy_in_target"]:
            rows.append(collect(path.parents[2], config, output))
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} critic-entropy-on runs, found {len(rows)}")
    header = ["# Raw logits by action ID · critic entropy on", "",
              "Each final actor drives its own four short CARLA training-environment rollouts, seeds 50–53. "
              "Every eighth tick from 0 through 96 contributes one row per active agent decision. "
              "Each figure shows all 12 raw action IDs, full range on the left and pooled 1st–99th percentiles "
              "on the right. Width is proportional to counts in one-logit bins, dots mark medians, and the "
              "linear axes are fitted separately for each actor.", "",
              "| Policy | Decisions | Median within-decision max − min | Files |", "|---|---:|---:|---|"]
    (output / "README.md").write_text("\n".join(header + rows) + "\n")


if __name__ == "__main__":
    main()
