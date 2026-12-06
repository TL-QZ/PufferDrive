"""Measure the final baseline PPO actor's raw logits on four short CARLA rollouts."""

from pathlib import Path

import numpy as np
import torch
import yaml

from analyze import plot_action_logits
from pufferlib.ocean.drive.drive import Drive
from pufferlib.ocean.torch import Drive as DrivePolicy
from pufferlib.pytorch import sample_logits


PROJECT = Path(__file__).resolve().parent
EPOCH = 245
CHECKPOINT = PROJECT / "checkpoints" / f"ppo_seed0_{EPOCH:06d}"
RESULTS = PROJECT / "results" / f"ppo_seed0_{EPOCH:06d}"
SEEDS = (50, 51, 52, 53)
AGENT_SLOTS = 256
FINAL_TICK = 96
SAMPLE_INTERVAL = 8


@torch.inference_mode()
def main():
    config = yaml.safe_load((CHECKPOINT / "config.yaml").read_text())
    weights = torch.load(CHECKPOINT / "final_model.pt", weights_only=True, map_location="cpu")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    precision = getattr(torch, config["train"]["precision"])
    keys, batches = [], []
    for seed in SEEDS:
        torch.manual_seed(seed)
        env = Drive(**dict(config["env"], num_agents=AGENT_SLOTS, seed=seed))
        try:
            if seed == SEEDS[0]:
                policy = DrivePolicy(env, **config["policy"])
                policy.load_state_dict(weights)
                policy.cuda().eval()
            observations, _ = env.reset(seed=seed)
            for tick in range(FINAL_TICK + 1):
                inputs = torch.as_tensor(observations.copy(), device="cuda")
                with torch.autocast("cuda", dtype=precision, enabled=config["train"]["amp"]):
                    (logits,), _ = policy.forward_eval(inputs)
                    _, _, _, controls = sample_logits((logits.float(),), env_continuous=True, policy=policy)
                observations, *_ = env.step(controls.squeeze(0).cpu().numpy())
                if tick % SAMPLE_INTERVAL == 0:
                    slots = np.flatnonzero(env.masks[:int(env.agent_offsets[-1])])
                    keys.extend((seed, tick, slot) for slot in slots)
                    batches.append(logits.float().cpu().numpy()[slots])
        finally:
            env.close()

    logits = np.concatenate(batches)
    if logits.shape != (len(keys), 12) or not np.isfinite(logits).all():
        raise ValueError(f"Expected 12 finite logits per active decision, got shape {logits.shape}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(RESULTS / "decision_logits.npz", keys=keys, logits=logits, epoch=EPOCH,
                        action_table_physical=policy.action_table_physical.cpu().numpy())
    plot_action_logits(RESULTS, logits, EPOCH, policy_name="PPO seed 0")
    print(f"Saved {len(keys):,} decisions to {RESULTS}")


if __name__ == "__main__":
    main()
