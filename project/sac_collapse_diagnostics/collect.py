"""Collect paired PQL128 actor logits and online critic values on short rollouts."""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from pufferlib.ocean.drive.drive import Drive
from pufferlib.pufferl_sac import DriveSAC, DriveSACCritic


PROJECT = Path(__file__).resolve().parent
LEARNER = (PROJECT.parent / "sac_gpu_4b_comparison/runs"
           / "pql128_2g_20261202T093121Z/trial_98/learner")
SEEDS = (42, 43, 44, 45)
AGENT_SLOTS = 256
FINAL_TICK = 96
SAMPLE_INTERVAL = 8


@torch.inference_mode()
def collect_rollout(env, actor, critic, seed):
    observations, _ = env.reset(seed=seed)
    batches = []
    for tick in range(FINAL_TICK + 1):
        inputs = torch.as_tensor(observations.copy(), device="cuda")
        sample_tick = tick % SAMPLE_INTERVAL == 0
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = actor(inputs).float()
            if sample_tick:
                q1, q2 = critic(inputs)
                minimum_q = torch.minimum(q1.float(), q2.float())

        actions = torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
        control = actor.discrete_actions_to_continuous(actions)
        observations, *_ = env.step(control.cpu().numpy())
        if sample_tick:
            # Drive sets the mask for the sampled decision at the beginning of step().
            slots = np.flatnonzero(env.masks[:int(env.agent_offsets[-1])]).tolist()
            batches.append(torch.stack((logits[slots], minimum_q[slots]), dim=1).cpu())
    return torch.cat(batches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learner", type=Path, default=LEARNER,
                        help="PQL128 learner directory with trainer_state.pt and config.yaml")
    parser.add_argument("--output-root", type=Path, default=PROJECT / "results")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    config = yaml.safe_load((args.learner / "config.yaml").read_text())
    state = torch.load(args.learner / "trainer_state.pt", map_location="cpu",
                       weights_only=False, mmap=True)
    epoch = state["epoch"]
    destination = args.output_root / f"pql128_epoch_{epoch:06d}" / "action_values.npz"
    seed_batches = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        env = Drive(**dict(config["env"], num_agents=AGENT_SLOTS, seed=seed))
        try:
            if seed == SEEDS[0]:
                actor = DriveSAC(env, **config["policy"])
                critic = DriveSACCritic(env, **config["policy"])
                actor.load_state_dict(state["policy_state_dict"])
                critic.load_state_dict(state["critic_state_dict"])
                actor.cuda().eval()
                critic.cuda().eval()
            seed_batches.append(collect_rollout(env, actor, critic, seed))
        finally:
            env.close()

    values = torch.cat(seed_batches).numpy()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        np.savez_compressed(stream, logits=values[:, 0], minimum_q=values[:, 1],
                            alpha=state["log_alpha"].exp().item(), epoch=epoch,
                            agent_steps=state["agent_steps"],
                            seed=np.repeat(SEEDS, [len(batch) for batch in seed_batches]))
    print(f"Saved {len(values):,} observations from epoch {epoch:,} to {destination}")


if __name__ == "__main__":
    main()
