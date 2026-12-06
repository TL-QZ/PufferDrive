"""Measure per-decision actor-loss gradients on fresh PQL128 rollouts."""

import argparse
import csv
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

from collect import AGENT_SLOTS, FINAL_TICK, LEARNER, PROJECT, SAMPLE_INTERVAL
from pufferlib.ocean.drive.drive import Drive
from pufferlib.pufferl_sac import DriveSAC, DriveSACCritic, PuffeSAC


def decision_gradients(logits, q1, q2, alpha, normalize_actor_q=False):
    # Reuse the learner's exact loss with the forward outputs from this decision.
    head = logits.detach().requires_grad_()
    context = SimpleNamespace(
        policy_train=lambda obs: head, critic=lambda obs: (q1, q2), alpha=alpha,
        amp_context=torch.autocast("cuda", dtype=torch.bfloat16),
        _collapse_diagnostics_tracker=None, config={"normalize_actor_q": normalize_actor_q},
    )
    losses, _ = PuffeSAC._policy_loss_rows(context, None, record_diagnostics=False)
    gradient, = torch.autograd.grad(losses.sum(), head)
    return gradient.float()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=PROJECT / "results")
    parser.add_argument("--seeds", type=int, nargs="+", default=[46, 47, 48, 49])
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("rollout seeds must be distinct")
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    config = yaml.safe_load((LEARNER / "config.yaml").read_text())
    state = torch.load(LEARNER / "trainer_state.pt", mmap=True, weights_only=False, map_location="cpu")
    alpha = state["log_alpha"].cuda().exp().detach()
    output = args.output_root / f"pql128_gradients_{state['epoch']:06d}"
    output.mkdir(parents=True, exist_ok=True)
    rows, keys = [], []
    for seed in args.seeds:
        torch.manual_seed(seed)
        env = Drive(**dict(config["env"], num_agents=AGENT_SLOTS, seed=seed))
        try:
            if seed == args.seeds[0]:
                actor = DriveSAC(env, **config["policy"])
                critic = DriveSACCritic(env, **config["policy"])
                actor.load_state_dict(state["policy_state_dict"])
                critic.load_state_dict(state["critic_state_dict"])
                actor.cuda().eval()
                critic.cuda().eval()
            observations, _ = env.reset(seed=seed)
            for tick in range(FINAL_TICK + 1):
                inputs = torch.as_tensor(observations.copy(), device="cuda")
                sample = tick % SAMPLE_INTERVAL == 0
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = actor(inputs)
                    if sample:
                        q1, q2 = critic(inputs)
                probabilities = logits.float().log_softmax(-1).exp()
                actions = torch.multinomial(probabilities, 1).squeeze(-1)
                observations, *_ = env.step(actor.discrete_actions_to_continuous(actions).cpu().numpy())
                if sample:
                    active = np.flatnonzero(env.masks[:int(env.agent_offsets[-1])]).tolist()
                    grad = decision_gradients(logits, q1, q2, alpha,
                                              config["train"].get("normalize_actor_q", False))
                    fields = torch.stack((logits.float(), probabilities, q1.float(), q2.float(), grad), dim=1)
                    rows.append(fields[active].cpu().numpy())
                    keys.extend((seed, tick, slot) for slot in active)
        finally:
            env.close()

    values = np.concatenate(rows)
    logits, probabilities, q1, q2, gradient = values.transpose(1, 0, 2)
    q = np.minimum(q1, q2)
    keys = np.asarray(keys)
    np.savez_compressed(output / "decision_gradients.npz", keys=keys, logits=logits, probability=probabilities,
                        q1=q1, q2=q2, minimum_q=q, logit_gradient=gradient, alpha=alpha.item(),
                        epoch=state["epoch"], agent_steps=state["agent_steps"])
    # Choose a decision by a declared rule, independent of its measured gradient.
    favored = q.argmax(axis=1)
    idx = np.arange(len(q))
    unique_best = (q == q.max(axis=1, keepdims=True)).sum(axis=1) == 1
    suppressed_best = unique_best & (probabilities[idx, favored] < .01)
    hard_brake = suppressed_best & (favored < 3)
    candidates = np.flatnonzero(hard_brake)
    if not len(candidates):
        candidates = np.flatnonzero(suppressed_best)
    if not len(candidates):
        candidates = idx
    ordered = candidates[np.argsort(probabilities[candidates, favored[candidates]], kind="stable")]
    example = ordered[len(ordered) // 2]
    with (output / "example.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed","tick","slot","action","logit","probability","q1","q2","minimum_q","dL_dlogit"))
        for action in range(q.shape[1]):
            writer.writerow((*keys[example], action, logits[example, action], probabilities[example, action],
                             q1[example, action], q2[example, action], q[example, action], gradient[example, action]))
    print("epoch, steps, alpha", state["epoch"], state["agent_steps"], alpha.item())
    print("decisions, unique low-probability best, hard-brake subset", len(q), suppressed_best.sum(), hard_brake.sum())
    print("example seed/tick/slot, critic best, actor best", keys[example], favored[example], logits[example].argmax())
    print((output / "example.csv").read_text())


if __name__ == "__main__":
    main()
