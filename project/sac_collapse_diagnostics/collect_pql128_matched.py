"""Score two PQL128 actors on the verified TES16/PQL32 comparison observations."""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from collect import PROJECT, LEARNER
from pufferlib.ocean.drive.drive import Drive
from pufferlib.pufferl_sac import DriveSAC


@torch.inference_mode()
def collect(earlier, latest, destination):
    reference_file = PROJECT / "results/collapsed_runs/matched_logits.npz"
    with np.load(reference_file) as reference:
        behavior_file = Path(str(reference["tes16_earlier_checkpoint"]))
        expected_ids = reference["tick_slot"]
        expected_logits = reference["tes16_earlier"]
    reference_config = yaml.safe_load((behavior_file.parents[1] / "config.yaml").read_text())
    config = yaml.safe_load((LEARNER / "config.yaml").read_text())
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(42)
    env = Drive(**dict(reference_config["env"], num_agents=128, seed=42))
    try:
        behavior = DriveSAC(env, **reference_config["policy"]).eval()
        behavior.load_state_dict(torch.load(behavior_file, map_location="cpu", weights_only=True))
        behavior.cuda()
        observations, _ = env.reset(seed=42)
        inputs, ids = [], []
        for tick in range(33):
            batch = torch.as_tensor(observations.copy(), device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = behavior(batch)
            action = torch.multinomial(logits.float().softmax(-1), 1).squeeze(-1)
            observations, *_ = env.step(behavior.discrete_actions_to_continuous(action).cpu().numpy())
            if tick % 8 == 0:
                active = np.flatnonzero(env.masks[:int(env.agent_offsets[-1])]).tolist()
                inputs.append(batch[active])
                ids.extend((tick, slot) for slot in active)
        inputs = torch.cat(inputs)
        np.testing.assert_array_equal(ids, expected_ids)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            replay_logits = behavior(inputs)
        np.testing.assert_array_equal(replay_logits.float().cpu().numpy(), expected_logits)

        saved = dict(tick_slot=expected_ids)
        for stage, checkpoint in (("earlier", earlier), ("latest", latest)):
            actor = DriveSAC(env, **config["policy"]).eval()
            actor.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
            actor.cuda()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = actor(inputs)
            saved[f"pql128_{stage}"] = logits.float().cpu().numpy()
            saved[f"pql128_{stage}_checkpoint"] = str(checkpoint)
    finally:
        env.close()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        np.savez_compressed(stream, **saved)
    print(f"Verified all {len(inputs)} decisions and saved {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("earlier", type=Path)
    parser.add_argument("latest", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    collect(args.earlier, args.latest, args.destination)
