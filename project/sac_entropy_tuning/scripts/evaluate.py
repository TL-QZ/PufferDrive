"""Evaluate a sweep's final actors on full CARLA, with one process per GPU."""

import argparse
import logging
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parents[1]
RUN_PATTERN = re.compile(r"(.+)_\d{8}T\d{6}Z_\d+$")
ENTROPY_HORIZON_RECIPES = {
    "pql128_constant_80_a0p1", "pql128_constant_85_a0p1", "pql128_fixed_a0p05", "pql128_fixed_a0p1",
    "pql8_constant_75_a0p1", "pql16_constant_75_a0p1", "pql32_constant_75_a0p1", "pql64_constant_75_a0p1",
}


def evaluate(gpu, jobs, output_root):
    failures = []
    for _ in range(jobs.qsize()):
        try:
            run, recipe, checkpoint = jobs.get_nowait()
        except Empty:
            break
        output = output_root / run.name
        output.mkdir(parents=True, exist_ok=True)
        status = output / "exit_code"
        if status.exists() and status.read_text().strip() == "0":
            continue
        command = [sys.executable, "-m", "pufferlib.pufferl_sac", "eval", str(recipe), "carla",
                   f"load_model_path={checkpoint}", "wandb=false", "train.device=cuda",
                   "eval.num_agents=300", "vec.num_envs=20", "eval.action_selection=mean",
                   f"eval.output_dir_name={output}"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(ROOT),
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1",
                   PYTHONUNBUFFERED="1")
        logging.info("GPU %d starting %s", gpu, run.name)
        with (output / "console.log").open("a") as log:
            process = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        status.write_text(f"{process.returncode}\n")
        logging.info("GPU %d finished %s exit=%d", gpu, run.name, process.returncode)
        if process.returncode:
            failures.append(run.name)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entropy-horizon", action="store_true", help="Queue only the eight follow-up recipes")
    args = parser.parse_args()
    output_root = PROJECT / "results/carla_1000"
    logging.basicConfig(format="%(asctime)s %(message)s", level=logging.INFO)
    jobs = Queue()
    for run in sorted((PROJECT / "runs").iterdir()):
        recipe_name = RUN_PATTERN.fullmatch(run.name)[1]
        if args.entropy_horizon and recipe_name not in ENTROPY_HORIZON_RECIPES:
            continue
        recipe = PROJECT / "configs" / (recipe_name + ".yaml")
        checkpoint = run / "trial_98/learner/final_model.pt"
        if not recipe.is_file() or not checkpoint.is_file():
            raise FileNotFoundError(f"Missing recipe or final checkpoint for {run}")
        jobs.put((run, recipe, checkpoint))
    if jobs.empty():
        raise ValueError("No matching runs")
    with ThreadPoolExecutor(max_workers=8) as workers:
        results = [workers.submit(evaluate, gpu, jobs, output_root) for gpu in range(8)]
        failures = [run for result in results for run in result.result()]
    if failures:
        raise SystemExit(f"Failed evaluations: {failures}")
    subprocess.run([sys.executable, str(PROJECT / "scripts/summarize.py")], check=True)


if __name__ == "__main__":
    main()
