# PQL128 entropy sweep

## Final checkpoint evaluation

For the eight entropy and horizon follow-up runs, see the [full CARLA report](results/entropy_horizon/carla_1000/REPORT.md), [full-precision metrics](results/entropy_horizon/carla_1000/metrics.csv), and [logit plots](../sac_gradient_analysis/results/entropy_horizon/README.md). Pass `--entropy-horizon` to the evaluation or summary script to select this sweep.

The [full CARLA report](results/carla_1000/REPORT.md) and [all metrics](results/carla_1000/metrics.csv) cover the 15 final actors. Each uses the same 1,000 scenarios, 6,000 ticks and 30 m goal spacing. The [saved CARLA-fast comparison](results/training_carla_fast/REPORT.md) uses 250 shorter training-evaluation scenarios with training observation dropout enabled.

Recipes and the benchmark catalog live in `configs/`, launch and evaluation scripts in `scripts/`, training outputs in `runs/`, and per-checkpoint episode CSVs and compiled results in `results/`. From the repository root, activate `.venv` and run `python project/sac_entropy_tuning/scripts/evaluate.py` to evaluate with one worker job per GPU. Completed evaluations are reused. Run `python project/sac_entropy_tuning/scripts/summarize.py` to regenerate the full report from the episode CSVs.

The evaluation script loads recipes from `configs/`. When invoking the evaluator directly with a historical `learner/config.yaml`, use `eval.benchmark_config=project/sac_entropy_tuning/configs/evaluation_benchmarks.yaml` to resolve the relocated catalog.

## Training

The follow-up entropy and horizon sweep uses `scripts/launch.sh --entropy-horizon all` from this directory. Round 1 trains PQL128 with constant targets of 80% and 85% (initial α 0.1), then fixed α 0.05 and 0.1, on GPU pairs 0–1, 2–3, 4–5, and 6–7 respectively, all concurrently. After all four succeed, round 2 uses the same GPU pairs for horizons 8, 16, 32, and 64, each with a constant 75% target and initial α 0.1. All eight use raw actor Q, entropy in the critic target, a 2B training budget and a 4B learning-rate schedule. Fixed-α jobs skip the temperature update. Horizon is the number of receive columns per row, giving up to one fewer transitions for a PQL target. Agent slots and wrapper counts are held fixed, so shorter horizons also reduce transitions per collection cycle. Outputs are under `entropy_horizon/runs/`.

Preview the two waves from the repository root:

```bash
bash project/sac_entropy_tuning/scripts/launch.sh all --dry-run
```

Run `bash project/sac_entropy_tuning/scripts/launch.sh all` to train wave 1, wait for all four jobs to succeed, and then train wave 2. Use `1` or `2` in place of `all` to run a single wave. Each run writes its console log, metrics, and learner checkpoints under `runs/<run_name>/trial_98/`. W&B uses the group `sac_entropy_tuning`.

| Wave | GPU pairs, in order | Target entropy | Initial alpha, in order | Actor Q |
|---|---|---|---|---|
| 1 | 0,1 · 2,3 · 4,5 | Constant at 75% | 0.01 · 0.05 · 0.1 | Raw |
| 1 | 6,7 | Constant at 90% | 0.05 | Raw |
| 2 | 0,1 · 2,3 | TES starting at 95% | 0.5 · 0.1 | Raw |
| 2 | 4,5 | Original PQL128 TES starting at 75% | 0.1 | Standardized |

Every run learns alpha. Percentages refer to the entropy target as a fraction of `ln(12)`. The constant-target runs disable target decay. TES uses the original PQL128 thresholds, a decay factor of 0.9, and a forced decay after 500 million received agent steps since the last decay.

The shared [base recipe](configs/pql128_base.yaml) uses two GPUs, 21 Drive wrappers per rank, 800 agent slots per wrapper, 128 receive columns, and PQL lambda 0.95. Each run stops at the first receive reaching 2 billion global agent rows (2,000,006,400 at this geometry). Actor, critic, and alpha use the original 4B cosine schedule of 2,789 update cycles. At the 2B cutoff their scheduled learning rates are about half their starting values. Scheduled evaluations use the original 32,768,000-row interval, with a final evaluation at completion.

The [normalized-Q variant](configs/pql128_normalized_q.yaml) first takes the elementwise minimum of the two online critics. For each state it subtracts the mean across all 12 actions and divides by the population standard deviation, floored at `1e-6`. Only the actor loss consumes these standardized values. The critics learn in the original return units, and the logged Q-gap diagnostic uses the raw critic estimates.

## Sweep with entropy removed from the critic target

Preview both waves with `project/sac_entropy_tuning/scripts/launch_no_critic_entropy.sh all --dry-run`. Remove `--dry-run` to train them in sequence, or pass `1` or `2` to select a single wave. Each wave uses all eight GPUs. These runs share the 2B budget, 4B schedule, and W&B group above.

| GPUs | Wave 1 · raw actor Q | Wave 2 · standardized actor Q |
|---|---|---|
| 0,1 | Constant 80% target, initial α 0.05 | Constant 75% target, initial α 0.05 |
| 2,3 | Constant 85% target, initial α 0.05 | Constant 75% target, initial α 0.1 |
| 4,5 | Fixed α 0.05 | Fixed α 0.05 |
| 6,7 | Fixed α 0.1 | Fixed α 0.1 |

All eight set `critic_entropy_in_target: false`. Each PQL bootstrap uses the current policy probabilities to average the minimum of the twin target critics. The actor retains its entropy bonus. The percentage targets are fractions of `ln(12)` and stay constant throughout training. Fixed-α runs skip the alpha optimizer and ignore the entropy target. Wave 2 standardizes Q across actions only in the actor loss.
