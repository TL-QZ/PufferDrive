# SAC entropy tuning

All 23 experiments use the same directory layout.

| Location | Contents |
|---|---|
| [configs/](configs/) | One YAML recipe per experiment, the shared base recipe and the benchmark catalog |
| [runs/](runs/) | One directory per training invocation. Logs and checkpoints are under `<run_name>/trial_98/` |
| [results/carla_1000/](results/carla_1000/) | Full CARLA evaluations by run, with 1,000 scenarios and 6,000 ticks. [Combined report](results/carla_1000/REPORT.md) · [Metrics](results/carla_1000/metrics.csv) |
| [results/training_carla_fast/](results/training_carla_fast/) | Scheduled CARLA-fast evaluations by run and epoch, with 250 scenarios, 500 ticks and training observation dropout. [Final-checkpoint report](results/training_carla_fast/REPORT.md) · [Metrics](results/training_carla_fast/metrics.csv) |
| [scripts/](scripts/) | Training launcher, evaluation queue and report generator |

The learner's `eval/training/carla_fast` path links to its run in `results/training_carla_fast/`. Historical saved configs and benchmark records retain their original paths. For direct evaluation of a historical config, pass the current checkpoint path and `eval.benchmark_config=project/sac_entropy_tuning/configs/evaluation_benchmarks.yaml`.

## Evaluation

From the repository root, run the following commands as needed. The evaluator reuses successful evaluations and runs pending jobs with one worker per GPU. Both summary commands read saved episode CSVs.

```bash
source .venv/bin/activate
python project/sac_entropy_tuning/scripts/evaluate.py
python project/sac_entropy_tuning/scripts/summarize.py
python project/sac_entropy_tuning/scripts/summarize.py --training-fast
```

## Original seven PQL128 runs with critic entropy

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

All seven original runs learn alpha. Percentages refer to the entropy target as a fraction of `ln(12)`. The constant-target runs disable target decay. TES uses the original PQL128 thresholds, a decay factor of 0.9, and a forced decay after 500 million received agent steps since the last decay.

The shared [base recipe](configs/pql128_base.yaml) uses two GPUs, 21 Drive wrappers per rank, 800 agent slots per wrapper, 128 receive columns, and PQL lambda 0.95. Each run stops at the first receive reaching 2 billion global agent rows (2,000,006,400 at this geometry). Actor, critic, and alpha use the original 4B cosine schedule of 2,789 update cycles. At the 2B cutoff their scheduled learning rates are about half their starting values. Scheduled evaluations use the original 32,768,000-row interval, with a final evaluation at completion.

The [normalized-Q variant](configs/pql128_normalized_q.yaml) first takes the elementwise minimum of the two online critics. For each state it subtracts the mean across all 12 actions and divides by the population standard deviation, floored at `1e-6`. Only the actor loss consumes these standardized values. The critics learn in the original return units, and the logged Q-gap diagnostic uses the raw critic estimates.

## Eight PQL128 runs with entropy removed from the critic target

Preview both waves with `project/sac_entropy_tuning/scripts/launch_no_critic_entropy.sh all --dry-run`. Remove `--dry-run` to train them in sequence, or pass `1` or `2` to select a single wave. Each wave uses all eight GPUs. These runs share the 2B budget, 4B schedule, and W&B group above.

| GPUs | Wave 1 · raw actor Q | Wave 2 · standardized actor Q |
|---|---|---|
| 0,1 | Constant 80% target, initial α 0.05 | Constant 75% target, initial α 0.05 |
| 2,3 | Constant 85% target, initial α 0.05 | Constant 75% target, initial α 0.1 |
| 4,5 | Fixed α 0.05 | Fixed α 0.05 |
| 6,7 | Fixed α 0.1 | Fixed α 0.1 |

All eight set `critic_entropy_in_target: false`. Each PQL bootstrap uses the current policy probabilities to average the minimum of the twin target critics. The actor retains its entropy bonus. The percentage targets are fractions of `ln(12)` and stay constant throughout training. Fixed-α runs skip the alpha optimizer and ignore the entropy target. Wave 2 standardizes Q across actions only in the actor loss.

## Eight follow-up runs with critic entropy

The follow-up entropy and horizon sweep uses `scripts/launch.sh --entropy-horizon all` from this directory. Round 1 trains PQL128 with constant targets of 80% and 85% (initial α 0.1), then fixed α 0.05 and 0.1, on GPU pairs 0–1, 2–3, 4–5, and 6–7 respectively, all concurrently. After all four succeed, round 2 uses the same GPU pairs for horizons 8, 16, 32, and 64, each with a constant 75% target and initial α 0.1. All eight use raw actor Q, entropy in the critic target, a 2B training budget and a 4B learning-rate schedule. Fixed-α jobs skip the temperature update. Horizon is the number of receive columns per row, giving up to one fewer transitions for a PQL target. Agent slots and wrapper counts are held fixed, so shorter horizons also reduce transitions per collection cycle.

The gradient analysis contains the [seven original logit plots](../sac_gradient_analysis/results/entropy_sweep_critic_entropy_on/README.md) and the [eight follow-up logit plots](../sac_gradient_analysis/results/entropy_horizon/README.md).
