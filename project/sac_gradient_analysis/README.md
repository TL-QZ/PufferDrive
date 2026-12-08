# PQL128 actor gradients

[Eight entropy and horizon follow-up checkpoints: raw logits by action ID](results/entropy_horizon/README.md). Run `PYTHONPATH=. python project/sac_gradient_analysis/collect_entropy_sweep_logits.py --entropy-horizon` from the repository root with the virtual environment active.

[Seven entropy-tuning checkpoints: raw logit distributions by action ID](results/entropy_sweep_critic_entropy_on/README.md). From the repository root, activate `.venv` and run `PYTHONPATH=. python project/sac_gradient_analysis/collect_entropy_sweep_logits.py` to regenerate the plots.

[Absolute gradients on a linear scale](results/pql128_gradients_002789/gradient_distributions_linear.png) · [Absolute gradients on a symmetric log scale](results/pql128_gradients_002789/gradient_distributions.png) · [Summary by raw action ID and actor rank](results/pql128_gradients_002789/gradient_summary.csv) · [All actions (CSV.gz)](results/pql128_gradients_002789/actions.csv.gz) · [One decision (CSV)](results/pql128_gradients_002789/example.csv)

[Raw logit distributions by action ID](results/pql128_gradients_002789/logit_distributions_by_action.png) use all 10,784 decisions per ID. Both panels use a linear logit axis and the same width per bin count. The left includes the full observed range and the right magnifies the pooled 1st–99th percentile window. Dots show medians.

## PPO comparison

[PPO raw logit distributions by action ID](results/ppo_seed0_000245/logit_distributions_by_action.png) · [PPO decision logits](results/ppo_seed0_000245/decision_logits.npz)

The seed-0 PPO weights and resolved config were copied from the baseline run `PufferDrive/experiments/baseline_ppo_4b_carla/baseline_ppo_4b_carla_2026-11-06_13-58-32_seed0` into `checkpoints/ppo_seed0_000245`. The SHA-256 of `final_model.pt` and the source epoch-245 weights is `d583cc24baca107a14747e993e0551304ed9220b03547b8c32afe94a70dbdc2c`.

The probe uses the baseline checkout's simulator, feed-forward PPO policy, BF16 autocast, and stochastic training action sampler. It matches PQL128's 256 slots, seeds 50–53, and every-eighth-tick recording from 0 through 96. Each row records one active decision, with columns in raw action ID order. The archive includes the corresponding (seed, tick, slot) keys and physical jerk table. Each policy visits its own states. The figures use the same one-logit bins and panel definitions, with axis limits calculated from each policy's sample.

To rerun from the SAC repository root using the sibling PPO checkout:

```bash
ppo_probe="$PWD/project/sac_gradient_analysis/collect_ppo_logits.py"
cd ../PufferDrive
source .venv/bin/activate
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0 python "$ppo_probe"
```

## Measurement

For action i at a single state, `dL_dlogit` is the local slope of the actor loss with respect to its raw score. Increasing that score by a small amount ε, holding other scores and the critic fixed, changes the loss by approximately ε × dL_dlogit. A negative slope favors raising the score. A positive slope favors lowering it. Its absolute value measures the size of this local response in actor-loss units per unit logit.

The probe uses the same actor-loss function as training and reads its autograd result at the BF16 head. Each decision contributes its own loss before minibatch averaging. The actual parameter step also depends on other decisions, backpropagation through the network, and the optimizer. Probability sums to one per decision. Absolute gradients have a variable total, so the plot and summary give their measured scale without dividing by that total.

## Results

The checkpoint was epoch 2,789 (4,000,001,600 agent steps), with α = 0.0006298334. Four fresh on-policy rollouts used seeds 50, 51, 52, and 53. The probe recorded 2,703, 2,588, 2,712, and 2,781 active decisions respectively, sampling every eighth tick from 0 through 96. Each of 10,784 decisions has all 12 action IDs, giving 129,408 signed derivatives.

- The CSV.gz identifies each decision by seed, tick, and agent slot. It includes raw action ID, actor rank, logit, probability, both online critics’ estimates, their minimum, that minimum minus the policy-weighted state mean, and the signed gradient.
- The summary reports sign counts and unnormalized gradient statistics for each action ID and each rank. Rank 1 has the highest logit. Equal logits use action ID order. Both plots mark the median and the 10th–90th percentile of the absolute gradient across decisions in each group. The linear plot starts at zero and uses the same axis in both panels. Very small nonzero gradients can sit visually on that baseline. Exact zeros are retained.
- In 956 decisions, the actor assigned less than 1% probability to the unique critic favorite. In 321 of those, that favorite was ID 0, 1, or 2. Its median absolute derivative across these 321 decisions was 1.69e−13 (10th–90th percentile 5.03e−21 to 4.84e−10). The example picks the middle of this subset sorted by the actor probability for the critic favorite.

## Reproduce

From the repository root, regenerate the table and plot from the [measured arrays](results/pql128_gradients_002789/decision_gradients.npz).

```bash
source .venv/bin/activate
python project/sac_gradient_analysis/analyze.py project/sac_gradient_analysis/results/pql128_gradients_002789
```

Collection uses the shared frozen-checkpoint probe. Set CUDA_VISIBLE_DEVICES to the chosen GPU before running it. Use a separate output root for a different sample at the same epoch.

```bash
PYTHONPATH=. python project/sac_collapse_diagnostics/probe_logit_gradients.py --seeds 50 51 52 53 --output-root project/sac_gradient_analysis/results
```
