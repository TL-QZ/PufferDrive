# PQL128 actor and critic action gaps

Within each observation, the probe ranks all 12 jerk actions by actor logit and looks up the online critics’ estimates for those same action IDs. Each snapshot contains one profile for every rank and all 66 unordered rank pairs. The estimates use the minimum of the two online critics’ Q-values for each action.

| Epoch | Active observations | Rank profiles | Rank pairs | Temperature α | Outputs |
|---:|---:|---:|---:|---:|---|
| 2,056 | 10,768 | 12 | 66 | 0.00083674 | [Heatmap](results/pql128_epoch_002056/pairwise_gaps.png) · [Pairs](results/pql128_epoch_002056/pairwise_gaps.csv) · [Ranks](results/pql128_epoch_002056/rank_profiles.csv) |
| 2,101 | 10,798 | 12 | 66 | 0.00080925 | [Heatmap](results/pql128_epoch_002101/pairwise_gaps.png) · [Pairs](results/pql128_epoch_002101/pairwise_gaps.csv) · [Ranks](results/pql128_epoch_002101/rank_profiles.csv) |

For actor ranks i and j, the residual is (logitᵢ − logitⱼ) − (Qᵢ − Qⱼ)/α. A positive residual means the actor favors i over j more strongly than the critic implies. The heatmap shows the median of the per-observation residuals. Strict reversal counts rows where the actor prefers i and the critic prefers j, divided by all sampled rows. Separate columns report ties. Equal actor logits are ordered by action index.

## PQL128 logit gradients on fresh rollouts

The [gradient probe](probe_logit_gradients.py) evaluated the frozen epoch 2,789 actor and online critics at 4,000,001,600 agent steps with α = 0.0006298334. Four rollouts (seeds 46–49) provided 10,694 active agent decisions at ticks 0, 8, …, 96. The probe backpropagates the implemented actor loss to each BF16 head output, summing independent decision losses to get per-decision gradients before minibatch averaging. The [raw data](results/pql128_gradients_002789/decision_gradients.npz) store the seed/tick/slot key, logits, probabilities, both Q estimates, their minimum, and all 128,328 logit gradients.

In 1,015 decisions the actor gave the unique critic favorite less than 1% probability. In 272 of those it was a strong negative jerk action (ID 0–2). The [12-action example](results/pql128_gradients_002789/example.csv) is the middle decision after ordering those 272 by the actor probability of the critic favorite. Seed 47, tick 0, slot 67 has action 2 as the critic favorite and action 5 as the actor favorite.

## PQL32 and TES16 collapse

[Entropy over training](results/collapsed_runs/entropy_over_training.png) shows measured and target entropy across both full logs and zooms in on the onset of sustained zero entropy. PQL32 logged 1,288 epochs and first stayed at zero at epoch 747. TES16 logged 2,651 epochs and first stayed at zero at epoch 1,205.

[Action probabilities before and after collapse](results/collapsed_runs/action_probability_before_after.png) compares the same 595 active decisions across all four actors. The archived BF16 logits came from five ticks of a seed-42 rollout driven by the earlier TES16 actor. Each bar averages the per-decision softmax probability for a raw action ID. The probes use PQL32 epochs 638 and 1,278 and TES16 epochs 1,141 and 2,650. [Raw logits before, after, and their paired change](results/collapsed_runs/action_logits_before_after.png) shows the median, middle 50%, and 5th–95th percentiles by raw action ID. Each change is computed on the same decision before taking percentiles. The before column has a tighter linear scale so its smaller differences are visible.

[PQL32 logit range over training](results/collapsed_runs/pql32_logit_range_over_training.png) shows the logged mean and maximum of the per-decision highest-minus-lowest raw logit, across the full run and around epoch 747. TES16 did not record the equivalent logit-range time series.

To regenerate the collapse figures, run `python project/sac_collapse_diagnostics/plot_collapsed_runs.py` in the project virtual environment from the repository root.

## PQL128 on matched decisions

[Raw action logits](results/pql128_matched_000410_002307/action_logits_before_after.png) and [mean action probabilities](results/pql128_matched_000410_002307/action_probability_before_after.png) compare the saved CARLA-fast best actor from epoch 410 and the later epoch 2,307 actor. Both saw the same 595 active decisions from the reference TES16 rollout used in the collapse comparison. Replay reproduced the reference tick and agent-slot IDs and every archived BF16 reference logit exactly. The early and late logit panels share a linear scale. The third panel gives percentiles of later-minus-earlier logits paired by decision.

To regenerate these two figures from the saved outputs, run `python project/sac_collapse_diagnostics/plot_collapsed_runs.py --pql128-matched project/sac_collapse_diagnostics/results/pql128_matched_000410_002307` in the project virtual environment. The collector `collect_pql128_matched.py` takes the earlier actor checkpoint, later actor checkpoint, and destination NPZ as arguments.

## Raw distributions and matched action gaps

**Rank by raw action ID.** Read each column from rank 1 (highest) to 12 (lowest). Each cell gives the percentage of decisions for that action and rank. Tied actions divide their weight equally across their occupied ranks. Each column sums to 100% before rounding, and blank cells mean zero.

| Epoch | Decisions per action ID | Action–decision values per plot | Actor | Critic |
|---|---:|---:|---|---|
| 2,056 | 10,768 | 129,216 | [Logit rank by ID](results/pql128_epoch_002056/logit_rank_by_action_id.png) | [Q rank by ID](results/pql128_epoch_002056/q_rank_by_action_id.png) |
| 2,101 | 10,798 | 129,576 | [Logit rank by ID](results/pql128_epoch_002101/logit_rank_by_action_id.png) | [Q rank by ID](results/pql128_epoch_002101/q_rank_by_action_id.png) |

| Epoch | Signed raw Q gap vs. raw logit gap | Range at each rank | Raw values for every decision |
|---|---|---|---|
| 2,056 | [All pairs](results/pql128_epoch_002056/logit_vs_q_gap.png) · [66 individual pairs (PDF)](results/pql128_epoch_002056/logit_vs_q_by_pair.pdf) | [Logits](results/pql128_epoch_002056/logit_range_by_rank.png) · [Q-values](results/pql128_epoch_002056/q_range_by_rank.png) | [Logits](results/pql128_epoch_002056/decision_logits.png) · [Q-values](results/pql128_epoch_002056/decision_q.png) |
| 2,101 | [All pairs](results/pql128_epoch_002101/logit_vs_q_gap.png) · [66 individual pairs (PDF)](results/pql128_epoch_002101/logit_vs_q_by_pair.pdf) | [Logits](results/pql128_epoch_002101/logit_range_by_rank.png) · [Q-values](results/pql128_epoch_002101/q_range_by_rank.png) | [Logits](results/pql128_epoch_002101/decision_logits.png) · [Q-values](results/pql128_epoch_002101/decision_q.png) |

**Pairwise density.** Each comparison uses two actions from the same decision, ordered by actor logit. Negative x means the critic prefers the lower-ranked action. Color counts comparisons in each bin. The dashed line marks Δlogit = ΔQ/α. Axes compress large gaps to keep small gaps visible. The PDF has six rank pairs per page, sharing axis and color limits. Each of the 66 panels contains 10,768 observations at epoch 2,056 (710,688 comparisons total) or 10,798 at epoch 2,101 (712,668 total).

**Rank ranges.** Thin lines give the observed minimum and maximum, thick bars the middle 50%, and dots the median. The Q panels show the same raw values grouped first by actor rank and then by the critic’s own ranking.

**Decision spreads.** Each horizontal row is one sampled agent decision with 12 raw values on the x-axis, colored by discrete action ID. The logit plot orders rows by median logit, and the Q plot orders rows by median Q, so a given sorted index can identify different decisions in the two plots. Equal medians retain collection order. The left panel includes all decisions (129,216 values per metric at epoch 2,056 and 129,576 at epoch 2,101). The right panel magnifies 25 consecutive rows. Coincident values can overlap.

## Reproduce the analysis

From the repository root, regenerate the tables and plots for each snapshot from its saved raw values.

```bash
source .venv/bin/activate
python project/sac_collapse_diagnostics/analyze.py project/sac_collapse_diagnostics/results/pql128_epoch_*
python project/sac_collapse_diagnostics/plot_distributions.py project/sac_collapse_diagnostics/results/pql128_epoch_*
```

To magnify a particular set of decisions, pass `--window-start 100` to `plot_distributions.py`. This writes separately named logit and Q plots starting at sorted row 100.

To collect another snapshot, select an available GPU and run the collector from the repository root. This example uses GPU 0.

```bash
source .venv/bin/activate
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python project/sac_collapse_diagnostics/collect.py
```

The collector loads the actor, online critics, and temperature together from the current PQL128 learner state. It samples the frozen actor on seeds 42–45 with 256 agent slots, uses BF16 autocast, and takes active observations at ticks 0, 8, …, 96. Each snapshot’s NPZ stores raw logits and minimum Q in original action-index order, along with seed, epoch, and α. The live learner replaces its checkpoint as training advances. The archived NPZs allow exact reanalysis of earlier observations. Epoch 2,056 uses the original archived probe outputs. Epoch 2,101 uses fresh inference with the same protocol. The two checkpoints generate their own on-policy trajectories.
