# PQL128 entropy sweep

Preview the two waves from the repository root:

```bash
bash project/sac_entropy_tuning/launch.sh all --dry-run
```

Run `bash project/sac_entropy_tuning/launch.sh all` to train wave 1, wait for all four jobs to succeed, and then train wave 2. Use `1` or `2` in place of `all` to run a single wave. Each run writes its console log, metrics, and learner checkpoints under `runs/<run_name>/trial_98/`. W&B uses the group `sac_entropy_tuning`.

| Wave | GPU pairs, in order | Target entropy | Initial alpha, in order | Actor Q |
|---|---|---|---|---|
| 1 | 0,1 · 2,3 · 4,5 | Constant at 75% | 0.01 · 0.05 · 0.1 | Raw |
| 1 | 6,7 | Constant at 90% | 0.05 | Raw |
| 2 | 0,1 · 2,3 | TES starting at 95% | 0.5 · 0.1 | Raw |
| 2 | 4,5 | Original PQL128 TES starting at 75% | 0.1 | Standardized |

Every run learns alpha. Percentages refer to the entropy target as a fraction of `ln(12)`. The constant-target runs disable target decay. TES uses the original PQL128 thresholds, a decay factor of 0.9, and a forced decay after 500 million received agent steps since the last decay.

The shared [base recipe](pql128_base.yaml) uses two GPUs, 21 Drive wrappers per rank, 800 agent slots per wrapper, 128 receive columns, and PQL lambda 0.95. Each run stops at the first receive reaching 2 billion global agent rows (2,000,006,400 at this geometry). Actor, critic, and alpha use the original 4B cosine schedule of 2,789 update cycles. At the 2B cutoff their scheduled learning rates are about half their starting values. Scheduled evaluations use the original 32,768,000-row interval, with a final evaluation at completion.

The [normalized-Q variant](pql128_normalized_q.yaml) first takes the elementwise minimum of the two online critics. For each state it subtracts the mean across all 12 actions and divides by the population standard deviation, floored at `1e-6`. Only the actor loss consumes these standardized values. The critics learn in the original return units, and the logged Q-gap diagnostic uses the raw critic estimates.
