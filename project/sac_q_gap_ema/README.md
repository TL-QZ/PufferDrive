# PQL16 global P90 cap ablation

Preview the four jobs without launching training.

```bash
bash project/sac_q_gap_ema/launch.sh --dry-run
```

Run the same command without `--dry-run` to start all four jobs concurrently. The launcher
uses eight GPUs in `CUDA_VISIBLE_DEVICES` order and enables online W&B. The fixed-cap
job is included, so running the standalone diagnostic launcher too would duplicate it.

| Default GPUs | Actor Q cap | W&B group |
|---|---|---|
| 0, 1 | EMA β = 0.99 | sac_q_gap_ema |
| 2, 3 | Fixed 2 with heavy diagnostics | pql16_diagnostic |
| 4, 5 | EMA β = 0.999 | sac_q_gap_ema |
| 6, 7 | EMA β = 0.9999 | sac_q_gap_ema |

All use PQL16, constant 75% entropy, initial alpha 0.1, training seed 0, vector seed 42,
600M requested agent steps and a 4B cosine schedule. The last receive rounds the budget
to 600,006,400 agent steps. The three EMA recipes inherit `configs/pql16_base.yaml`.

## Update rule

For each valid actor decision, take the per-action minimum of both critics. Divide
the difference between the top two Q values by the current alpha. Compute P90
over the combined uncapped gaps from all chunks on both ranks.

The first actor update is uncapped. It logs P90 and seeds the EMA with 0.5.
The second update uses 0.5 as its cap. From that update onward, the ceiling is
second-best Q plus alpha times the previous EMA. After each capped update,
set `EMA = beta * EMA + (1 - beta) * P90`. A zero EMA is
valid. No floor, upper bound or input clipping is applied. The critic targets are
unchanged. Learner checkpoints include the EMA.

## Logs

Each EMA job writes `runs/<batch>/<job>/trial_98/learner/q_gap_ema.jsonl` with one
line per actor update. Compare by `update` because multiple updates share an
`agent_steps` value. Each line includes the valid row count, raw normalized gap
percentiles P50, P75, P90, P95, P97.5 and P99, the fraction capped, `applied_cap`
(null on update one), and `next_cap`. W&B records the latest update under
`q_gap_ema/` alongside the interval-level collapse diagnostics.

The [fixed-cap diagnostic](../pql16_diagnostic/README.md) retains its own output
folder and records the same gap percentiles in `learner/diagnostics/updates.jsonl`.
