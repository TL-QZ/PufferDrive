# PQL16 collapse diagnostics

`bash project/pql16_diagnostic/launch.sh` starts **one** two-GPU job with online W&B.
It defaults to GPUs 2 and 3 when `CUDA_VISIBLE_DEVICES` is unset. Each launch creates
`runs/<name>/trial_98/`. Allow roughly 25 GB for diagnostics in addition to evaluation outputs.

The reference is `sac_q_gap_cap/runs/20261211T220655Z_1092045/pql16_constant_75_a0p1_cap2`.
Its logged mean entropy first fell below 1 at 309.84M and below 0.01 at 311.45M.
The recipe keeps the constant 75% target, initial alpha 0.1, cap 2, training seed 0,
vector seed 42 and 4B cosine schedules. The 600M budget rounds up to 600,006,400
received rows. BF16 and nondeterministic execution can shift the collapse.

## Reading learner/diagnostics

1. **updates.jsonl** contains one record per optimizer cycle. Use `update` for ordering
   because multiple updates share `agent_steps`. W&B shows the latest update at each
   ordinary logging interval. Entropy is in nats. Compare `entropy` with `entropy_raw`
   and `entropy_effective` from softmax of the twin minimum Q before and after capping,
   divided by the same pre-step alpha. `above_cap_bound` is the fraction of actor
   maxima above sigmoid(2), about 88.08%.
2. **Full minibatch** statistics pool valid rows from both ranks. `gap` and
   `effective_gap` are mean top-minus-runner-up values in Q units. `gap_p50` through
   `gap_p99`, `gap_std` and `gap_max` describe raw gap divided by alpha.
   `abs_td` averages absolute errors across both critics before their step.
3. **rows_*.pt** holds lists of up to 50 updates, each with up to 128 uniformly
   sampled valid decisions per rank. Load with `torch.load(path, weights_only=True)`.
   Match by update, rank and slot. The rows include observations, collection logits,
   recorded actions, reward and bootstrap terms, and both critics before and after
   their step. Signed TD errors use Q minus target. Packed fields use float32.
4. **sample_** statistics pool those samples. Compare the training logits and their
   measured per-decision gradient with `grad_q + grad_entropy`. Matched eager passes
   measure actor movement. Positive `sample_loss_change` means the actor moved away
   from the capped optimum on average with Q and alpha frozen. Precision comparisons
   use autocast off with the learner's existing float32 matmul settings.
5. **state_*.pt** saves learner state every 50 updates, keeping the last 20 before
   the first full-batch entropy below 1.0. It then saves at the crossing and every
   5 updates for 100 more updates. Snapshots exclude simulator and rollout state.
