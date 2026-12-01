# CARLA 1,000-scenario evaluation at 30 m goal spacing

**PPO 4B had the highest Puffer score (0.18289), followed by TES 4B (0.051723) and PQL 4B (0.040974).** The 64-step Retrace checkpoint scored higher than the 128-step base (0.012161 vs 0.000159). It also had the highest distance per infraction (23,949 m). Its making-progress rate was 1.64%.

Each checkpoint ran on the same 1,000 map/seed pairs across eight CARLA maps, with 50 agents per scenario, seed 42, 6,000 steps, a 0.1 s timestep, and probability-weighted mean actions. PPO, TES, and PQL were evaluated in the previous worktree. The final round-1 Retrace checkpoints were evaluated with this worktree’s simulator revision. [Previous results](../../../PufferDrive/project/soft_actor_critic_4b_runs_analysis/RESULTS.md)

**Bold** marks the best value and <u>underline</u> marks second best among the five checkpoints. Ranks use full precision.

| Run | Goal spacing (m) | Status | Episodes | Puffer score ↑ | Progress ratio ↑ | Goals reached ↑ | Making progress ↑ | DNF ↓ | Collision ↓ | At-fault collision ↓ | Off-road ↓ | Red-light ↓ | Total distance (km) ↑ | Distance/infraction (m) ↑ |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PPO 4B | 30 | finished | 1000 | **0.18289** | **0.17282** | **16.366** | **25.92%** | <u>4.98%</u> | 2.82% | 1.82% | 3.46% | 11.57% | **51,845.3** | 5809 |
| TES 4B | 30 | finished | 1000 | <u>0.051723</u> | 0.059285 | 4.4948 | 8.32% | 31.22% | 2.75% | 1.97% | <u>0.90%</u> | 1.77% | 17,785.4 | <u>6572.6</u> |
| PQL 4B | 30 | finished | 1000 | 0.040974 | <u>0.10172</u> | <u>9.9937</u> | <u>15.07%</u> | **0.67%** | 22.90% | 21.76% | 12.92% | 48.80% | <u>30,516.6</u> | 721.21 |
| Retrace 4B (128 steps) | 30 | finished | 1000 | 0.00015922 | 0.026277 | 1.6258 | 0.02% | 55.14% | <u>0.86%</u> | <u>0.31%</u> | 2.96% | <u>0.03%</u> | 7,883.0 | 4095 |
| Retrace 4B (64 steps) | 30 | finished | 1000 | 0.012161 | 0.028339 | 3.6749 | 1.64% | 52.44% | **0.42%** | **0.13%** | **0.29%** | **0.01%** | 8,501.7 | **23949** |

Goals reached is the mean per agent. Total distance sums all agents and scenarios. Distance per infraction divides that sum by the number of agent-episodes with at least one collision, off-road event, or red-light violation.

## Retrace checkpoints

| Training horizon | Final received agent steps | Final logged training entropy | Full evaluation |
|---|---:|---:|---|
| [128 steps](../sac_retrace_4b_round1/runs/retrace_4b_round1_20261128T203041Z/trial_98/learner/final_model.pt) | 4,000,008,000 | 0.8085 | [Summary](carla_1000_eval/retrace_h128/carla/20261129-205600/evaluation_summary.json) · [Episodes](carla_1000_eval/retrace_h128/carla/20261129-205600/episode_metrics.csv) · [Settings](carla_1000_eval/retrace_h128/carla/20261129-205600/resolved_benchmark.yaml) |
| [64 steps](../sac_retrace_4b_round1/runs/retrace_h64_gpu_4b_20261128T215445Z_1101504/trial_98/learner/final_model.pt) | 4,000,000,000 | 0.9090 | [Summary](carla_1000_eval/retrace_h64/carla/20261129-205602/evaluation_summary.json) · [Episodes](carla_1000_eval/retrace_h64/carla/20261129-205602/episode_metrics.csv) · [Settings](carla_1000_eval/retrace_h64/carla/20261129-205602/resolved_benchmark.yaml) |

All summary metrics were recomputed from the per-episode files. The combined CSV retains full precision and expresses rates as fractions. [Combined metrics](carla_1000_eval/full_carla_metrics.csv) · [Verification](carla_1000_eval/verification.json)
