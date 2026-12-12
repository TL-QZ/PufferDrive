"""Feed-forward discrete SAC for Drive. Launch with puffer-sac train <recipe.yaml>."""

import copy
import glob
import hashlib
import importlib
import itertools
import json
import math
import numbers
import os
import random
import shutil
import signal
import sys
import tempfile
import time
import uuid
import warnings
from collections import defaultdict
from collections.abc import Mapping
from contextlib import nullcontext, suppress
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote

import numpy as np
import torch
import torch.distributed as dist
from hydra import compose, initialize_config_dir
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from torch import nn
from torch.nn import functional as F
import yaml

import pufferlib
from pufferlib import pytorch, spaces
from pufferlib.config_schema import (
    normalize_sac_puffer_drive_config, validate_sac_puffer_drive_config,
)
from pufferlib.ocean.drive import binding
from pufferlib.ocean.drive.drive import compute_effective_road_obs_count, reward_coefficient_count
from pufferlib.ocean.torch import (
    Drive, DriveBackbone, drive_action_values, register_drive_action_table,
)

# The shared trainer installs an immediate-exit SIGINT handler at import.
interrupt_handler = signal.getsignal(signal.SIGINT)
try:
    from pufferlib import pufferl as ppo
finally:
    signal.signal(signal.SIGINT, interrupt_handler)


STATE_VERSION = 6
ACTOR_EXPORT_FORMAT = "pufferdrive-sac-actor"
ACTOR_EXPORT_VERSION = 1
DEFAULT_ENTROPY_FRACTION = 0.98
FINAL_OBSERVATIONS_INFO_KEY = "_pufferlib_final_observations"
DDP = nn.parallel.DistributedDataParallel
ROLLOUT_GROUPS = 3
ACTOR_Q_STD_FLOOR = 1e-6


def _is_finite_real(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


def _validate_return_estimator(config):
    if config["return_estimator"] not in ("n_step", "pql", "retrace"):
        raise ValueError("return_estimator must be n_step, pql or retrace")
    for key in ("pql_lambda", "retrace_lambda"):
        if not _is_finite_real(config[key]) or not 0 <= config[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    if config["pql_entropy_convention"] != "soft_each_return_endpoint":
        raise ValueError("PQL requires soft_each_return_endpoint")


class AdaptiveTargetEntropyController:
    STATE_VERSION = 2

    def __init__(
        self, initial_target_entropy, *, ema_decay, mean_threshold, std_threshold,
        decay_factor, required_count, force_decay_steps=None,
    ):
        self.initial_target_entropy = initial_target_entropy
        self.target_entropy = self.mean_entropy = initial_target_entropy
        self.variance = 0.0
        self.ema_decay = ema_decay
        self.mean_threshold = mean_threshold
        self.std_threshold = std_threshold
        self.decay_factor = decay_factor
        self.required_count = required_count
        self.force_decay_steps = force_decay_steps
        self.qualifying_count = self.decay_count = self.forced_decay_count = 0
        self.last_decay_agent_steps = 0

    @property
    def std_entropy(self):
        return math.sqrt(self.variance)

    def observe(self, entropy, agent_steps=None):
        delta = entropy - self.mean_entropy
        self.mean_entropy += (1 - self.ema_decay) * delta
        self.variance = self.ema_decay * (self.variance + (1 - self.ema_decay) * delta * delta)
        if (abs(self.mean_entropy - self.target_entropy) < self.mean_threshold
            and self.std_entropy <= self.std_threshold
        ):
            self.qualifying_count += 1

        qualified = self.qualifying_count >= self.required_count
        forced = (self.force_decay_steps is not None
            and agent_steps - self.last_decay_agent_steps >= self.force_decay_steps)
        if qualified or forced:
            self.target_entropy *= self.decay_factor
            self.qualifying_count = 0
            self.decay_count += 1
            self.forced_decay_count += int(forced and not qualified)
            if agent_steps is not None:
                self.last_decay_agent_steps = agent_steps
        return self.target_entropy

    def state_dict(self):
        return {"version": self.STATE_VERSION, **vars(self)}

    def load_state_dict(self, state):
        state = dict(state)
        version = state.pop("version", None)
        if version == 1:
            state.update(force_decay_steps=None, forced_decay_count=0, last_decay_agent_steps=0)
        elif version != self.STATE_VERSION:
            raise ValueError("Invalid adaptive target entropy state version")
        for key in ("initial_target_entropy", "ema_decay", "mean_threshold", "std_threshold",
            "decay_factor", "required_count", "force_decay_steps"):
            if state[key] != getattr(self, key):
                raise ValueError(f"Adaptive target entropy checkpoint disagrees on {key}")
        for key in ("target_entropy", "mean_entropy", "variance"):
            if not _is_finite_real(state[key]) or state[key] < 0:
                raise ValueError(f"Invalid adaptive target entropy checkpoint {key}")
        counters = (
            "qualifying_count", "decay_count", "forced_decay_count", "last_decay_agent_steps",
        )
        for key in counters:
            if type(state[key]) is not int or state[key] < 0:
                raise ValueError(f"Invalid adaptive target entropy checkpoint {key}")
        if (state["target_entropy"] > self.initial_target_entropy
            or state["qualifying_count"] >= self.required_count
            or state["forced_decay_count"] > state["decay_count"]
            or (self.force_decay_steps is None and state["forced_decay_count"])
        ):
            raise ValueError("Invalid adaptive target entropy checkpoint counters")
        for key in vars(self):
            setattr(self, key, state[key])


DEFAULT_CONFIG = dict(
    env="puffer_drive", device="cpu", seed=0, run_name="sac", batch_size="auto",
    minibatch_size=256, max_minibatch_size=256, update_epochs=1, bptt_horizon=2,
    return_estimator="n_step", pql_lambda=0.95,
    pql_entropy_convention="soft_each_return_endpoint", retrace_lambda=0.95,
    total_timesteps=None, lr_schedule_timesteps=None, gamma=0.99,
    learning_rate=3e-4, critic_learning_rate=3e-4, alpha_learning_rate=3e-4,
    optimizer="adam", adam_beta1=0.9, adam_beta2=0.999, adam_eps=1e-8, adam_weight_decay=0.0,
    max_grad_norm=None, amp=False, precision="float32", compile=False, compile_mode="default",
    compile_fullgraph=False, cpu_offload=True,
    initial_alpha=0.2, learn_alpha=True, critic_entropy_in_target=True, normalize_actor_q=False,
    actor_q_gap_cap=None, actor_q_gap_ema_beta=None, actor_q_gap_ema_initial=None,
    target_entropy=None, target_entropy_schedule="constant", target_entropy_ema_decay=0.999,
    target_entropy_mean_threshold=0.01, target_entropy_std_threshold=0.05,
    target_entropy_decay_factor=0.9, target_entropy_required_count=None,
    target_entropy_force_decay_steps=None,
    tau=0.005, torch_deterministic=False,
    anneal_lr=False, checkpoint_interval=50, final_model_name="final_model.pt",
    resume_state_path=None,
    fresh_run=False, log_collapse_diagnostics=False, log_pql16_diagnostics=False,
    experience_filter=None,
)

SAC_TRAIN_KEYS = frozenset(DEFAULT_CONFIG) - {"env"} | {"data_dir"}
SAC_EVALUATION_KEYS = frozenset({
    "evaluation_interval_epochs", "evaluation_interval_agent_steps", "evaluation_benchmarks",
})
DEFAULT_MINIBATCH_SIZE = 256
CHECKPOINT_ENV_KEYS = frozenset({
    "action_type",
    "dynamics_model",
    "goal_source",
    "goal_regen_mode",
    "num_goals",
    "min_goal_spacing",
    "max_goal_spacing",
    "obs_goal_lane_distance",
    "reward_conditioning",
    "reward_randomization",
    "trajectory_prediction_length",
    "num_trajectory_scaling_factors",
    "trajectory_scaling_factors",
    "obs_slots_boundary_n",
    "obs_slots_lane_n",
    "obs_boundary_stride",
    "obs_lane_stride",
    "obs_dropout_boundary",
    "obs_dropout_lane",
    "partner_blindness_duration_seconds",
    "partner_blindness_prob",
    "partner_blindness_trigger_prob",
    "phantom_braking_duration_seconds",
    "phantom_braking_prob",
    "phantom_braking_trigger_prob",
    "obs_slots_partners_n",
    "obs_slots_traffic_controls_n",
    "traffic_control_scope",
    "base_max_speed_mps", "obs_norm_speed_mps", "speed_conditioning",
    "traffic_lights_enabled", "stop_signs_enabled", "yield_signs_enabled",
})


def resolve_sac_batch_sizes(config, total_agents):
    horizon = config["bptt_horizon"]
    if type(horizon) is not int or horizon < 2:
        raise ValueError("train.bptt_horizon needs at least two receive columns")
    capacity = total_agents * horizon
    if config["batch_size"] not in ("auto", capacity):
        raise ValueError("train.batch_size must be auto or total_agents * bptt_horizon")
    logical = config["minibatch_size"]
    if logical == "auto":
        logical = min(DEFAULT_MINIBATCH_SIZE, total_agents * (horizon - 1))
    for size in (logical, config["max_minibatch_size"]):
        if type(size) is not int or size <= 0:
            raise ValueError("SAC minibatch sizes must be positive integers")
    return dict(config, batch_size=capacity, minibatch_size=logical)


def load_config(env_name="puffer_drive", config_dir=None, overrides=None, *, recipe=None, actor_only=False):
    """Compose a standalone recipe, or the small default Drive SAC configuration."""
    if env_name != "puffer_drive":
        raise ValueError(f"Drive SAC does not support {env_name!r}")
    config_dir = Path(config_dir or Path(__file__).parent / "config").resolve()
    config_name = f"{env_name}_sac"
    if recipe is not None:
        recipe = Path(recipe).expanduser().resolve(strict=True)
        config_dir, config_name = recipe.parent, recipe.name
    elif not (config_dir / f"{config_name}.yaml").is_file():
        base = OmegaConf.load(config_dir / "puffer_drive.yaml")
        base.vec.update(num_envs=ROLLOUT_GROUPS, batch_size="auto")
        base.train = {key: value for key, value in DEFAULT_CONFIG.items() if key != "env"}
        base.train.update(seed=42, total_timesteps=1_000_000,
            data_dir="experiments/puffer_drive_sac", evaluation_interval_epochs=None,
            evaluation_interval_agent_steps=None, evaluation_benchmarks="carla_fast")
        base.update(policy_name="DriveSAC", rnn_name=None, run_name="sac",
            no_model_upload=False, export_path=None, max_runs=4)
        search_ranges = {
            "learning_rate": (1e-4, 3e-4, 1e-3),
            "critic_learning_rate": (1e-4, 3e-4, 1e-3),
            "initial_alpha": (0.05, 0.2, 0.5),
            "tau": (0.001, 0.005, 0.02),
        }
        search = {key: dict(min=low, mean=mean, max=high, scale="auto",
            distribution="logit_normal" if key == "tau" else "log_normal")
            for key, (low, mean, high) in search_ranges.items()}
        base.sweep = dict(
            method="Random", metric="score", goal="maximize", downsample=5, train=search)
        base.controlled_exp = dict(train=dict(initial_alpha=dict(values=[0.1, 0.2]),
            tau=dict(values=[0.005, 0.01])))
        base.profile = dict(total_timesteps=20000)
        base.autotune = dict(max_envs=32, model_forward_s=0.0, max_env_ram_gb=16,
            max_batch_vram_gb=0.05, time_per_test=2)
        ConfigStore.instance().store(name=config_name, node=base)
    cli = sys.argv[1:] if overrides is None else list(overrides)
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name=config_name, overrides=cli)
    args = OmegaConf.to_container(cfg, resolve=True, enum_to_str=True, throw_on_missing=True)
    args.setdefault("rnn", {})
    unknown = args["train"].keys() - SAC_TRAIN_KEYS - SAC_EVALUATION_KEYS
    if unknown and not actor_only:
        raise ValueError(f"Unknown SAC training settings: {sorted(unknown)}")
    return args


def _backbone(env, config):
    if config["action_type"] != "discrete" or config["shared_network"]:
        raise ValueError("Drive SAC needs a discrete actor and independent critic backbones")
    settings = {key: value for key, value in config.items()
        if key not in ("action_type", "shared_network")
        and not key.startswith(("actor_", "critic_"))}
    return DriveBackbone(env=env, ego_dim=env.ego_features, **settings)


def _action_head(input_size, action_count, config, network, output_std):
    layers = []
    hidden_size = config[f"{network}_hidden_size"]
    for _ in range(config[f"{network}_num_layers"]):
        layers.append(pytorch.layer_init(nn.Linear(input_size, hidden_size)))
        if config.get(f"{network}_head_layer_norm", False):
            layers.append(nn.LayerNorm(hidden_size))
        layers.append(nn.ReLU())
        input_size = hidden_size
    layers.append(pytorch.layer_init(nn.Linear(input_size, action_count), std=output_std))
    return nn.Sequential(*layers)


class DriveSAC(nn.Module):
    discrete_actions_to_continuous = Drive.discrete_actions_to_continuous
    discrete_probs_to_continuous_mean = Drive.discrete_probs_to_continuous_mean
    pool_slot_counts = Drive.pool_slot_counts
    is_continuous = False

    def __init__(self, env, **config):
        super().__init__()
        register_drive_action_table(self, env)
        self.action_count = self.action_table.shape[0]
        self.ego_dim = env.ego_features
        self.actor_backbone = _backbone(env, config)
        self.actor_head = _action_head(
            self.actor_backbone.out_dim, self.action_count, config, "actor", 0.01)

    def forward(self, observations):
        return self.actor_head(self.actor_backbone(observations, self.ego_dim))

    def forward_eval(self, observations, state=None):
        return self(observations), None


class DriveSACCritic(nn.Module):
    def __init__(self, env, **config):
        super().__init__()
        longitudinal, lateral = drive_action_values(env)
        action_count = len(longitudinal) * len(lateral)
        self.ego_dim = env.ego_features
        self.q1_backbone = _backbone(env, config)
        self.q2_backbone = _backbone(env, config)
        self.q1_head = _action_head(self.q1_backbone.out_dim, action_count, config, "critic", 1.0)
        self.q2_head = _action_head(self.q2_backbone.out_dim, action_count, config, "critic", 1.0)

    def forward(self, observations):
        q1 = self.q1_head(self.q1_backbone(observations, self.ego_dim))
        q2 = self.q2_head(self.q2_backbone(observations, self.ego_dim))
        return q1, q2


NEAR_DETERMINISTIC_PROBABILITY = 0.99


class SACCollapseDiagnostics:
    """Accumulate device-side statistics for one SAC logging interval."""

    _ACTOR_GRAD = 0
    _ACTOR_CLIP = 1
    _CRITIC_GRAD = 2
    _CRITIC_CLIP = 3
    _MAX_ACTION_PROBABILITY = 4
    _NEAR_DETERMINISTIC = 5
    _LOGIT_RANGE = 6
    _Q_ACTION_GAP_OVER_ALPHA = 7
    _ABS_TD_ERROR = 8
    _ENTROPY_UPDATE_MEAN = 9
    _ACTOR_Q_CAPPED = 10
    _METRIC_COUNT = 11

    _METRICS = (
        (_ACTOR_GRAD, "actor/grad_norm_mean", "actor/grad_norm_max", None),
        (_ACTOR_CLIP, "actor/grad_clip_fraction", None, None),
        (_CRITIC_GRAD, "critic/grad_norm_mean", "critic/grad_norm_max", None),
        (_CRITIC_CLIP, "critic/grad_clip_fraction", None, None),
        (_MAX_ACTION_PROBABILITY, "policy/max_action_probability_mean", None, None),
        (_NEAR_DETERMINISTIC, "policy/near_deterministic_fraction", None, None),
        (_LOGIT_RANGE, "policy/logit_range_mean", "policy/logit_range_max", None),
        (_Q_ACTION_GAP_OVER_ALPHA, "policy/q_action_gap_over_alpha_mean",
         "policy/q_action_gap_over_alpha_max", None),
        (_ABS_TD_ERROR, "critic/abs_td_error_mean", "critic/abs_td_error_max", None),
        (_ENTROPY_UPDATE_MEAN, None, None, "entropy_update_mean_min"),
        (_ACTOR_Q_CAPPED, "policy/q_gap_cap_fraction", None, None),
    )

    def __init__(self, device):
        self.device = torch.device(device)
        self.sums = torch.zeros(self._METRIC_COUNT, device=self.device, dtype=torch.float64)
        self.counts = torch.zeros_like(self.sums)
        self.maxima = torch.full_like(self.sums, -torch.inf)
        self.minima = torch.full_like(self.sums, torch.inf)

    @torch.no_grad()
    def add_policy(self, logits, probabilities, minimum_q, alpha, capped_rows=None):
        """Add row-weighted policy statistics from an existing forward pass."""
        logits = logits.detach().float()
        probabilities = probabilities.detach().float()
        minimum_q = minimum_q.detach().float()
        maximum_probability = probabilities.amax(dim=-1)
        near_deterministic = maximum_probability >= NEAR_DETERMINISTIC_PROBABILITY
        near_deterministic = near_deterministic.to(torch.float32)
        logit_range = logits.amax(dim=-1) - logits.amin(dim=-1)
        top_q = torch.topk(minimum_q, k=2, dim=-1).values
        q_gap_over_alpha = (top_q[:, 0] - top_q[:, 1]) / alpha.detach()

        values = (
            maximum_probability,
            near_deterministic,
            logit_range,
            q_gap_over_alpha,
        )
        policy_slice = slice(self._MAX_ACTION_PROBABILITY, self._Q_ACTION_GAP_OVER_ALPHA + 1)
        batch_sums = torch.stack(tuple(value.sum(dtype=torch.float64) for value in values))
        row_count = maximum_probability.numel()
        if capped_rows is not None:
            self.sums[self._ACTOR_Q_CAPPED].add_(capped_rows.sum(dtype=torch.float64))
            self.counts[self._ACTOR_Q_CAPPED].add_(row_count)
        self.sums[policy_slice].add_(batch_sums)
        self.counts[policy_slice].add_(row_count)
        self.maxima[self._LOGIT_RANGE].copy_(torch.maximum(
            self.maxima[self._LOGIT_RANGE], logit_range.max().to(torch.float64),
        ))
        self.maxima[self._Q_ACTION_GAP_OVER_ALPHA].copy_(torch.maximum(
            self.maxima[self._Q_ACTION_GAP_OVER_ALPHA], q_gap_over_alpha.max().to(torch.float64),
        ))

    @torch.no_grad()
    def add_td_errors(self, q1, q2, targets):
        """Aggregate absolute TD errors from both critics on replay actions."""
        q1_error = (q1.detach().float() - targets.detach().float()).abs()
        q2_error = (q2.detach().float() - targets.detach().float()).abs()
        error_sum = q1_error.sum(dtype=torch.float64) + q2_error.sum(dtype=torch.float64)
        error_max = torch.maximum(q1_error.max(), q2_error.max()).to(torch.float64)
        self.sums[self._ABS_TD_ERROR].add_(error_sum)
        self.counts[self._ABS_TD_ERROR].add_(2 * q1_error.numel())
        self.maxima[self._ABS_TD_ERROR].copy_(torch.maximum(
            self.maxima[self._ABS_TD_ERROR], error_max,
        ))

    @torch.no_grad()
    def add_grad_norm(self, network, preclip_norm, max_grad_norm):
        """Record the norm returned by clip_grad_norm_ before clipping."""
        if network == "actor":
            norm_index, clip_index = self._ACTOR_GRAD, self._ACTOR_CLIP
        elif network == "critic":
            norm_index, clip_index = self._CRITIC_GRAD, self._CRITIC_CLIP
        else:
            raise ValueError(f"Unknown SAC diagnostic network: {network}")
        norm = preclip_norm.detach().to(dtype=torch.float64)
        clipped = (preclip_norm.detach() > max_grad_norm).to(dtype=torch.float64)
        self.sums[norm_index].add_(norm)
        self.counts[norm_index].add_(1)
        self.maxima[norm_index].copy_(torch.maximum(self.maxima[norm_index], norm))
        self.sums[clip_index].add_(clipped)
        self.counts[clip_index].add_(1)

    @torch.no_grad()
    def add_entropy_update_mean(self, entropy_update_mean):
        """Track the minimum rank-local mean entropy across logical updates."""
        value = entropy_update_mean.detach().to(dtype=torch.float64)
        index = self._ENTROPY_UPDATE_MEAN
        self.minima[index].copy_(torch.minimum(self.minima[index], value))
        self.counts[index].add_(1)

    @torch.no_grad()
    def reset(self):
        self.sums.zero_()
        self.counts.zero_()
        self.maxima.fill_(-torch.inf)
        self.minima.fill_(torch.inf)

    @torch.no_grad()
    def reduce_and_reset(self, *, distributed=False):
        """Reduce a packed interval and transfer its result to host once."""
        packed = torch.stack((self.sums, self.counts, self.maxima, self.minima))
        if distributed:
            # Sum/count, max, and min use distinct reduction operators. Each call
            # carries all metrics in one small fixed-size device tensor.
            dist.all_reduce(packed[:2], op=dist.ReduceOp.SUM)
            dist.all_reduce(packed[2], op=dist.ReduceOp.MAX)
            dist.all_reduce(packed[3], op=dist.ReduceOp.MIN)

        host_values = packed.cpu().tolist()
        sums, counts, maxima, minima = host_values
        logs = {}
        for index, mean_name, max_name, min_name in self._METRICS:
            count = counts[index]
            if count == 0:
                continue
            if mean_name is not None:
                logs[f"diagnostics/{mean_name}"] = sums[index] / count
            if max_name is not None:
                logs[f"diagnostics/{max_name}"] = maxima[index]
            if min_name is not None:
                logs[f"diagnostics/{min_name}"] = minima[index]

        self.reset()
        return logs


def _resolve_resume_state_path(config, load_model_path=None, load_id=None):
    state_path = config.get("resume_state_path")
    if sum(value is not None for value in (state_path, load_model_path, load_id)) > 1:
        raise ValueError("Choose one of resume_state_path, load_model_path or load_id")
    if load_model_path == "latest":
        raise ValueError("Set load_model_path to a specific SAC actor checkpoint")
    if state_path or load_model_path or load_id or config.get("fresh_run", False):
        return state_path, False
    auto_path = Path(config["data_dir"]) / "trainer_state.pt"
    return (str(auto_path), True) if auto_path.is_file() else (None, False)


def _restore_checkpoint_architecture(args, source_path, ppo):
    source, _ = ppo.drive_benchmark.load_checkpoint_architecture(
        dict(args, load_model_path=source_path))
    if source["policy_name"] != "DriveSAC" or source["rnn_name"] is not None:
        raise ValueError("Expected a feed-forward DriveSAC checkpoint")
    for key in ("policy", "rnn", "policy_name", "rnn_name"):
        args[key] = source[key]
    env = source["env"]
    args["env"].update({key: env[key] for key in CHECKPOINT_ENV_KEYS & env.keys()})


def _load_actor_weights(actor, path, device, ppo):
    state = torch.load(path, map_location=device, weights_only=True)
    actor.load_state_dict(ppo.clean_policy_state_dict(state))


def _evaluation_checkpoint_candidate(result):
    if not isinstance(result, dict) or not result.get("episodes"):
        return None
    summary = result.get("summary") or {}
    means = summary.get("metrics_mean", {})
    score = means.get("puffer_score")
    count = summary.get("num_episodes", len(result["episodes"]))
    if not _is_finite_real(score) or not isinstance(count, numbers.Integral) or count <= 0:
        return None
    metrics = {key: value if isinstance(value, bool) else float(value)
        for key, value in means.items() if isinstance(value, bool) or _is_finite_real(value)}
    snapshot = dict(num_episodes=int(count), metrics_mean=metrics)
    if isinstance(summary.get("num_scenarios"), numbers.Integral):
        snapshot["num_scenarios"] = int(summary["num_scenarios"])
    return dict(score=float(score), summary=snapshot)


def _save_raw_actor_state(actor, actor_path):
    temporary = actor_path.with_name(f".{actor_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(actor.state_dict(), temporary)
        temporary.replace(actor_path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_json(json_path, value):
    temporary = json_path.with_name(f".{json_path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with temporary.open("w") as stream:
            json.dump(value, stream, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(json_path)
    finally:
        temporary.unlink(missing_ok=True)


def _portable_actor_config(source):
    if source["policy_name"] != "DriveSAC" or source["rnn_name"] is not None:
        raise ValueError("Expected a feed-forward DriveSAC checkpoint")
    env = {key: value for key, value in source["env"].items() if key != "map_dir"}
    return dict(artifact_format=ACTOR_EXPORT_FORMAT, artifact_version=ACTOR_EXPORT_VERSION,
        policy_name="DriveSAC", rnn_name=None, rnn={}, policy=source["policy"], env=env)


def _build_portable_actor(config):
    if (config.get("artifact_format") != ACTOR_EXPORT_FORMAT
        or config.get("artifact_version") != ACTOR_EXPORT_VERSION
        or config.get("policy_name") != "DriveSAC" or config["rnn_name"] is not None
    ):
        raise ValueError("Unrecognized portable DriveSAC actor")
    env = config["env"]
    dynamics = {"classic": binding.DYNAMICS_MODEL_CLASSIC, "jerk": binding.DYNAMICS_MODEL_JERK}
    actor_env = SimpleNamespace(
        dynamics_model=env["dynamics_model"], dynamics_model_flag=dynamics[env["dynamics_model"]],
        ego_features=binding.EGO_FEATURES,
        num_reward_coefs=reward_coefficient_count(
            env["reward_conditioning"], env.get("speed_conditioning", "base_max_speed_mps" in env)),
        goal_dim=env["num_goals"] * binding.GOAL_FEATURES,
        obs_slots_partners_n=env["obs_slots_partners_n"], partner_features=binding.PARTNER_FEATURES,
        obs_slots_lane_kept=compute_effective_road_obs_count(
            env["obs_slots_lane_n"], env["obs_dropout_lane"]),
        lane_features=binding.LANE_FEATURES,
        obs_slots_boundary_kept=compute_effective_road_obs_count(
            env["obs_slots_boundary_n"], env["obs_dropout_boundary"]),
        boundary_features=binding.BOUNDARY_FEATURES,
        obs_slots_traffic_controls_n=env["obs_slots_traffic_controls_n"],
        traffic_control_features=binding.TRAFFIC_CONTROL_FEATURES,
    )
    return DriveSAC(actor_env, **config["policy"])


def load_export(path, device="cpu"):
    path = Path(path)
    config = yaml.safe_load((path / "config.yaml").read_text())
    actor = _build_portable_actor(config).to(device=device, dtype=torch.float32)
    _load_actor_weights(actor, path / "actor.pt", device, ppo)
    return actor.eval()


def export(args=None, env_name="puffer_drive", path=None, silent=False):
    args = load_config(env_name) if args is None else args
    source, _ = ppo.drive_benchmark.load_checkpoint_architecture(args)
    model = Path(args["load_model_path"]).resolve()
    destination = Path(path or args.get("export_path") or model.with_name(
        f"{model.stem}_portable_actor")).expanduser().resolve()
    if destination == Path(ppo.drive_benchmark.resolve_run_dir(model)):
        raise ValueError("Choose a separate directory for the portable actor")
    config = _portable_actor_config(source)
    actor = _build_portable_actor(config)
    _load_actor_weights(actor, model, "cpu", ppo)
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination) as temporary:
        staged = Path(temporary)
        (staged / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        torch.save(actor.state_dict(), staged / "actor.pt")
        os.link(staged / "config.yaml", destination / "config.yaml")
        try:
            os.link(staged / "actor.pt", destination / "actor.pt")
        except BaseException:
            (destination / "config.yaml").unlink()
            raise
    if not silent:
        print(f"Saved portable SAC actor to {destination}")
    return str(destination)


def load_policy(args, vecenv, env_name="puffer_drive"):
    if env_name != "puffer_drive" or args.get("rnn_name") is not None:
        raise ValueError("Expected a feed-forward DriveSAC policy")
    device = ppo.torch_device(args["train"]["device"])
    actor = DriveSAC(vecenv.driver_env, **args["policy"]).to(device=device, dtype=torch.float32)
    if args.get("load_model_path") is not None:
        _load_actor_weights(actor, args["load_model_path"], device, ppo)
    return actor


class SACNeptuneLogger(ppo.NeptuneLogger):
    def upload_model(self, model_path):
        config_path = Path(ppo.drive_benchmark.resolve_run_dir(model_path)) / "config.yaml"
        self.neptune["sac/model"].upload(str(model_path))
        self.neptune["sac/config"].upload(str(config_path))


def _source_model_name(config):
    name = config.get("train", {}).get("final_model_name")
    if name is None:
        return None
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Expected a relative final_model_name in the source config")
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("final_model_name must stay inside the artifact")
    return path


def download_model(args):
    load_id = args["load_id"]
    providers = [name for name in ("wandb", "neptune") if args.get(name)]
    if len(providers) != 1 or not isinstance(load_id, str) or not load_id.strip():
        raise ValueError("Remote actor loading needs a run ID and exactly one tracking service")
    root = Path(args.get("train", args)["data_dir"]) / "artifacts"
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="remote-model-", dir=root))
    if providers[0] == "wandb":
        import wandb

        api = wandb.Api()
        run = f"{args['wandb_project']}/{load_id}"
        artifact = api.artifact(f"{run}:latest", type="model")
        directory = Path(artifact.download(root=str(directory)))
        config_path = directory / "config.yaml"
        if not config_path.is_file():
            config_path.write_text(yaml.safe_dump(dict(api.run(run).config), sort_keys=False))
        model_name = _source_model_name(yaml.safe_load(config_path.read_text()))
        if model_name is None:
            candidates = list(directory.rglob("*.pt"))
            if len(candidates) != 1:
                raise ValueError("The artifact needs one actor or an explicit final_model_name")
            model = candidates[0]
        else:
            model = directory / model_name
            if not model.is_file():
                model = directory / model_name.name
            if not model.is_file():
                raise FileNotFoundError(model)
        if model.parent != directory:
            shutil.copyfile(config_path, model.parent / "config.yaml")
        return str(model)

    import neptune

    run = neptune.init_run(project=f"{args['neptune_name']}/{args['neptune_project']}",
        with_id=load_id, mode="read-only", capture_hardware_metrics=False,
        capture_stdout=False, capture_stderr=False, capture_traceback=False)
    try:
        config_path = directory / "config.yaml"
        run["sac/config"].download(destination=str(config_path))
        model_name = _source_model_name(yaml.safe_load(config_path.read_text()))
        model = directory / (model_name.name if model_name else "model.pt")
        run["sac/model"].download(destination=str(model))
        return str(model)
    finally:
        run.stop()


def _download_remote_model(args, global_rank, world_size):
    if world_size == 1:
        return download_model(args)
    result = [None, None]
    if global_rank == 0:
        try:
            result[0] = download_model(args)
        except Exception as error:
            result[1] = f"{type(error).__name__}: {error}"
    dist.broadcast_object_list(result, src=0)
    if result[1] is not None:
        raise RuntimeError(f"Remote model download failed: {result[1]}")
    return result[0]


def eval(env_name="puffer_drive", args=None, benchmark_names=None):
    """Build the SAC actor, then use the shared Drive benchmark evaluator."""
    if env_name != "puffer_drive":
        raise NotImplementedError(f"Drive SAC evaluation is not configured for {env_name!r}")
    args = copy.deepcopy(load_config(env_name) if args is None else args)
    eval_config = args["eval"]
    model_path = args.get("load_model_path")
    load_id = args.get("load_id")
    if model_path is not None and load_id is not None:
        raise pufferlib.APIUsageError(
            "Choose one SAC eval model source: load_model_path or load_id"
        )
    if model_path is None and load_id is None:
        raise pufferlib.APIUsageError("SAC eval requires load_model_path or load_id")
    if load_id is not None:
        model_path = _download_remote_model(args, global_rank=0, world_size=1)
        args["load_model_path"] = model_path
    if model_path == "latest":
        raise pufferlib.APIUsageError(
            "SAC eval requires an explicit local load_model_path checkpoint"
        )

    _restore_checkpoint_architecture(args, model_path, ppo)
    if args["policy"].get("action_type") != "discrete":
        raise ValueError("SAC eval requires policy.action_type=discrete")
    if args["policy"].get("shared_network") is not False:
        raise ValueError("SAC eval requires policy.shared_network=false")

    selected_benchmarks = (
        benchmark_names if benchmark_names is not None else eval_config["benchmarks"]
    )
    environment_config, benchmarks = ppo.drive_benchmark.load_benchmark_config(
        eval_config["benchmark_config"], selected_benchmarks
    )
    actor_args = ppo.drive_benchmark.build_benchmark_args(
        args, benchmarks[0], environment_config
    )
    actor_args["env"].update(
        num_agents=1,
        min_agents_per_env=1,
        max_agents_per_env=1,
        num_maps=1,
    )
    actor_args["vec"].update(
        backend="Serial",
        num_envs=1,
        num_workers=1,
        batch_size=1,
    )
    actor_vecenv = ppo.load_env(
        env_name, actor_args, seed=actor_args["vec"].get("seed")
    )
    try:
        policy = load_policy(actor_args, actor_vecenv, env_name)
    finally:
        actor_vecenv.close()

    return ppo.eval(
        env_name=env_name,
        args=args,
        policy=policy,
        benchmark_names=benchmark_names,
    )


def _normalize_experience_filter_config(value):
    """Return the supported opt-in filter settings, or None when disabled."""
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise ValueError("experience_filter must be a mapping or None")
    allowed = {"enabled", "score", "apply_to", "threshold_mode", "ewma_beta", "threshold_scale"}
    unknown = set(value) - allowed
    if unknown:
        raise ValueError("Unsupported experience_filter fields: " + ", ".join(sorted(unknown)))
    if not isinstance(value.get("enabled", True), bool):
        raise ValueError("experience_filter.enabled must be a boolean")
    enabled = value.get("enabled", True)
    if value.get("score", "twin_max_abs_td_error") != "twin_max_abs_td_error":
        raise ValueError("experience_filter.score must be 'twin_max_abs_td_error'")
    apply_to = value.get("apply_to", "actor_critic")
    if apply_to not in ("actor_critic", "critic"):
        raise ValueError("experience_filter.apply_to must be 'actor_critic' or 'critic'")
    if value.get("threshold_mode", "ewma_max") != "ewma_max":
        raise ValueError("experience_filter.threshold_mode must be 'ewma_max'")
    beta = value.get("ewma_beta", 0.25)
    scale = value.get("threshold_scale", 0.01)
    if not _is_finite_real(beta) or not 0 < float(beta) <= 1:
        raise ValueError("experience_filter.ewma_beta must be in (0, 1]")
    if not _is_finite_real(scale) or float(scale) < 0:
        raise ValueError("experience_filter.threshold_scale must be nonnegative")
    if not enabled:
        return None
    return {
        "enabled": True, "score": "twin_max_abs_td_error", "apply_to": apply_to,
        "threshold_mode": "ewma_max", "ewma_beta": float(beta),
        "threshold_scale": float(scale),
    }


def _validate_filter_forward(module, role):
    stateful_layers = (torch.nn.modules.batchnorm._BatchNorm, torch.nn.modules.dropout._DropoutNd)
    found = [
        type(layer).__name__ for layer in module.modules()
        if isinstance(layer, stateful_layers)
    ]
    if found:
        raise ValueError(
            f"experience_filter requires a state-free {role} forward; found {', '.join(found)}"
        )


class _ExperienceFilter:
    """Shared EMA threshold and row counters for distributed SAC updates."""

    VERSION = 2
    COUNTERS = (
        "candidate_count", "retained_count", "filtered_count", "empty_batches",
        "local_empty_ranks", "critic_steps", "actor_rows", "actor_steps",
        "alpha_steps", "target_steps",
    )

    def __init__(self, config, device):
        self.config = config
        self.device = device
        self.distributed = dist.is_initialized()
        self.ema_max = None
        self.scoring_batches = 0
        self.last_current_max = None
        self.last_threshold = None
        self.cumulative = self._counters()
        self.cycle = self._counters()
        self.actor_metric_history_complete = True

    @classmethod
    def _counters(cls):
        return dict.fromkeys(cls.COUNTERS, 0)

    def begin_cycle(self):
        self.cycle = self._counters()

    def select(self, scores):
        scores = scores.detach().to(self.device, dtype=torch.float32).reshape(-1)
        finite = (torch.isfinite(scores) & (scores >= 0)).all().to(torch.int32)
        if self.distributed:
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError("SAC TD-error scores must be finite and nonnegative")

        current_max = scores.max() if scores.numel() else scores.new_zeros(())
        if self.distributed:
            dist.all_reduce(current_max, op=dist.ReduceOp.MAX)
        beta = self.config["ewma_beta"]
        if self.ema_max is None:
            ema_max = current_max
        else:
            previous_ema = current_max.new_tensor(self.ema_max)
            ema_max = beta * current_max + (1.0 - beta) * previous_ema
        threshold = self.config["threshold_scale"] * ema_max
        keep = scores >= threshold
        local_retained = int(keep.sum().item())
        counts = torch.tensor(
            [scores.numel(), local_retained, scores.numel() - local_retained,
             int(local_retained == 0)],
            device=self.device, dtype=torch.int64,
        )
        if self.distributed:
            dist.all_reduce(counts, op=dist.ReduceOp.SUM)
        candidates, retained, filtered, empty_ranks = (int(value) for value in counts.tolist())
        rows = {
            "candidate_count": candidates, "retained_count": retained,
            "filtered_count": filtered, "empty_batches": int(retained == 0),
            "local_empty_ranks": empty_ranks,
        }
        for name, value in rows.items():
            self.cumulative[name] += value
            self.cycle[name] += value
        self.ema_max = float(ema_max.item())
        self.last_current_max = float(current_max.item())
        self.last_threshold = float(threshold.item())
        self.scoring_batches += 1
        return keep, {**rows, "current_max": self.last_current_max,
                      "ema_max": self.ema_max, "threshold": self.last_threshold}

    def mark_critic_step(self):
        self._mark("critic_steps")

    def mark_actor_step(self, rows):
        for counters in (self.cumulative, self.cycle):
            counters["actor_rows"] += rows
            counters["actor_steps"] += 1

    def mark_alpha_step(self):
        self._mark("alpha_steps")

    def mark_target_step(self):
        self._mark("target_steps")

    def _mark(self, name):
        self.cumulative[name] += 1
        self.cycle[name] += 1

    def metrics(self):
        cycle_candidates = self.cycle["candidate_count"]
        total_candidates = self.cumulative["candidate_count"]
        out = {
            "filter/ewma_beta": self.config["ewma_beta"],
            "filter/threshold_scale": self.config["threshold_scale"],
            "filter/scoring_batches": self.scoring_batches,
            "filter/current_max": self.last_current_max,
            "filter/ema_max": self.ema_max,
            "filter/threshold": self.last_threshold,
            "filter/actor_metric_history_complete": self.actor_metric_history_complete,
        }
        for prefix, counters, candidates in (
            ("filter/", self.cycle, cycle_candidates),
            ("filter/cumulative_", self.cumulative, total_candidates),
        ):
            for name in ("candidate_count", "retained_count", "filtered_count", "empty_batches",
                         "local_empty_ranks", "actor_rows"):
                out[prefix + name] = counters[name]
            out[prefix + "update_steps"] = counters["critic_steps"]
            out[prefix + "retained_fraction"] = (
                counters["retained_count"] / candidates if candidates else 0.0
            )
            out[prefix + "filtered_fraction"] = (
                counters["filtered_count"] / candidates if candidates else 0.0
            )
        return out

    def state_dict(self):
        return {
            "version": self.VERSION, "config": dict(self.config),
            "ema_initialized": self.ema_max is not None, "ema_max": self.ema_max,
            "scoring_batches": self.scoring_batches,
            "last_current_max": self.last_current_max, "last_threshold": self.last_threshold,
            "cumulative": dict(self.cumulative), "cycle": dict(self.cycle),
            "actor_metric_history_complete": self.actor_metric_history_complete,
        }

    def validate_state_dict(self, state):
        version = state.get("version") if isinstance(state, Mapping) else None
        if (not isinstance(version, int) or isinstance(version, bool)
                or version not in (1, self.VERSION) or state.get("config") != self.config):
            raise ValueError("Incompatible SAC experience-filter checkpoint state")
        if version == 1 and self.config["apply_to"] != "critic":
            raise ValueError("Legacy experience-filter state requires apply_to='critic'")
        initialized = state.get("ema_initialized")
        ema_max = state.get("ema_max")
        batches = state.get("scoring_batches")
        if (not isinstance(batches, int) or isinstance(batches, bool) or batches < 0
                or not isinstance(initialized, bool) or initialized != (batches > 0)):
            raise ValueError("Invalid SAC experience-filter EMA state")
        if initialized and (not _is_finite_real(ema_max) or ema_max < 0):
            raise ValueError("Invalid SAC experience-filter EMA value")
        for name in ("last_current_max", "last_threshold"):
            value = state.get(name)
            if batches == 0 and value is not None:
                raise ValueError("Uninitialized SAC experience-filter metrics must be empty")
            if batches and (not _is_finite_real(value) or value < 0):
                raise ValueError(f"Invalid SAC experience-filter {name}")
        normalized = {}
        for key in ("cumulative", "cycle"):
            saved = state.get(key)
            names = self.COUNTERS if version == self.VERSION else self.COUNTERS[:6]
            if not isinstance(saved, Mapping) or set(saved) != set(names):
                raise ValueError(f"Invalid SAC experience-filter {key} counters")
            counters = self._counters()
            counters.update(saved)
            if any(not isinstance(value, int) or isinstance(value, bool) or value < 0
                   for value in counters.values()):
                raise ValueError(f"Invalid SAC experience-filter {key} counters")
            if (counters["retained_count"] + counters["filtered_count"]
                    != counters["candidate_count"]):
                raise ValueError(f"Inconsistent SAC experience-filter {key} row counts")
            if (counters["critic_steps"] > counters["candidate_count"]
                    or counters["actor_rows"] < counters["actor_steps"]
                    or counters["actor_steps"] > counters["candidate_count"]
                    or counters["alpha_steps"] > counters["actor_steps"]
                    or counters["target_steps"] > counters["candidate_count"]):
                raise ValueError(f"Invalid SAC experience-filter {key} update counts")
            actor_limit = (
                counters["retained_count"] if self.config["apply_to"] == "actor_critic"
                else counters["candidate_count"]
            )
            if counters["actor_rows"] > actor_limit:
                raise ValueError(f"Invalid SAC experience-filter {key} actor rows")
            normalized[key] = counters
        for name in self.COUNTERS:
            if normalized["cycle"][name] > normalized["cumulative"][name]:
                raise ValueError(f"SAC experience-filter cycle counter exceeds cumulative: {name}")
        if (normalized["cumulative"]["candidate_count"] < batches
                or normalized["cumulative"]["critic_steps"] > batches
                or normalized["cumulative"]["empty_batches"] > batches):
            raise ValueError("SAC experience-filter counters exceed scoring batches")
        history = (
            state.get("actor_metric_history_complete", False)
            if version == self.VERSION else False
        )
        if not isinstance(history, bool):
            raise ValueError("Invalid SAC experience-filter metric history flag")
        return {
            **state, "version": self.VERSION,
            "ema_max": float(ema_max) if initialized else None,
            "last_current_max": state.get("last_current_max"),
            "last_threshold": state.get("last_threshold"), **normalized,
            "actor_metric_history_complete": history,
        }

    def restore(self, state):
        self.ema_max = state["ema_max"]
        self.scoring_batches = state["scoring_batches"]
        self.last_current_max = state.get("last_current_max")
        self.last_threshold = state.get("last_threshold")
        self.cumulative = dict(state["cumulative"])
        self.cycle = dict(state["cycle"])
        self.actor_metric_history_complete = state["actor_metric_history_complete"]


class PuffeSAC:
    """Discrete SAC over three FIFO groups of fixed agent-slot rows."""

    def __init__(self, config, vecenvs, policy, critic, logger=None, *, reset_env=True):
        self.vecenvs = vecenvs
        if len(vecenvs) != ROLLOUT_GROUPS or any(
            group.num_agents != vecenvs[0].num_agents or group.agents_per_batch != group.num_agents
            for group in vecenvs
        ):
            raise ValueError("Supply three equal vector groups, each returning all its slots per receive")
        vecenv = vecenvs[0]
        self.group_rows = vecenv.num_agents
        self.total_agents = ROLLOUT_GROUPS * self.group_rows
        if config is None:
            raise ValueError("Supply a SAC training config dictionary")
        if not isinstance(config.get("log_collapse_diagnostics", False), bool):
            raise ValueError("log_collapse_diagnostics must be a boolean")
        if not isinstance(config.get("log_pql16_diagnostics", False), bool):
            raise ValueError("log_pql16_diagnostics must be a boolean")

        config = {**DEFAULT_CONFIG, **config}
        config["experience_filter"] = _normalize_experience_filter_config(
            config.get("experience_filter")
        )
        if config["experience_filter"] is not None:
            _validate_filter_forward(critic, "critic")
            if config["experience_filter"]["apply_to"] == "actor_critic":
                _validate_filter_forward(policy, "actor")
        config = resolve_sac_batch_sizes(config, self.total_agents)
        _validate_return_estimator(config)
        if "data_dir" not in config or not config["data_dir"]:
            raise ValueError("SAC requires an explicit data_dir")
        supported_config = DEFAULT_CONFIG.keys() | {"action_count", "data_dir"}
        if set(config) - supported_config:
            raise ValueError(
                "Unsupported SAC config fields; use DEFAULT_CONFIG plus action_count and data_dir"
            )
        for key in ("action_count", "total_timesteps", "update_epochs"):
            if (not isinstance(config[key], int) or isinstance(config[key], bool)
                    or config[key] <= 0):
                raise ValueError(f"{key} must be a positive integer")
        schedule_timesteps = config["lr_schedule_timesteps"]
        if schedule_timesteps is None:
            schedule_timesteps = config["total_timesteps"]
        elif type(schedule_timesteps) is not int or schedule_timesteps <= 0:
            raise ValueError("lr_schedule_timesteps must be a positive integer or None")
        if not isinstance(config["normalize_actor_q"], bool):
            raise ValueError("normalize_actor_q must be a boolean")
        cap = config["actor_q_gap_cap"]
        if cap is not None and (type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0):
            raise ValueError("actor_q_gap_cap must be a finite positive number or null")
        beta = config["actor_q_gap_ema_beta"]
        initial = config["actor_q_gap_ema_initial"]
        if initial is not None and (beta is None or type(initial) not in (int, float)
                                    or not math.isfinite(initial) or initial < 0):
            raise ValueError("actor_q_gap_ema_initial requires EMA capping and a finite nonnegative value")
        if beta is not None:
            if type(beta) not in (int, float) or not 0 <= beta < 1:
                raise ValueError("actor_q_gap_ema_beta must be in [0, 1) or null")
            if cap is not None or config["normalize_actor_q"]:
                raise ValueError("EMA capping requires raw actor Q and no fixed actor_q_gap_cap")
        checkpoint_interval = config["checkpoint_interval"]
        if checkpoint_interval is not None and (
                not isinstance(checkpoint_interval, int) or isinstance(checkpoint_interval, bool)
                or checkpoint_interval <= 0):
            raise ValueError("checkpoint_interval must be a positive integer or None")
        if config["action_count"] < 2:
            raise ValueError("Require action_count >= 2")
        if not isinstance(config["learn_alpha"], bool):
            raise ValueError("learn_alpha must be a boolean")
        if not isinstance(config["critic_entropy_in_target"], bool):
            raise ValueError("critic_entropy_in_target must be a boolean")
        if config["target_entropy_schedule"] not in ("constant", "adaptive"):
            raise ValueError("target_entropy_schedule must be 'constant' or 'adaptive'")
        force_decay_steps = config["target_entropy_force_decay_steps"]
        if force_decay_steps is not None and (
                not isinstance(force_decay_steps, int) or isinstance(force_decay_steps, bool)
                or force_decay_steps <= 0):
            raise ValueError("target_entropy_force_decay_steps must be a positive integer or None")
        if force_decay_steps is not None and config["target_entropy_schedule"] != "adaptive":
            raise ValueError(
                "target_entropy_force_decay_steps requires target_entropy_schedule='adaptive'"
            )
        if config["target_entropy_schedule"] == "adaptive" and not config["learn_alpha"]:
            raise ValueError("Adaptive target entropy requires learn_alpha=True")
        for key in ("target_entropy_ema_decay", "target_entropy_mean_threshold",
                    "target_entropy_std_threshold", "target_entropy_decay_factor"):
            value = config[key]
            if not _is_finite_real(value):
                raise ValueError(f"{key} must be a finite number")
        if not 0 <= config["target_entropy_ema_decay"] < 1:
            raise ValueError("target_entropy_ema_decay must be in [0, 1)")
        if config["target_entropy_mean_threshold"] <= 0:
            raise ValueError("target_entropy_mean_threshold must be positive")
        if config["target_entropy_std_threshold"] < 0:
            raise ValueError("target_entropy_std_threshold must be nonnegative")
        if not 0 < config["target_entropy_decay_factor"] < 1:
            raise ValueError("target_entropy_decay_factor must be in (0, 1)")
        required_count = config["target_entropy_required_count"]
        if required_count is not None and (
                not isinstance(required_count, int) or isinstance(required_count, bool)
                or required_count <= 0):
            raise ValueError("target_entropy_required_count must be a positive integer or None")
        for key in ("learning_rate", "critic_learning_rate", "alpha_learning_rate",
                    "initial_alpha", "tau", "adam_eps"):
            if not math.isfinite(config[key]) or config[key] <= 0:
                raise ValueError(f"{key} must be finite and positive")
        if config["optimizer"] not in {"adam", "adamw", "muon"}:
            raise ValueError(f"Unknown optimizer: {config['optimizer']}")
        if config["precision"] not in ("float32", "bfloat16"):
            raise ValueError("Invalid precision: use float32 or bfloat16")
        if config["precision"] == "bfloat16" and not config["amp"]:
            raise ValueError("bfloat16 precision requires train.amp=True")
        for key in ("adam_beta1", "adam_beta2"):
            if not math.isfinite(config[key]) or not 0 <= config[key] < 1:
                raise ValueError(f"{key} must be finite and in [0, 1)")
        if not math.isfinite(config["adam_weight_decay"]) or config["adam_weight_decay"] < 0:
            raise ValueError("adam_weight_decay must be finite and nonnegative")
        if config["max_grad_norm"] is not None and (
                not math.isfinite(config["max_grad_norm"]) or config["max_grad_norm"] <= 0):
            raise ValueError("max_grad_norm must be finite and positive or None")
        if not math.isfinite(config["gamma"]) or not 0 <= config["gamma"] <= 1:
            raise ValueError("gamma must be finite and in [0, 1]")
        if config["tau"] > 1:
            raise ValueError("Require tau <= 1")
        if config["target_entropy"] is None:
            config["target_entropy"] = DEFAULT_ENTROPY_FRACTION * math.log(config["action_count"])
        if (not _is_finite_real(config["target_entropy"])
                or not 0 <= config["target_entropy"] <= math.log(config["action_count"])):
            raise ValueError("target_entropy must be in [0, log(action_count)]")
        resolved_target_entropy_count = required_count
        if resolved_target_entropy_count is None:
            resolved_target_entropy_count = config["update_epochs"] * math.ceil(
                self.total_agents * (config["bptt_horizon"] - 1) / config["minibatch_size"]
            )
        target_entropy_controller = None
        if config["target_entropy_schedule"] == "adaptive":
            target_entropy_controller = AdaptiveTargetEntropyController(
                config["target_entropy"],
                ema_decay=config["target_entropy_ema_decay"],
                mean_threshold=config["target_entropy_mean_threshold"],
                std_threshold=config["target_entropy_std_threshold"],
                decay_factor=config["target_entropy_decay_factor"],
                required_count=resolved_target_entropy_count,
                force_decay_steps=force_decay_steps,
            )
        if set(policy.parameters()) & set(critic.parameters()):
            raise ValueError("Policy and critic optimizers must own separate parameters")

        torch.set_float32_matmul_precision("high")
        torch.backends.cudnn.deterministic = config["torch_deterministic"]
        torch.backends.cudnn.benchmark = not config["torch_deterministic"]
        torch.use_deterministic_algorithms(config["torch_deterministic"], warn_only=True)
        self.world_size = (
            dist.get_world_size() if dist.is_initialized() else 1
        )
        self.rank = dist.get_rank() if dist.is_initialized() else 0
        self.distributed = self.world_size > 1
        torch_seed, _ = ppo.derive_rank_seeds(None, config["seed"], self.world_size, self.rank)
        reset_seed = config["seed"]
        if self.distributed:
            _, reset_seed = ppo.derive_rank_seeds(
                config["seed"], config["seed"], self.world_size, self.rank,
            )
        random.seed(torch_seed)
        np.random.seed(torch_seed % 2**32)
        torch.manual_seed(torch_seed)

        self.config = config
        self.target_entropy_controller = target_entropy_controller
        self.device = torch.device(ppo.torch_device(config["device"]))
        self.experience_filter = (_ExperienceFilter(config["experience_filter"], self.device)
            if config["experience_filter"] else None)
        self.batch_size = config["batch_size"]
        self.horizon = config["bptt_horizon"]
        self.next_group = 0
        self.group_lengths = [0] * ROLLOUT_GROUPS
        self.env_continuous = isinstance(vecenv.single_action_space, spaces.Box)
        if self.env_continuous:
            if getattr(policy, "is_continuous", None) is not False or not callable(
                getattr(policy, "discrete_actions_to_continuous", None)
            ):
                raise NotImplementedError(
                    "Continuous environments require a discrete SAC policy with "
                    "is_continuous=False and discrete_actions_to_continuous()."
                )
        elif getattr(vecenv.single_action_space, "n", None) != config["action_count"]:
            raise NotImplementedError(
                "Discrete SAC requires a Discrete environment action space matching action_count"
            )

        if config["precision"] == "bfloat16":
            if self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
                raise pufferlib.APIUsageError(
                    "bfloat16 precision requires a CUDA device with bf16 support"
                )
            if self.device.type not in ("cpu", "cuda"):
                raise pufferlib.APIUsageError(
                    f"bfloat16 precision is unsupported on device type {self.device.type}"
                )
        self.amp_context = nullcontext()
        if config["amp"] and config["precision"] == "bfloat16":
            self.amp_context = torch.amp.autocast(
                device_type=self.device.type, dtype=torch.bfloat16,
            )

        self.minibatch_size = config["minibatch_size"]
        self.max_minibatch_size = config["max_minibatch_size"]
        if self.distributed:
            schedule = torch.tensor(
                [self.group_rows, self.horizon, self.minibatch_size, self.max_minibatch_size,
                 config["update_epochs"], config["total_timesteps"], schedule_timesteps],
                device=self.device, dtype=torch.int64,
            )
            minimum = schedule.clone()
            maximum = schedule.clone()
            dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
            if not torch.equal(minimum, maximum):
                raise RuntimeError("SAC logical-update schedule differs across ranks")
        shape = (self.total_agents, self.horizon)
        storage = dict(device="cpu" if config["cpu_offload"] else self.device,
            pin_memory=config["cpu_offload"] and self.device.type == "cuda")
        self.observations = torch.empty((*shape, *vecenv.single_observation_space.shape),
            dtype=torch.float32, **storage)
        self.actions = torch.empty(shape, dtype=torch.long, **storage)
        self.logprobs = torch.empty(shape, dtype=torch.float32, **storage)
        self.rewards = torch.empty_like(self.logprobs)
        self.terminals = torch.empty(shape, dtype=torch.bool, **storage)
        self.truncations = torch.empty_like(self.terminals)
        self.masks = torch.empty_like(self.terminals)
        self.retrace_coefficient_sum = torch.zeros((), device=self.device)
        self.retrace_edge_count = torch.zeros((), device=self.device, dtype=torch.long)

        self.uncompiled_policy = policy.to(self.device, dtype=torch.float32)
        self.model_size = sum(
            parameter.numel() for parameter in self.uncompiled_policy.parameters()
            if parameter.requires_grad
        )
        self.uncompiled_critic = critic.to(self.device, dtype=torch.float32)

        if self.distributed:
            ddp_kwargs = {}
            if self.device.type == "cuda":
                local_rank = torch.cuda.current_device()
                ddp_kwargs.update(device_ids=[local_rank], output_device=local_rank)
            self.ddp_policy = DDP(self.uncompiled_policy, **ddp_kwargs)
            self.ddp_critic = DDP(self.uncompiled_critic, **ddp_kwargs)
        else:
            self.ddp_policy = self.uncompiled_policy
            self.ddp_critic = self.uncompiled_critic
        self.policy_train = self.ddp_policy
        self.critic_train = self.ddp_critic

        # DDP synchronizes the online critic from rank 0 during construction.
        self.uncompiled_target_critic = (
            copy.deepcopy(self.uncompiled_critic).requires_grad_(False).eval()
        )
        self.policy = self.uncompiled_policy
        self.critic = self.uncompiled_critic
        self.target_critic = self.uncompiled_target_critic
        if config["compile"]:
            compile_kwargs = {
                "mode": config["compile_mode"],
                "fullgraph": config["compile_fullgraph"],
            }
            self.policy = torch.compile(self.uncompiled_policy, **compile_kwargs)
            self.critic = torch.compile(self.uncompiled_critic, **compile_kwargs)
            self.target_critic = torch.compile(self.uncompiled_target_critic, **compile_kwargs)
            if self.distributed:
                self.policy_train = torch.compile(self.ddp_policy, **compile_kwargs)
                self.critic_train = torch.compile(self.ddp_critic, **compile_kwargs)
            else:
                self.policy_train = self.policy
                self.critic_train = self.critic
        self.log_alpha = torch.nn.Parameter(torch.tensor(
            math.log(config["initial_alpha"]), device=self.device, dtype=torch.float32
        ))
        self.optimizer = self._make_model_optimizer(
            self.uncompiled_policy.parameters(), config["learning_rate"],
        )
        self.critic_optimizer = self._make_model_optimizer(
            self.uncompiled_critic.parameters(), config["critic_learning_rate"]
        )
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config["alpha_learning_rate"])
        group_steps = self.world_size * self.group_rows * self.horizon
        scheduler_steps = max(1, math.ceil(schedule_timesteps / group_steps) - ROLLOUT_GROUPS + 1)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=scheduler_steps,
        )
        self.critic_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.critic_optimizer, T_max=scheduler_steps
        )
        self.alpha_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.alpha_optimizer, T_max=scheduler_steps
        )
        self.total_epochs = scheduler_steps
        if self.rank != 0:
            logger = None
        self.logger = logger if logger is not None else ppo.NoLogger(config)
        self.profile = ppo.Profile()
        self.global_step = 0
        self.agent_steps = 0
        self.epoch = 0
        self.last_log_step = 0
        self.start_time = time.time()
        self.last_log_time = self.start_time
        self.valid_inserts = 0
        self.learner_updates = 0
        self.sampled_transitions = 0
        self.stats = defaultdict(list)
        self.last_stats = defaultdict(list)
        self.last_stats_epoch = None
        self.losses = {}
        self.best_score = -float("inf")
        self.closed = False
        self.final_model_path = None
        self._collapse_diagnostics_tracker = None
        self.q_gap_ema = None
        self.q_gap_metrics = {}
        if config["actor_q_gap_ema_beta"] is not None and self.rank == 0:
            Path(config["data_dir"]).mkdir(parents=True, exist_ok=True)
        self.update_probe = None
        if config["log_pql16_diagnostics"]:
            from project.pql16_diagnostic.diagnostics import UpdateProbe
            self.update_probe = UpdateProbe(self)
        self.utilization = ppo.Utilization()
        try:
            if reset_env:
                for idx, group in enumerate(vecenvs):
                    seed = int(np.random.SeedSequence([reset_seed, idx]).generate_state(1)[0])
                    group.async_reset(seed)
            self.print_dashboard(clear=True)
        except BaseException:
            self.utilization.stop()
            self.utilization.join()
            raise

    def _make_model_optimizer(self, parameters, learning_rate):
        optimizer_name = self.config["optimizer"]
        optimizer_kwargs = {
            "lr": learning_rate,
            "betas": (self.config["adam_beta1"], self.config["adam_beta2"]),
            "eps": self.config["adam_eps"],
        }
        if optimizer_name == "adam":
            return torch.optim.Adam(
                parameters, weight_decay=self.config["adam_weight_decay"], **optimizer_kwargs
            )
        if optimizer_name == "adamw":
            return torch.optim.AdamW(
                parameters, weight_decay=self.config["adam_weight_decay"], **optimizer_kwargs
            )

        import heavyball

        warnings.filterwarnings(action="ignore", category=UserWarning, module=r"heavyball.*")
        heavyball.utils.compile_mode = "default"
        muon_optimizer = getattr(heavyball, "ForeachMuon", None)
        if muon_optimizer is None:
            return heavyball.Muon(
                parameters,
                **optimizer_kwargs,
                heavyball_momentum=True,
                compile_step=False,
            )
        return muon_optimizer(
            parameters,
            **optimizer_kwargs,
            heavyball_momentum=True,
        )

    def load_training_state(self, path, same_run=False):
        """Restore learner state into a fresh environment and empty replay."""
        if (any(self.group_lengths) or self.global_step or self.epoch or self.valid_inserts
                or self.learner_updates or self.sampled_transitions):
            raise ValueError("Restore requires a fresh trainer and empty replay")
        state = torch.load(path, map_location=self.device, weights_only=False)
        if (state.get("state_version") not in (5, STATE_VERSION) or state.get("algorithm") != "sac"
                or state.get("scope") != "learner_only"):
            raise ValueError(
                "Unsupported SAC checkpoint format; expected learner-only SAC state version 5 or 6"
            )
        target_entropy_controller = self.target_entropy_controller
        controller_state = state.get("target_entropy_controller_state_dict")
        if target_entropy_controller is not None and not isinstance(controller_state, dict):
            raise ValueError("Adaptive target entropy checkpoint is missing controller state")
        if target_entropy_controller is None and controller_state is not None:
            raise ValueError(
                "Constant target entropy checkpoint contains unexpected controller state"
            )
        experience_filter = self.experience_filter
        experience_filter_state = state.get("experience_filter_state_dict")
        validated_experience_filter_state = None
        if experience_filter is not None:
            if experience_filter_state is None:
                raise ValueError(
                    "Enabled SAC experience-filter checkpoint is missing its filter state"
                )
            validated_experience_filter_state = experience_filter.validate_state_dict(
                experience_filter_state
            )
        elif experience_filter_state is not None:
            raise ValueError(
                "SAC checkpoint has enabled experience-filter state but filtering is disabled"
            )
        operational_config = {
            "device", "total_timesteps", "run_name", "data_dir", "final_model_name",
            "checkpoint_interval", "resume_state_path", "amp", "precision", "compile",
            "compile_mode", "compile_fullgraph", "cpu_offload", "fresh_run",
            "log_collapse_diagnostics", "log_pql16_diagnostics",
        }
        saved_config = {**DEFAULT_CONFIG, **state["config"]}
        saved_config.pop("learning_starts", None)
        if state["state_version"] == 5:
            # Old checkpoints contain learner state only. The new rollout starts empty.
            for key in ("batch_size", "n_steps", "pql_horizon", "retrace_horizon",
                        "replay_update_ratio", "bptt_horizon"):
                saved_config.pop(key, None)
        if same_run and saved_config["run_name"] != self.config["run_name"]:
            raise ValueError(
                "Auto-discovered SAC checkpoint run_name does not match the target run_name"
            )
        for key, value in saved_config.items():
            if key not in operational_config and self.config[key] != value:
                raise ValueError(f"Checkpoint config mismatch: {key}")
        if self.config["actor_q_gap_ema_beta"] is not None and state["learner_updates"]:
            ema = state.get("q_gap_ema")
            if type(ema) not in (int, float) or not math.isfinite(ema) or ema < 0:
                raise ValueError("Missing or invalid Q-gap EMA in SAC checkpoint")
            self.q_gap_ema = ema
        if target_entropy_controller is not None:
            restored_agent_steps = state.get("agent_steps", state.get("global_step"))
            if (not isinstance(restored_agent_steps, int) or isinstance(restored_agent_steps, bool)
                    or restored_agent_steps < 0):
                raise ValueError("SAC checkpoint agent_steps must be a nonnegative integer")
            if controller_state.get("version") == 2:
                last_decay_agent_steps = controller_state.get("last_decay_agent_steps")
                if (not isinstance(last_decay_agent_steps, int)
                        or isinstance(last_decay_agent_steps, bool)
                        or last_decay_agent_steps < 0):
                    raise ValueError("Invalid adaptive target entropy checkpoint timer")
                if last_decay_agent_steps > restored_agent_steps:
                    raise ValueError(
                        "Adaptive target entropy checkpoint timer exceeds saved agent_steps"
                    )
        if target_entropy_controller is not None:
            target_entropy_controller.load_state_dict(controller_state)
        if experience_filter is not None:
            experience_filter.restore(validated_experience_filter_state)
        for name, model in (
            ("policy", self.uncompiled_policy),
            ("critic", self.uncompiled_critic),
            ("target_critic", self.uncompiled_target_critic),
        ):
            model_state = ppo.clean_policy_state_dict(state[f"{name}_state_dict"])
            model.load_state_dict(model_state)
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        self.optimizer.load_state_dict(state["optimizer_state_dict"])
        self.critic_optimizer.load_state_dict(state["critic_optimizer_state_dict"])
        self.alpha_optimizer.load_state_dict(state["alpha_optimizer_state_dict"])
        self.scheduler.load_state_dict(state["scheduler_state_dict"])
        self.critic_scheduler.load_state_dict(state["critic_scheduler_state_dict"])
        if "alpha_scheduler_state_dict" in state:
            self.alpha_scheduler.load_state_dict(state["alpha_scheduler_state_dict"])
        else:
            # Legacy checkpoints used constant alpha LR. Start its schedule at
            # that restored rate rather than retroactively applying past decay.
            for group in self.alpha_optimizer.param_groups:
                group["initial_lr"] = group["lr"]
            self.alpha_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.alpha_optimizer, T_max=self.scheduler.T_max
            )
        self.total_epochs = self.scheduler.T_max
        self.epoch = state["epoch"]
        self.valid_inserts = state["valid_inserts"]
        self.learner_updates = state["learner_updates"]
        self.sampled_transitions = state["sampled_transitions"]
        self.best_score = state["best_score"]
        self.agent_steps = state.get("agent_steps", state["global_step"])
        local_step, remainder = divmod(self.agent_steps, self.world_size)
        self.global_step = local_step + int(self.rank < remainder)
        self.stats = defaultdict(list)
        self.last_stats = defaultdict(list)
        self.last_stats_epoch = None
        self.losses = {}
        collapse_diagnostics = self._collapse_diagnostics_tracker
        if collapse_diagnostics is not None:
            collapse_diagnostics.reset()
        self.start_time = time.time()
        self.last_log_time = self.start_time
        self.last_log_step = self.global_step
        self.profile.profiles.clear()
        self.profile.stack.clear()
        ppo.restore_rng_state(state)
        if self.rank != 0:
            torch_seed, _ = ppo.derive_rank_seeds(
                None, self.config["seed"], self.world_size, self.rank,
            )
            resume_seed = int(np.random.SeedSequence(
                [torch_seed, self.epoch, self.agent_steps]
            ).generate_state(1)[0])
            random.seed(resume_seed)
            np.random.seed(resume_seed)
            torch.manual_seed(resume_seed)
        if self.rank == 0:
            print(
                f"Resumed SAC learner from {path}: epoch={self.epoch}, "
                f"global_step={self.global_step}"
            )

    @property
    def uptime(self):
        return time.time() - self.start_time

    @property
    def sps(self):
        if self.global_step == self.last_log_step:
            return 0
        return (self.global_step - self.last_log_step) / (time.time() - self.last_log_time)

    @property
    def alpha(self):
        return self.log_alpha.exp().detach()

    @torch.no_grad()
    def evaluate(self):
        """Fill all groups once, then replace one complete wrapper group per cycle."""
        self.profile("eval", self.epoch)
        self.profile("eval_misc", self.epoch, nest=True)
        remaining = self.config["total_timesteps"] - self.agent_steps
        receives_left = math.ceil(remaining / (self.group_rows * self.world_size))
        groups = range(ROLLOUT_GROUPS) if not any(self.group_lengths) else (self.next_group,)
        received = valid = 0
        for group_idx in groups:
            width = min(self.horizon, receives_left)
            if width <= 0:
                break
            group = self.vecenvs[group_idx]
            for column in range(width):
                self.profile("env", self.epoch)
                obs, reward, terminal, truncated, infos, ids, mask = group.recv()
                rows = torch.as_tensor(ids, device=self.actions.device) + group_idx * self.group_rows
                policy_obs = torch.as_tensor(obs, device=self.device, dtype=torch.float32)
                self.profile("eval_forward", self.epoch)
                if self.device.type == "cuda":
                    torch.compiler.cudagraph_mark_step_begin()
                with self.amp_context:
                    logits = self.policy(policy_obs)
                if self.update_probe is not None:
                    self.update_probe.behavior[rows, column] = logits.float()
                action, logprob, _, control = pytorch.sample_logits(logits.float(),
                    env_continuous=self.env_continuous, policy=self.uncompiled_policy)
                self.profile("eval_copy", self.epoch)
                stored_obs = obs if self.observations.device.type == "cpu" else policy_obs
                for storage, data in ((self.observations, stored_obs), (self.actions, action),
                        (self.logprobs, logprob), (self.rewards, reward), (self.terminals, terminal),
                        (self.truncations, truncated), (self.masks, mask)):
                    storage[rows, column] = torch.as_tensor(data, device=storage.device, dtype=storage.dtype)
                self.stats["obs/max"].append(policy_obs.max().item())
                self.stats["obs/min"].append(policy_obs.min().item())
                self.stats["obs/mean"].append(policy_obs.mean().item())
                for info in infos:
                    for key, value in pufferlib.unroll_nested_dict(info):
                        if not key.startswith(FINAL_OBSERVATIONS_INFO_KEY):
                            self.stats[key].extend(np.asarray(value).reshape(-1).tolist())
                self.profile("env", self.epoch)
                group.send((control if self.env_continuous else action).cpu().numpy())
            start = group_idx * self.group_rows
            valid += int(self.masks[start:start + self.group_rows, :width-1].sum().item())
            received += self.group_rows * width
            receives_left -= width
            self.group_lengths[group_idx] = width
            self.next_group = (group_idx + 1) % ROLLOUT_GROUPS
        self.global_step += received
        self.agent_steps += received * self.world_size
        self.valid_inserts += ppo.dist_sum(valid, self.device)
        self.profile.end()
        return pufferlib.utils.reduce_environment_metrics(self.stats)

    def train(self):
        """Optimize from replay after evaluate(); one call increments epoch once."""
        experience_filter = self.experience_filter
        if experience_filter is not None:
            experience_filter.begin_cycle()
        if self.device.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        profile = self.profile
        epoch = self.epoch
        profile("train", epoch)
        profile("train_misc", epoch, nest=True)
        losses = defaultdict(float)
        updates = self._train_sac_transition(losses, profile, epoch)
        profile("train_misc", epoch)
        if updates and self.config["anneal_lr"]:
            if self.scheduler.last_epoch < self.scheduler.T_max:
                self.scheduler.step()
            if self.critic_scheduler.last_epoch < self.critic_scheduler.T_max:
                self.critic_scheduler.step()
            if (self.config["learn_alpha"]
                    and self.alpha_scheduler.last_epoch < self.alpha_scheduler.T_max):
                self.alpha_scheduler.step()
        profile.end()

        self.losses = losses
        self.epoch += 1
        done_training = self.agent_steps >= self.config["total_timesteps"]
        logs = None
        log_decision = self.rank == 0 and (
            done_training or self.agent_steps == 0 or time.time() > self.last_log_time + 0.25
        )
        if ppo.dist_sum(int(log_decision), self.device):
            logs = self.mean_and_log()
            self.print_dashboard()
            self.stats = defaultdict(list)
            self.last_log_time = time.time()
            self.last_log_step = self.global_step
            profile.clear()

        checkpoint_interval = self.config["checkpoint_interval"]
        if checkpoint_interval is not None and (
                self.epoch % checkpoint_interval == 0 or done_training):
            self.save_checkpoint()
            self.msg = f"Checkpoint saved at update {self.epoch}"
        return logs

    @torch.no_grad()
    def _soft_bootstrap(self, next_obs):
        """Return V and its per-action terms from the same actor and target-critic pass."""
        with self.amp_context:
            logits = self.policy(next_obs)
            q1, q2 = self.target_critic(next_obs)
        logprobs = F.log_softmax(logits.float(), dim=-1)
        minimum_q = torch.minimum(q1.float(), q2.float())
        soft_q = minimum_q
        if self.config["critic_entropy_in_target"]:
            soft_q = minimum_q - self.alpha * logprobs
        return (logprobs.exp() * soft_q).sum(-1), logprobs, minimum_q

    @torch.no_grad()
    def _row_targets(self, rows, width, starts=slice(None)):
        """Return Y[t] for each start column; the last receive supplies only an endpoint."""
        columns = torch.arange(width, device=rows.device)
        slots = (rows[:, None] * self.horizon + columns).flatten()
        values = torch.empty(slots.numel(), device=self.device)
        estimator = self.config["return_estimator"]
        retrace = estimator == "retrace"
        if retrace:
            recorded_q = torch.empty_like(values)
            coefficients = torch.empty_like(values)
        for start in range(0, slots.numel(), self.max_minibatch_size):
            batch = slice(start, start + self.max_minibatch_size)
            indices = slots[batch]
            obs = self.observations.flatten(0, 1)[indices].to(self.device)
            value, log_pi, min_q = self._soft_bootstrap(obs)
            values[batch] = value
            if retrace:
                actions = self.actions.view(-1)[indices].to(self.device).unsqueeze(1)
                log_mu = self.logprobs.view(-1)[indices].to(self.device)
                coefficients[batch] = self.config["retrace_lambda"] * (
                    log_pi.gather(1, actions).flatten() - log_mu).clamp_max(0).exp()
                recorded_q[batch] = min_q.gather(1, actions).flatten()

        values = values.view(-1, width)
        rewards, terminal, truncated, valid = (
            field[rows, 1:width].to(self.device)
            for field in (self.rewards, self.terminals, self.truncations, self.masks))
        gamma = self.config["gamma"]
        continues = valid & ~terminal & ~truncated
        # Drive has already reset by a timeout receive. PPO uses the pre-action value there.
        bootstrap = torch.where(continues, values[:, 1:], 0.)
        bootstrap = torch.where(truncated & ~terminal, values[:, :-1], bootstrap)
        targets = rewards + gamma * bootstrap
        if retrace:
            weights = coefficients.view(-1, width)[:, 1:]
            baseline = recorded_q.view(-1, width)[:, 1:]
            edges = continues & self.masks[rows, :width-1].to(self.device)
            edges[:, -1] = False
            edges = edges.flatten()[starts]
            self.retrace_coefficient_sum += weights.flatten()[starts][edges].sum()
            self.retrace_edge_count += edges.sum()
        else:
            weights = self.config["pql_lambda"] if estimator == "pql" else 1.
            baseline = values[:, 1:]
        for col in range(width - 3, -1, -1):
            if estimator == "n_step":
                extended = rewards[:, col] + gamma * targets[:, col + 1]
            else:
                weight = weights[:, col] if retrace else weights
                correction = weight * (targets[:, col + 1] - baseline[:, col])
                extended = targets[:, col] + gamma * correction
            targets[:, col] = torch.where(continues[:, col], extended, targets[:, col])
        return targets

    def _policy_loss_rows(self, mb_obs, record_diagnostics=True, gap_samples=None):
        with self.amp_context:
            logits = self.policy_train(mb_obs)
        logprobs = F.log_softmax(logits.float(), dim=-1)
        probs = logprobs.exp()
        with torch.no_grad(), self.amp_context:
            q1, q2 = self.critic(mb_obs)
        q1 = q1.float()
        q2 = q2.float()
        minimum_q = torch.minimum(q1, q2)
        alpha = self.alpha
        actor_q = minimum_q
        if self.config["normalize_actor_q"]:
            std, mean = torch.std_mean(minimum_q, dim=-1, correction=0, keepdim=True)
            actor_q = (minimum_q - mean) / std.clamp_min(ACTOR_Q_STD_FLOOR)
        adaptive = self.config.get("actor_q_gap_ema_beta") is not None
        cap = self.q_gap_ema if adaptive else self.config.get("actor_q_gap_cap")
        capped_rows = None
        if adaptive or cap is not None:
            best, runner_up = actor_q.topk(2, dim=-1).values.unbind(dim=-1)
        if cap is not None:
            ceiling = runner_up + alpha * cap
            capped_rows = best > ceiling
            actor_q = torch.minimum(actor_q, ceiling.unsqueeze(-1))
        if gap_samples is not None and record_diagnostics:
            if cap is None:
                capped_rows = torch.zeros_like(best, dtype=torch.bool)
            gap_samples.append(torch.stack(((best - runner_up) / alpha, capped_rows), dim=1))
        loss_rows = (probs * (alpha * logprobs - actor_q)).sum(-1)
        if getattr(self, "update_probe", None) is not None:
            self.update_probe.actor(logits, q1, q2, actor_q, alpha)
        entropy_rows = -(probs * logprobs).sum(-1)
        diagnostics = self._collapse_diagnostics_tracker
        if record_diagnostics and diagnostics is not None:
            diagnostics.add_policy(logits, probs, minimum_q, alpha, capped_rows)
        return loss_rows, entropy_rows.detach()

    @torch.no_grad()
    def _update_q_gap_ema(self, samples):
        """Pool valid rows across chunks and ranks once, after applying the previous cap."""
        local = torch.cat(samples) if samples else torch.empty((0, 2), device=self.device)
        if self.distributed:
            padded = F.pad(local, (0, 0, 0, self.minibatch_size - len(local)), value=-1)
            pooled = padded.new_empty((self.world_size * self.minibatch_size, 2))
            dist.all_gather_into_tensor(pooled, padded)
            local = pooled[pooled[:, 0] != -1]
        percentiles = (50, 75, 90, 95, 97.5, 99)
        levels = local.new_tensor(percentiles, dtype=torch.float64) / 100
        quantiles = torch.quantile(local[:, 0].double(), levels)
        *values, fraction = torch.cat((quantiles, local[:, 1].mean().view(1))).tolist()
        p90 = values[percentiles.index(90)]
        if not math.isfinite(p90):
            raise ValueError("Non-finite global Q-gap P90")
        previous = self.q_gap_ema
        beta = self.config["actor_q_gap_ema_beta"]
        if previous is None:
            initial = self.config["actor_q_gap_ema_initial"]
            self.q_gap_ema = p90 if initial is None else initial
        else:
            self.q_gap_ema = beta * previous + (1 - beta) * p90
        if self.rank == 0:
            metrics = {f"gap_p{p}": v for p, v in zip(percentiles, values)}
            metrics.update(valid=len(local), applied_cap=previous, next_cap=self.q_gap_ema,
                           cap_fraction=fraction, update=self.learner_updates + 1, agent_steps=self.agent_steps)
            self.q_gap_metrics = {f"q_gap_ema/{k}": v for k, v in metrics.items() if v is not None}
            path = Path(self.config["data_dir"]) / "q_gap_ema.jsonl"
            with path.open("a") as stream:
                print(json.dumps(metrics), file=stream)

    def _optimizer_step(self, role, slots, targets, global_count, profile, epoch):
        """Sum real samples across ranks; empty ranks still participate in DDP backward."""
        critic = role == "critic"
        model = self.ddp_critic if critic else self.ddp_policy
        optimizer = self.critic_optimizer if critic else self.optimizer
        gap_samples = [] if not critic and self.config["actor_q_gap_ema_beta"] is not None else None
        diagnostics = self._collapse_diagnostics_tracker
        totals = torch.zeros(4 if critic else 2, device=self.device, dtype=torch.float64)
        optimizer.zero_grad(set_to_none=True)
        round_count = math.ceil(slots.numel() / self.max_minibatch_size)
        if self.distributed:
            rounds = torch.tensor(round_count, device=self.device)
            dist.all_reduce(rounds, op=dist.ReduceOp.MAX)
            round_count = rounds.item()
        for idx in range(round_count):
            chunk = slice(idx * self.max_minibatch_size, (idx + 1) * self.max_minibatch_size)
            selected = slots[chunk]
            occupied = selected.numel() > 0
            if not occupied:
                selected = slots.new_zeros(1)
            profile("train_copy", epoch)
            obs = self.observations.flatten(0, 1)[selected].to(self.device)
            sync = model.no_sync() if self.distributed and idx + 1 < round_count else nullcontext()
            profile("train_forward", epoch)
            with sync:
                if critic:
                    with self.amp_context:
                        q1, q2 = self.critic_train(obs)
                    if self.update_probe is not None:
                        self.update_probe.critic(q1, q2)
                    actions = self.actions.view(-1)[selected].to(self.device).unsqueeze(1)
                    q1 = q1.float().gather(1, actions).flatten()
                    q2 = q2.float().gather(1, actions).flatten()
                    loss = (q1.sum() + q2.sum()) * 0.0
                    if occupied:
                        target = targets[chunk]
                        loss = ((q1 - target).square() + (q2 - target).square()).sum()
                        totals += torch.stack((loss.detach(), q1.detach().sum(), q2.detach().sum(), target.sum()))
                        if diagnostics is not None:
                            diagnostics.add_td_errors(q1, q2, target)
                else:
                    losses, entropy = self._policy_loss_rows(obs, record_diagnostics=occupied, gap_samples=gap_samples)
                    loss = losses.sum()
                    if occupied:
                        totals += torch.stack((loss.detach(), entropy.sum()))
                    else:
                        loss = loss * 0.0
                profile("learn", epoch)
                (loss * (self.world_size / global_count)).backward()
        clip = self.config["max_grad_norm"]
        if clip is not None:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            if self.update_probe is not None:
                self.update_probe.stats[role + "_grad_norm"] = norm.detach()
            if diagnostics is not None:
                diagnostics.add_grad_norm(role, norm, clip)
        if not critic and self.update_probe is not None:
            self.update_probe.before_step(self)
        optimizer.step()
        if gap_samples is not None:
            self._update_q_gap_ema(gap_samples)
        if not critic and diagnostics is not None and slots.numel():
            diagnostics.add_entropy_update_mean(totals[1] / slots.numel())
        if self.distributed:
            dist.all_reduce(totals)
        return totals

    def _row_batches(self):
        """Yield rows and the range of flattened action starts in each logical minibatch."""
        groups_by_width = defaultdict(list)
        for group, width in enumerate(self.group_lengths):
            if width >= 2:
                groups_by_width[width].append(group)

        epochs = range(self.config["update_epochs"])
        for _, (width, groups) in itertools.product(epochs, groups_by_width.items()):
            device = self.actions.device
            rows = torch.cat([torch.arange(g * self.group_rows, (g + 1) * self.group_rows,
                device=device) for g in groups])
            rows = rows[torch.randperm(len(rows), device=device)]
            stride = width - 1
            count = len(rows) * stride
            for start in range(0, count, self.minibatch_size):
                end = min(start + self.minibatch_size, count)
                offset = start % stride
                yield rows[start // stride:math.ceil(end / stride)], width, slice(offset, offset + end - start)

    def _train_sac_transition(self, losses, profile, epoch):
        """Shuffle agent rows, freeze logical-batch targets, then optimize valid starts."""
        if self.config["log_collapse_diagnostics"] and self._collapse_diagnostics_tracker is None:
            self._collapse_diagnostics_tracker = SACCollapseDiagnostics(self.device)
        experience_filter = self.experience_filter
        storage = self.actions.device
        updates = actor_count = critic_count = 0
        totals = torch.zeros(7, dtype=torch.float64, device=self.device)
        for rows, width, starts in self._row_batches():
            columns = torch.arange(width - 1, device=storage)
            slots = (rows[:, None] * self.horizon + columns).flatten()[starts]
            valid = self.masks.view(-1)[slots]
            slots = slots[valid]
            candidates = ppo.dist_sum(slots.numel(), self.device)
            if not candidates:
                continue
            profile("target", epoch)
            targets = self._row_targets(rows, width, starts).flatten()[starts][valid.to(self.device)]
            if self.update_probe is not None:
                self.update_probe.begin(self, slots, targets, width, candidates)
            critic_slots, critic_targets, retained = slots, targets, candidates
            if experience_filter is not None:
                scores = self._score_candidates(slots, targets)
                keep, metrics = experience_filter.select(scores)
                critic_slots = slots[keep.to(storage)]
                critic_targets = targets[keep]
                retained = metrics["retained_count"]
            if retained:
                totals[:4] += self._optimizer_step("critic", critic_slots, critic_targets,
                    retained, profile, epoch)
                critic_count += retained
                if experience_filter is not None:
                    experience_filter.mark_critic_step()
            self.sampled_transitions += candidates
            if experience_filter is not None and experience_filter.config["apply_to"] == "actor_critic":
                slots, candidates = critic_slots, retained
                if not candidates:
                    continue
            actor_sums = self._optimizer_step("actor", slots, None, candidates, profile, epoch)
            totals[4:6] += actor_sums
            actor_count += candidates
            entropy = (actor_sums[1] / candidates).float()
            if experience_filter is not None:
                experience_filter.mark_actor_step(candidates)
            if self.config["learn_alpha"]:
                controller = self.target_entropy_controller
                target = controller.target_entropy if controller else self.config["target_entropy"]
                alpha_loss = self.log_alpha * (entropy - target)
                self.alpha_optimizer.zero_grad(set_to_none=True)
                alpha_loss.backward()
                self.alpha_optimizer.step()
                totals[6] += alpha_loss.detach() * candidates
                if experience_filter is not None:
                    experience_filter.mark_alpha_step()
                if controller is not None:
                    controller.observe(entropy.item(), agent_steps=self.agent_steps)
            self._update_target_critic()
            if experience_filter is not None:
                experience_filter.mark_target_step()
            self.learner_updates += 1
            if self.update_probe is not None:
                self.update_probe.finish(self, entropy)
            updates += 1
        if critic_count:
            losses.update(zip(("critic_loss", "q1", "q2", "target"), (totals[:4] / critic_count).tolist()))
        if actor_count:
            losses.update(zip(("policy_loss", "entropy"), (totals[4:6] / actor_count).tolist()))
            if self.config["learn_alpha"]:
                losses["alpha_loss"] = totals[6].item() / actor_count
            losses["alpha"] = self.alpha.item()
        return updates

    @torch.no_grad()
    def _score_candidates(self, slots, targets):
        scores = torch.empty_like(targets)
        for start in range(0, slots.numel(), self.max_minibatch_size):
            chunk = slice(start, start + self.max_minibatch_size)
            obs = self.observations.flatten(0, 1)[slots[chunk]].to(self.device)
            actions = self.actions.view(-1)[slots[chunk]].to(self.device).unsqueeze(1)
            with self.amp_context:
                q1, q2 = self.critic(obs)
            scores[chunk] = torch.maximum(
                (targets[chunk] - q1.float().gather(1, actions).flatten()).abs(),
                (targets[chunk] - q2.float().gather(1, actions).flatten()).abs())
        return scores

    @torch.no_grad()
    def _update_target_critic(self):
        online = self.uncompiled_critic.state_dict()
        for name, target in self.uncompiled_target_critic.state_dict().items():
            if target.is_floating_point():
                target.lerp_(online[name], self.config["tau"])
            else:
                target.copy_(online[name])

    def _reduce_environment_metrics(self):
        if not self.distributed:
            return pufferlib.utils.reduce_environment_metrics(self.stats)
        local_totals = {}
        for key, values in self.stats.items():
            if values and isinstance(values[0], numbers.Number):
                local_totals[key] = (float(np.sum(values)), len(values))
        gathered_keys = [None] * self.world_size
        dist.all_gather_object(gathered_keys, list(local_totals))
        metric_keys = sorted({key for rank_keys in gathered_keys for key in rank_keys})
        if not metric_keys:
            return {}
        metric_totals = torch.zeros(len(metric_keys) * 2, device=self.device, dtype=torch.float64)
        for index, key in enumerate(metric_keys):
            if key in local_totals:
                metric_totals[index] = local_totals[key][0]
                metric_totals[len(metric_keys) + index] = local_totals[key][1]
        dist.all_reduce(metric_totals, op=dist.ReduceOp.SUM)
        reduced_metrics = {}
        total_distance = None
        total_infractions = None
        for index, key in enumerate(metric_keys):
            value_sum = metric_totals[index].item()
            value_count = metric_totals[len(metric_keys) + index].item()
            if key == "total_distance_travelled_sum":
                total_distance = value_sum
            elif key == "total_infraction_count":
                total_infractions = value_sum
            else:
                reduced_metrics[key] = value_sum / max(value_count, 1)
        if total_distance is not None and total_infractions is not None:
            reduced_metrics["total_distance_travelled"] = total_distance
            reduced_metrics["total_infractions"] = total_infractions
            reduced_metrics["avg_distance_per_infraction"] = (
                total_distance / max(total_infractions, 1.0)
            )
        return reduced_metrics

    def mean_and_log(self):
        self.stats = self._reduce_environment_metrics()
        self.last_stats = dict(self.stats)
        self.last_stats_epoch = self.epoch
        experience_filter = self.experience_filter
        performance = {key: value["elapsed"] for key, value in self.profile}
        logs = {
            "SPS": ppo.dist_sum(self.sps, self.device),
            "agent_steps": self.agent_steps,
            "uptime": self.uptime,
            "epoch": self.epoch,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            "alpha_learning_rate": self.alpha_optimizer.param_groups[0]["lr"],
            "replay/size": self.group_rows * sum(self.group_lengths),
            "replay/valid_inserts": self.valid_inserts,
            "replay/sampled_transitions": self.sampled_transitions,
            "sac/bptt_horizon": self.horizon,
            "sac/learner_updates": self.learner_updates,
            **{f"environment/{key}": value for key, value in self.stats.items()},
            **{f"losses/{key}": value for key, value in self.losses.items()},
            **{f"performance/{key}": value for key, value in performance.items()},
        }
        if experience_filter is not None:
            logs.update(experience_filter.metrics())
        estimator = self.config["return_estimator"]
        if estimator in ("pql", "retrace"):
            logs[f"sac/{estimator}_lambda"] = self.config[f"{estimator}_lambda"]
        if estimator == "retrace":
            edges = self.retrace_edge_count.item()
            logs["replay/retrace_rank0/edge_count"] = edges
            if edges:
                logs["replay/retrace_rank0/mean_coefficient"] = self.retrace_coefficient_sum.item() / edges
            self.retrace_coefficient_sum.zero_()
            self.retrace_edge_count.zero_()
        target_entropy_controller = self.target_entropy_controller
        if target_entropy_controller is not None:
            logs.update({
                "losses/target_entropy": target_entropy_controller.target_entropy,
                "target_entropy/mean": target_entropy_controller.mean_entropy,
                "target_entropy/std": target_entropy_controller.std_entropy,
                "target_entropy/qualifying_count": target_entropy_controller.qualifying_count,
                "target_entropy/decay_count": target_entropy_controller.decay_count,
                "target_entropy/forced_decay_count": target_entropy_controller.forced_decay_count,
                "target_entropy/required_count": target_entropy_controller.required_count,
                "target_entropy/last_decay_agent_steps": (
                    target_entropy_controller.last_decay_agent_steps
                ),
                "target_entropy/steps_since_decay": (
                    self.agent_steps - target_entropy_controller.last_decay_agent_steps
                ),
            })
        diagnostics = self._collapse_diagnostics_tracker
        if diagnostics is not None:
            logs.update(diagnostics.reduce_and_reset(distributed=self.distributed))
        if self.update_probe is not None:
            logs.update(self.update_probe.latest)
        logs.update(self.q_gap_metrics)
        if self.rank != 0:
            return None
        self.logger.log(logs, self.agent_steps)
        return logs

    def close(self):
        if self.closed:
            return self.final_model_path
        self.closed = True
        close_error = None
        for group in self.vecenvs:
            try:
                group.close()
            except BaseException as error:
                close_error = error
        try:
            self.utilization.stop()
            self.utilization.join()
        except BaseException as error:
            if close_error is None:
                close_error = error
        if close_error is not None:
            raise close_error

        if self.rank != 0:
            return None
        model_path = self.save_checkpoint()
        final_path = Path(self.config["data_dir"]) / self.config["final_model_name"]
        final_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = str(final_path) + ".tmp"
        shutil.copyfile(model_path, temporary_path)
        os.replace(temporary_path, final_path)
        self.final_model_path = str(final_path)
        return self.final_model_path

    def save_checkpoint(self):
        """Atomically save the actor artifact and full learner-only state."""
        if self.rank != 0:
            return None
        data_dir = Path(self.config["data_dir"])
        models_dir = data_dir / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        model_name = f"model_{self.config['env']}_{self.epoch:06d}.pt"
        model_path = models_dir / model_name
        model_temporary_path = str(model_path) + ".tmp"
        torch.save(self.uncompiled_policy.state_dict(), model_temporary_path)
        os.replace(model_temporary_path, model_path)

        score_is_fresh = self.last_stats_epoch == self.epoch
        current_score = self.last_stats.get(
            "puffer_score", self.last_stats.get("score", -float("inf")),
        )
        new_best = score_is_fresh and current_score > self.best_score
        previous_best_score = self.best_score
        best_state_file = data_dir / "best_models" / f"best_trainer_state_{self.epoch:06d}.pt"
        best_temporary_path = str(best_state_file) + ".tmp"
        if new_best:
            best_state_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(model_path, best_temporary_path)
            os.replace(best_temporary_path, best_state_file)
            self.best_score = current_score

        state = self._learner_state(model_name)
        state_path = data_dir / "trainer_state.pt"
        state_temporary_path = str(state_path) + ".tmp"
        try:
            torch.save(state, state_temporary_path)
            os.replace(state_temporary_path, state_path)
        except BaseException:
            if new_best:
                self.best_score = previous_best_score
                if best_state_file.exists():
                    best_state_file.unlink()
            raise

        for old_model_path in glob.glob(str(models_dir / "model_*.pt")):
            if old_model_path != str(model_path):
                os.remove(old_model_path)
        if new_best:
            for old_best_path in glob.glob(
                str(data_dir / "best_models" / "best_trainer_state_*.pt")
            ):
                if old_best_path != str(best_state_file):
                    os.remove(old_best_path)
            print(f"New best model saved at epoch {self.epoch} with score {self.best_score:.4f}")
        return str(model_path)

    def _learner_state(self, model_name=None):
        target_entropy_controller = self.target_entropy_controller
        return {
            "state_version": STATE_VERSION,
            "algorithm": "sac",
            "scope": "learner_only",
            "config": dict(self.config),
            "policy_state_dict": self.uncompiled_policy.state_dict(),
            "critic_state_dict": self.uncompiled_critic.state_dict(),
            "target_critic_state_dict": self.uncompiled_target_critic.state_dict(),
            "target_entropy_controller_state_dict": (
                target_entropy_controller.state_dict()
                if target_entropy_controller is not None else None
            ),
            "experience_filter_state_dict": (
                self.experience_filter.state_dict()
                if self.experience_filter is not None else None
            ),
            "log_alpha": self.log_alpha.detach().cpu(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
            "alpha_optimizer_state_dict": self.alpha_optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "critic_scheduler_state_dict": self.critic_scheduler.state_dict(),
            "alpha_scheduler_state_dict": self.alpha_scheduler.state_dict(),
            "global_step": self.global_step,
            "agent_steps": self.agent_steps,
            "epoch": self.epoch,
            "valid_inserts": self.valid_inserts,
            "learner_updates": self.learner_updates,
            "q_gap_ema": self.q_gap_ema,
            "sampled_transitions": self.sampled_transitions,
            "best_score": self.best_score,
            "model_name": model_name,
            "run_metadata": {"run_id": getattr(self.logger, "run_id", self.config["run_name"]),
                             "env": self.config["env"]},
            "rng_state": ppo.capture_rng_state(),
        }

    def save_evaluation_checkpoint(self, benchmark_results):
        """Persist per-benchmark eval winners and the latest learner resume state."""
        if self.rank != 0:
            return None
        if not isinstance(benchmark_results, dict):
            return None

        candidates = {}
        for benchmark_name, result in benchmark_results.items():
            if not isinstance(benchmark_name, str) or not benchmark_name:
                continue
            candidate = _evaluation_checkpoint_candidate(result)
            if candidate is not None:
                candidates[benchmark_name] = candidate

        if not candidates:
            return None

        data_dir = Path(self.config["data_dir"])
        manifest_path = data_dir / "best_evaluation.json"
        if manifest_path.exists():
            with manifest_path.open("r", encoding="utf-8") as manifest_file:
                manifest = json.load(manifest_file)
            if (not isinstance(manifest, dict) or manifest.get("version") != 1
                    or not isinstance(manifest.get("benchmarks"), dict)):
                raise ValueError(f"Unsupported SAC evaluation manifest: {manifest_path}")
        else:
            manifest = {"version": 1, "benchmarks": {}}

        manifest_benchmarks = manifest["benchmarks"]
        improved = {}
        for benchmark_name, candidate in candidates.items():
            previous = manifest_benchmarks.get(benchmark_name)
            if previous is not None:
                if not isinstance(previous, dict):
                    raise ValueError(
                        f"Invalid SAC evaluation manifest entry for {benchmark_name!r}"
                    )
                previous_score = previous.get("score")
                if (not isinstance(previous_score, numbers.Real) or isinstance(previous_score, bool)
                        or not math.isfinite(float(previous_score))):
                    raise ValueError(f"Invalid SAC evaluation score for {benchmark_name!r}")
                if candidate["score"] <= float(previous_score):
                    continue
            improved[benchmark_name] = candidate

        old_actor_paths = []
        if improved:
            best_models_dir = data_dir / "best_models"
            best_models_dir.mkdir(parents=True, exist_ok=True)
            for benchmark_name, candidate in improved.items():
                previous = manifest_benchmarks.get(benchmark_name)
                if isinstance(previous, dict) and isinstance(previous.get("checkpoint"), str):
                    old_actor_paths.append(previous["checkpoint"])

                encoded_name = quote(benchmark_name, safe="")
                if len(encoded_name) > 80:
                    digest = hashlib.sha256(benchmark_name.encode("utf-8")).hexdigest()[:16]
                    encoded_name = f"{encoded_name[:48]}_{digest}"
                actor_name = (
                    f"best_eval_{encoded_name}_epoch_{self.epoch:06d}_"
                    f"{uuid.uuid4().hex}.pt"
                )
                actor_path = best_models_dir / actor_name
                _save_raw_actor_state(self.uncompiled_policy, actor_path)
                relative_actor_path = str(actor_path.relative_to(data_dir).as_posix())
                manifest_benchmarks[benchmark_name] = {
                    "checkpoint": relative_actor_path,
                    "score_metric": "puffer_score",
                    "score": candidate["score"],
                    "epoch": int(self.epoch),
                    "agent_steps": int(self.agent_steps),
                    "summary": candidate["summary"],
                }

            _atomic_write_json(manifest_path, manifest)
            self.save_checkpoint()

            referenced_actor_paths = {
                entry.get("checkpoint")
                for entry in manifest_benchmarks.values()
                if isinstance(entry, dict) and isinstance(entry.get("checkpoint"), str)
            }
            for old_actor_path in set(old_actor_paths) - referenced_actor_paths:
                relative_path = Path(old_actor_path)
                if (len(relative_path.parts) != 2 or relative_path.parts[0] != "best_models"
                        or not relative_path.name.startswith("best_eval_")
                        or relative_path.suffix != ".pt"):
                    continue
                try:
                    (data_dir / relative_path).unlink()
                except FileNotFoundError:
                    pass

            for benchmark_name, candidate in improved.items():
                print(
                    f"New best evaluation checkpoint for {benchmark_name} "
                    f"saved at epoch {self.epoch} "
                    f"with puffer_score {candidate['score']:.4f}: "
                    f"{manifest_benchmarks[benchmark_name]['checkpoint']}"
                )
        else:
            self.save_checkpoint()

        return manifest_path if improved else None

    def print_dashboard(self, clear=False):
        return ppo.PuffeRL.print_dashboard(self, clear=clear)


def _initialize_process_group(device, pufferl):
    requested = torch.device(pufferl.torch_device(device))
    device = str(requested)
    ranks = int(os.environ.get("WORLD_SIZE", "1"))
    owned = ranks > 1 and not dist.is_initialized()
    distributed = owned or (dist.is_initialized() and dist.get_world_size() > 1)
    if distributed and requested.type == "cuda":
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", 0)))
        torch.cuda.set_device(local_rank)
        device = f"cuda:{local_rank}"
    if owned:
        dist.init_process_group(backend="nccl" if requested.type == "cuda" else "gloo")
    if not dist.is_initialized():
        return False, device, 1, 0
    return owned, device, dist.get_world_size(), dist.get_rank()


def train(env_name="puffer_drive", args=None, vecenvs=None, policy=None, critic=None,
    logger=None, early_stop_fn=None):
    """Collect a replay refresh and optimize over it until the global received-row budget."""
    args = copy.deepcopy(args) if args is not None else load_config(env_name)
    full_config = "train" in args
    train_args = args["train"] if full_config else args
    model_path, load_id = args.get("load_model_path"), args.get("load_id")
    state_path, same_run = _resolve_resume_state_path(train_args, model_path, load_id)
    owned, device, world_size, rank = _initialize_process_group(
        train_args.get("device", DEFAULT_CONFIG["device"]), ppo)
    learner = None
    groups = [] if vecenvs is None else list(vecenvs)
    logger = logger if rank == 0 else None
    logger_closing = False
    early_stop = False
    try:
        if load_id:
            model_path = _download_remote_model(args, rank, world_size)
            args["load_model_path"] = model_path
        scheduled = False
        if full_config:
            if args.get("policy_name") != "DriveSAC" or env_name != "puffer_drive":
                raise ValueError("Expected a DriveSAC configuration for puffer_drive")
            if state_path or model_path:
                _restore_checkpoint_architecture(args, state_path or model_path, ppo)
            args = normalize_sac_puffer_drive_config(args, "training")
            validate_sac_puffer_drive_config(args, "training")
            if not groups:
                ppo.validate_puffer_drive_resources(args, "training")
            scheduled = ppo.drive_benchmark.validate_training_evaluation_config(
                args, allow_agent_steps=True)
            train_args = args["train"]
        train_args.update(device=device, resume_state_path=state_path)
        config = {key: value for key, value in train_args.items()
            if key in SAC_TRAIN_KEYS or key == "action_count"}
        config.update(env=env_name, run_name=args.get("run_name", "sac"))
        if full_config:
            seed = config.get("seed")
            if seed is None:
                rank_seed = time.time_ns() & 0x7fffffff if rank == 0 else 0
                seed = ppo.dist_sum(rank_seed, device)
            config["seed"] = train_args["seed"] = seed
            model_seed, env_seed = ppo.derive_rank_seeds(
                args["vec"]["seed"], seed, world_size, rank)
            random.seed(model_seed)
            np.random.seed(model_seed % 2**32)
            torch.manual_seed(model_seed)
            if not groups:
                vec = dict(args["vec"])
                wrappers, remainder = divmod(vec["num_envs"], ROLLOUT_GROUPS)
                if not wrappers or remainder or vec["batch_size"] not in (wrappers, "auto", None):
                    raise ValueError("vec.num_envs must divide into three equal groups; "
                        "set vec.batch_size to auto or one group's wrapper count")
                vec.update(num_envs=wrappers, batch_size=wrappers)
                if vec["num_workers"] != "auto":
                    workers, remainder = divmod(vec["num_workers"], ROLLOUT_GROUPS)
                    if not workers or remainder:
                        raise ValueError("vec.num_workers must divide into three equal groups or be auto")
                    vec["num_workers"] = workers
                group_args = dict(args, vec=vec)
                for idx in range(ROLLOUT_GROUPS):
                    group_seed = None if env_seed is None else int(
                        np.random.SeedSequence([env_seed, idx]).generate_state(1)[0])
                    groups.append(ppo.load_env(env_name, group_args, seed=group_seed))
            vecenv = groups[0]
            if policy is None:
                policy = load_policy(args, vecenv, env_name)
            elif model_path:
                _load_actor_weights(policy, model_path, device, ppo)
            if critic is None:
                critic = DriveSACCritic(vecenv.driver_env, **args["policy"]).to(device=device)
            config["action_count"] = policy.action_count
            args.setdefault("no_model_upload", False)
            args["git"] = ppo._get_git_metadata()
            if rank == 0 and logger is None:
                if args.get("neptune"):
                    logger = SACNeptuneLogger(args)
                elif args.get("wandb"):
                    logger = ppo.WandbLogger(args)
                elif args.get("tb"):
                    logger = ppo.TensorBoardLogger(config["run_name"], config["data_dir"])
        elif model_path:
            _load_actor_weights(policy, model_path, device, ppo)

        learner = PuffeSAC(config, groups, policy, critic, logger)
        logger = learner.logger
        if state_path:
            learner.load_training_state(state_path, same_run=same_run)
        if full_config and rank == 0:
            ppo._save_experiment_config(args, config["data_dir"])

        step_interval = train_args.get("evaluation_interval_agent_steps")
        epoch_interval = train_args.get("evaluation_interval_epochs")
        next_eval_step = None
        if step_interval:
            next_eval_step = (learner.agent_steps // step_interval + 1) * step_interval
        last_eval_epoch = None
        all_logs = []

        def benchmark():
            results = ppo.run_training_evaluation(env_name, args, learner.uncompiled_policy, logger,
                learner.epoch, learner.agent_steps, config["data_dir"])
            learner.save_evaluation_checkpoint(results)

        budget = learner.config["total_timesteps"]
        for _ in range(max(0, budget - learner.agent_steps)):
            if learner.agent_steps >= budget:
                break
            learner.evaluate()
            logs = learner.train()
            if logs is not None:
                all_logs.append(logs)
            if scheduled and learner.epoch > 0 and learner.epoch != last_eval_epoch:
                due = (learner.agent_steps >= next_eval_step if step_interval
                    else learner.epoch % epoch_interval == 0)
                if due:
                    if rank == 0:
                        benchmark()
                    last_eval_epoch = learner.epoch
                    if step_interval:
                        next_eval_step = (learner.agent_steps // step_interval + 1) * step_interval
            if rank == 0 and logs is not None and early_stop_fn is not None:
                early_stop = bool(early_stop_fn(logs))
            if world_size > 1:
                early_stop = bool(ppo.dist_sum(int(early_stop), learner.device))
            if early_stop:
                break
        if scheduled and learner.epoch > 0 and learner.epoch != last_eval_epoch:
            if rank == 0:
                benchmark()
            if world_size > 1:
                dist.barrier()
        final_model = learner.close()
        logger_closing = True
        logger.close(final_model, early_stop)
        return all_logs
    except BaseException:
        if learner is None or not learner.closed:
            for group in groups:
                with suppress(Exception):
                    group.close()
            if learner is not None:
                learner.closed = True
                with suppress(Exception):
                    learner.utilization.stop()
                    learner.utilization.join()
        if logger is not None and not logger_closing:
            logger.should_upload_model = False
            with suppress(Exception):
                logger.close(None, early_stop)
        raise
    finally:
        if owned:
            dist.destroy_process_group()


def _require_single_process(workflow_name):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size != 1:
        raise RuntimeError(
            f"SAC {workflow_name} currently requires one process; WORLD_SIZE={world_size}"
        )


def _new_invocation_dir(args, workflow_name):
    output_dir = Path(args["train"]["data_dir"]).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f"{workflow_name}_", dir=output_dir))


def _reject_resume(args, workflow_name):
    if args["train"].get("resume_state_path") is not None:
        raise ValueError(
            f"SAC {workflow_name} does not support train.resume_state_path; "
            "use an actor warmstart with load_model_path or load_id"
        )


def _fresh_run_args(args, invocation_dir, trial_index, total_timesteps=None):
    trial_args = copy.deepcopy(args)
    trial_dir = invocation_dir / f"trial_{trial_index:04d}"
    trial_dir.mkdir()
    run_name = f"{invocation_dir.name}_{trial_index:04d}"

    trial_args["run_name"] = run_name
    trial_args["train"]["run_name"] = run_name
    trial_args["train"]["data_dir"] = str(trial_dir)
    trial_args["train"]["fresh_run"] = True
    if total_timesteps is not None:
        trial_args["train"]["total_timesteps"] = total_timesteps
    return trial_args


def sweep(args, env_name="puffer_drive"):
    """Run configured SAC trials and feed their downsampled metrics to a searcher."""
    _require_single_process("sweeps")
    _reject_resume(args, "sweeps")
    sweep_config = copy.deepcopy(args["sweep"])
    method = sweep_config.pop("method")
    max_runs = args["max_runs"]
    metric = sweep_config["metric"]
    points_per_run = sweep_config["downsample"]
    try:
        sweep_class = getattr(pufferlib.sweep, method)
    except AttributeError as error:
        raise ValueError(f"Invalid SAC sweep method {method!r}; see pufferlib.sweep") from error

    search = sweep_class(sweep_config)
    target_key = f"environment/{metric}"
    invocation_dir = _new_invocation_dir(args, "sweep")

    for trial_index in range(1, max_runs + 1):
        trial_args = copy.deepcopy(args)
        search.suggest(trial_args)
        total_timesteps = trial_args["train"]["total_timesteps"]
        trial_args = _fresh_run_args(trial_args, invocation_dir, trial_index)
        rng_state = ppo.capture_rng_state()
        try:
            logs = train(env_name=env_name, args=trial_args)
        finally:
            ppo.restore_rng_state({"rng_state": rng_state})
        metric_logs = [entry for entry in logs if target_key in entry]
        if not metric_logs:
            raise ValueError(f"SAC sweep trial returned no {target_key!r} metrics")

        scores = ppo.downsample([entry[target_key] for entry in metric_logs], points_per_run)
        costs = ppo.downsample([entry["uptime"] for entry in metric_logs], points_per_run)
        timesteps = ppo.downsample([entry["agent_steps"] for entry in metric_logs], points_per_run)
        for score, cost, timestep in zip(scores, costs, timesteps):
            trial_args["train"]["total_timesteps"] = timestep
            search.observe(trial_args, score, cost)
        trial_args["train"]["total_timesteps"] = total_timesteps

    return search


def controlled_exp(args, env_name="puffer_drive"):
    """Run every combination in the configured controlled SAC experiment grid."""
    _require_single_process("controlled experiments")
    _reject_resume(args, "controlled experiments")
    params = {}
    for section, section_config in args["controlled_exp"].items():
        if isinstance(section_config, dict):
            for parameter, parameter_config in section_config.items():
                if isinstance(parameter_config, dict) and "values" in parameter_config:
                    params[f"{section}.{parameter}"] = parameter_config["values"]

    if not params:
        raise ValueError("No parameters with 'values' lists found in controlled_exp")

    keys = list(params)
    combinations = list(itertools.product(*(params[key] for key in keys)))
    invocation_dir = _new_invocation_dir(args, "controlled")
    results = []
    for trial_index, combination in enumerate(combinations, 1):
        trial_args = copy.deepcopy(args)
        for key, value in zip(keys, combination):
            section, parameter = key.split(".", 1)
            trial_args[section][parameter] = value
        trial_args = _fresh_run_args(trial_args, invocation_dir, trial_index)
        logs = train(env_name=env_name, args=trial_args)
        results.append((dict(zip(keys, combination)), logs))
    return results


def profile(args, env_name="puffer_drive"):
    """Profile one bounded SAC training run and export its trace into that run."""
    _require_single_process("profiling")
    _reject_resume(args, "profiling")
    profile_config = args["profile"]
    total_timesteps = profile_config["total_timesteps"]
    invocation_dir = _new_invocation_dir(args, "profile")
    run_args = _fresh_run_args(args, invocation_dir, 1, total_timesteps=total_timesteps)

    activities = [torch.profiler.ProfilerActivity.CPU]
    device = args["train"].get("device", "cpu")
    cuda_active = str(device).startswith("cuda") and torch.cuda.is_available()
    if cuda_active:
        activities.append(torch.profiler.ProfilerActivity.CUDA)

    with torch.profiler.profile(activities=activities, record_shapes=True) as profiler:
        with torch.profiler.record_function("sac_train"):
            logs = train(env_name=env_name, args=run_args)

    trace_path = Path(run_args["train"]["data_dir"]) / "trace.json"
    profiler.export_chrome_trace(str(trace_path))
    sort_by = "cuda_time_total" if cuda_active else "cpu_time_total"
    print(profiler.key_averages().table(sort_by=sort_by, row_limit=10))
    final_agent_steps = logs[-1].get("agent_steps") if logs else None
    print(
        f"SAC profile budget={total_timesteps} received rows; "
        f"final agent_steps={final_agent_steps}; trace={trace_path}"
    )
    return str(trace_path)


def autotune(args):
    """Run PufferLib vector autotune for the training environment."""
    _require_single_process("vector autotune")
    vector_batch_size = args["vec"]["batch_size"]
    num_envs = args["vec"]["num_envs"]
    if not isinstance(num_envs, int) or isinstance(num_envs, bool) or num_envs <= 0:
        raise ValueError("SAC vector autotune requires vec.num_envs to be a positive integer")
    if vector_batch_size in ("auto", None):
        vector_batch_size = num_envs // ROLLOUT_GROUPS
    if type(vector_batch_size) is not int or vector_batch_size <= 0:
        raise ValueError(
            "SAC vector autotune requires vec.batch_size to resolve to a positive integer "
            "(environment instances, not SAC replay capacity)"
        )

    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)
    env_constructor = env_module.env_creator(args["env_name"])
    env_kwargs = dict(args["env"])
    make_env = partial(env_constructor, **env_kwargs)

    autotune_config = args["autotune"]
    supported_options = (
        "max_envs",
        "model_forward_s",
        "max_env_ram_gb",
        "max_batch_vram_gb",
        "time_per_test",
    )
    options = {key: autotune_config[key] for key in supported_options if key in autotune_config}
    # Drive resets inside step(); vector.autotune computes an unused mean of
    # its empty explicit-reset timings. Leave all other numeric warnings intact.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"^Mean of empty slice\.?$",
            category=RuntimeWarning,
            module=r"numpy\.(?:core|_core)\.fromnumeric",
        )
        warnings.filterwarnings(
            "ignore",
            message=r"^invalid value encountered in scalar divide$",
            category=RuntimeWarning,
            module=r"numpy\.(?:core|_core)\._methods",
        )
        return pufferlib.vector.autotune(make_env, batch_size=vector_batch_size, **options)


def _train_with_artifacts(args, directory):
    directory.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    cuda = str(args["train"]["device"]).startswith("cuda")
    started = time.monotonic()
    stop_reason = None
    if cuda:
        torch.cuda.set_device(local_rank)
        torch.cuda.reset_peak_memory_stats(local_rank)

    def record(logs):
        nonlocal stop_reason
        stats = {key: str(value) if isinstance(value, numbers.Real) and not math.isfinite(value)
            else value for key, value in logs.items()}
        with (directory / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(stats, sort_keys=True, allow_nan=False, default=str) + "\n")
        for key, value in logs.items():
            if "loss" in key.lower() and isinstance(value, numbers.Real):
                if math.isfinite(value):
                    continue
                stop_reason = "nonfinite_learner_loss"
                _atomic_write_json(
                    directory / "stop_reason.json", dict(stop_reason=stop_reason, metric=key))
                return True
        return False

    error = None
    try:
        train(args=args, early_stop_fn=record)
        if stop_reason:
            raise RuntimeError(stop_reason)
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        runtime = dict(rank=rank, local_rank=local_rank, device_name=None,
            elapsed_seconds=time.monotonic() - started, peak_allocated_bytes=None,
            peak_reserved_bytes=None, error=error)
        if cuda:
            visible = os.environ.get("CUDA_VISIBLE_DEVICES")
            runtime.update(device_name=torch.cuda.get_device_name(local_rank),
                cuda_device_index=local_rank,
                cuda_visible_id=visible.split(",")[local_rank] if visible else str(local_rank),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(local_rank),
                peak_reserved_bytes=torch.cuda.max_memory_reserved(local_rank))
        _atomic_write_json(directory / f"rank_{rank}_runtime.json", runtime)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"train": train, "eval": eval, "export": export, "sweep": sweep,
        "controlled_exp": controlled_exp, "profile": profile, "autotune": autotune}
    if len(argv) < 2 or argv[0] not in commands:
        raise SystemExit(
            "Usage: puffer-sac {train,eval,export,sweep,controlled_exp,profile,autotune} "
            "RECIPE.yaml|puffer_drive [benchmark] [key=value ...]")
    command, source, *overrides = argv
    benchmark = None
    if (command == "eval" and overrides
        and "=" not in overrides[0] and not overrides[0].startswith("~")
    ):
        benchmark = overrides.pop(0)
    recipe = source if source.endswith((".yaml", ".yml")) else None
    env_name = "puffer_drive" if recipe else source
    args = load_config(env_name, overrides=overrides, recipe=recipe, actor_only=command in ("eval", "export"))
    if command == "train" and os.environ.get("SAC_ARTIFACT_DIR"):
        _train_with_artifacts(args, Path(os.environ["SAC_ARTIFACT_DIR"]))
    elif command == "eval":
        eval(env_name, args, benchmark)
    elif command == "autotune":
        autotune(args)
    else:
        commands[command](args=args, env_name=env_name)


if __name__ == "__main__":
    main()
