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


STATE_VERSION = 5
ACTOR_EXPORT_FORMAT = "pufferdrive-sac-actor"
ACTOR_EXPORT_VERSION = 1
DEFAULT_ENTROPY_FRACTION = 0.98
FINAL_OBSERVATIONS_INFO_KEY = "_pufferlib_final_observations"
DDP = nn.parallel.DistributedDataParallel
SEQUENCE_ESTIMATORS = ("pql", "retrace")


def _is_finite_real(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and math.isfinite(value)


def _validate_return_estimator(config, replay=None):
    estimator = config.get("return_estimator", "n_step")
    if estimator not in ("n_step", *SEQUENCE_ESTIMATORS):
        raise ValueError("return_estimator must be n_step, pql or retrace")
    n_steps = config["n_steps"]
    if type(n_steps) is not int or n_steps <= 0:
        raise ValueError("n_steps must be a positive integer")
    for name in SEQUENCE_ESTIMATORS:
        horizon = config.get(f"{name}_horizon", DEFAULT_CONFIG[f"{name}_horizon"])
        if type(horizon) is not int or horizon <= 0:
            raise ValueError(f"{name}_horizon must be a positive integer")
        trace_lambda = config.get(f"{name}_lambda", DEFAULT_CONFIG[f"{name}_lambda"])
        if not _is_finite_real(trace_lambda) or not 0 <= trace_lambda <= 1:
            raise ValueError(f"{name}_lambda must be in [0, 1]")
    convention = config.get("pql_entropy_convention", "soft_each_return_endpoint")
    if convention != "soft_each_return_endpoint":
        raise ValueError("PQL requires soft_each_return_endpoint")
    if estimator == "n_step":
        return estimator
    if n_steps != 1:
        raise ValueError(f"{estimator.upper()} requires raw one-step transitions")
    if replay is not None:
        if not isinstance(replay, SequenceReplay) or len(replay):
            raise ValueError(f"{estimator.upper()} requires an empty SequenceReplay")
        if (replay.behavior_logprobs is not None) != (estimator == "retrace"):
            raise ValueError(f"Behavior log-probability storage does not match {estimator} replay")
    return estimator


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
    env="puffer_drive", device="cpu", seed=0, run_name="sac", batch_size=10_000,
    minibatch_size=256, max_minibatch_size=256, update_epochs=1, n_steps=1,
    return_estimator="n_step", pql_horizon=128, pql_lambda=0.95,
    pql_entropy_convention="soft_each_return_endpoint", retrace_horizon=128, retrace_lambda=0.95,
    total_timesteps=None, gamma=0.99, replay_update_ratio=0.1,
    learning_rate=3e-4, critic_learning_rate=3e-4, alpha_learning_rate=3e-4,
    optimizer="adam", adam_beta1=0.9, adam_beta2=0.999, adam_eps=1e-8, adam_weight_decay=0.0,
    max_grad_norm=None, amp=False, precision="float32", compile=False, compile_mode="default",
    compile_fullgraph=False, cpu_offload=True,
    initial_alpha=0.2, learn_alpha=True, critic_entropy_in_target=True,
    target_entropy=None, target_entropy_schedule="constant", target_entropy_ema_decay=0.999,
    target_entropy_mean_threshold=0.01, target_entropy_std_threshold=0.05,
    target_entropy_decay_factor=0.9, target_entropy_required_count=None,
    target_entropy_force_decay_steps=None,
    tau=0.005, torch_deterministic=False,
    anneal_lr=False, checkpoint_interval=50, final_model_name="final_model.pt",
    resume_state_path=None,
    fresh_run=False, log_collapse_diagnostics=False,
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


def resolve_sac_batch_sizes(config, vecenv):
    capacity = config.get("batch_size", DEFAULT_CONFIG["batch_size"])
    logical = config.get("minibatch_size", DEFAULT_MINIBATCH_SIZE)
    micro = config.get("max_minibatch_size", DEFAULT_MINIBATCH_SIZE)
    for key, value in (("batch_size", capacity), ("minibatch_size", logical)):
        if value != "auto" and (type(value) is not int or value <= 0):
            raise ValueError(f"{key} must be a positive integer or auto")
    if type(micro) is not int or micro <= 0:
        raise ValueError("max_minibatch_size must be a positive integer")
    if logical == "auto":
        logical = DEFAULT_MINIBATCH_SIZE
        if capacity != "auto":
            logical = min(logical, capacity)
    if capacity == "auto":
        capacity = max(vecenv.agents_per_batch, logical)
    return dict(config, batch_size=capacity, minibatch_size=logical, max_minibatch_size=micro)


def load_config(env_name="puffer_drive", config_dir=None, overrides=None, *, recipe=None):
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
            "replay_update_ratio": (0.05, 0.1, 0.5),
        }
        search = {key: dict(min=low, mean=mean, max=high, scale="auto",
            distribution="logit_normal" if key in ("tau", "replay_update_ratio") else "log_normal")
            for key, (low, mean, high) in search_ranges.items()}
        base.sweep = dict(
            method="Random", metric="score", goal="maximize", downsample=5, train=search)
        base.controlled_exp = dict(train=dict(initial_alpha=dict(values=[0.1, 0.2]),
            tau=dict(values=[0.005, 0.01]), replay_update_ratio=dict(values=[0.05, 0.1])))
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
    if unknown:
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


class TensorReplay:
    """Fixed-capacity transition storage; fields follow learner batch order."""

    def __init__(self, capacity, observation_shape, device="cpu", pin_memory=False):
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self.observation_shape = tuple(observation_shape)
        self.device = torch.device(device)
        self.pin_memory = bool(pin_memory and self.device.type == "cpu")
        placement = dict(device=self.device, pin_memory=self.pin_memory)
        self.observations = torch.empty(
            (capacity, *observation_shape), dtype=torch.float32, **placement)
        self.actions = torch.empty(capacity, dtype=torch.int64, **placement)
        self.rewards = torch.empty(capacity, dtype=torch.float32, **placement)
        self.next_observations = torch.empty_like(self.observations, **placement)
        self.discounts = torch.empty(capacity, dtype=torch.float32, **placement)
        self.fields = (self.observations, self.actions, self.rewards,
            self.next_observations, self.discounts)
        self._size = 0

    def __len__(self):
        return self._size

    def add(self, observations, actions, rewards, next_observations, discounts):
        batch_size = observations.shape[0]
        end = self._size + batch_size
        if end > self.capacity:
            raise ValueError(
                f"Replay capacity exceeded: cannot append {batch_size} rows "
                f"to {self._size} of {self.capacity} occupied slots"
            )
        destination = slice(self._size, end)
        transition = observations, actions, rewards, next_observations, discounts
        for storage, values in zip(self.fields, transition):
            storage[destination].copy_(values)
        self._size = end

    def replace(self, indices, observations, actions, rewards, next_observations, discounts):
        indices = indices.to(device=self.device)
        transition = observations, actions, rewards, next_observations, discounts
        for storage, values in zip(self.fields, transition):
            storage[indices] = values.to(device=self.device)

    def get_batch(self, indices):
        indices = indices.to(device=self.device)
        if not self.pin_memory:
            return tuple(storage[indices] for storage in self.fields)
        batches = []
        for storage in self.fields:
            batch = torch.empty(
                (indices.numel(), *storage.shape[1:]), dtype=storage.dtype,
                device=self.device, pin_memory=True,
            )
            torch.index_select(storage, 0, indices, out=batch)
            batches.append(batch)
        return tuple(batches)


class NStepAccumulator:
    """Build per-agent n-step rows and flush shorter suffixes at boundaries."""

    def __init__(
        self, num_agents, observation_shape, n_steps, gamma, device="cpu",
        pin_memory=False,
    ):
        for name, value in (("num_agents", num_agents), ("n_steps", n_steps)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if (not isinstance(gamma, (int, float)) or isinstance(gamma, bool)
                or not math.isfinite(gamma) or gamma < 0 or gamma > 1):
            raise ValueError("gamma must be a finite number between zero and one")
        self.num_agents = num_agents
        self.observation_shape = tuple(observation_shape)
        self.n_steps = n_steps
        self.gamma = float(gamma)
        self.device = torch.device(device)
        self.pin_memory = bool(pin_memory and self.device.type == "cpu")
        ring_shape = (num_agents, n_steps)
        self._observations = self._empty((*ring_shape, *self.observation_shape), torch.float32)
        self._actions = self._empty(ring_shape, torch.int64)
        self._rewards = self._empty(ring_shape, torch.float32)
        self._last_next_observations = self._empty(
            (num_agents, *self.observation_shape), torch.float32,
        )
        self._counts = self._empty((num_agents,), torch.int64)
        self._write_positions = self._empty((num_agents,), torch.int64)
        self._counts.zero_()
        self._write_positions.zero_()

    def _empty(self, shape, dtype):
        return torch.empty(
            shape, dtype=dtype, device=self.device, pin_memory=self.pin_memory,
        )

    @property
    def pending_count(self):
        return int(self._counts.sum().item())

    def clear(self):
        self._counts.zero_()
        self._write_positions.zero_()

    def append(
        self, agent_ids, observations, actions, rewards, next_observations,
        terminals, truncations,
    ):
        agent_ids = torch.as_tensor(agent_ids, device=self.device, dtype=torch.long)
        if agent_ids.numel() == 0:
            return self._empty_result()
        observations = torch.as_tensor(observations, device=self.device, dtype=torch.float32)
        actions = torch.as_tensor(actions, device=self.device, dtype=torch.long)
        rewards = torch.as_tensor(rewards, device=self.device, dtype=torch.float32)
        next_observations = torch.as_tensor(
            next_observations, device=self.device, dtype=torch.float32)
        terminals = torch.as_tensor(terminals, device=self.device, dtype=torch.bool)
        truncations = torch.as_tensor(truncations, device=self.device, dtype=torch.bool)
        write_positions = self._write_positions[agent_ids]
        self._observations[agent_ids, write_positions] = observations
        self._actions[agent_ids, write_positions] = actions
        self._rewards[agent_ids, write_positions] = rewards
        self._last_next_observations[agent_ids] = next_observations
        new_counts = self._counts[agent_ids] + 1
        self._write_positions[agent_ids] = (write_positions + 1) % self.n_steps
        self._counts[agent_ids] = new_counts

        boundaries = terminals | truncations
        emission_counts = torch.where(
            boundaries, new_counts,
            torch.where(new_counts == self.n_steps, new_counts, torch.zeros_like(new_counts)),
        )
        emitting = emission_counts > 0
        emitted = self._emit_prefixes(
            agent_ids[emitting], emission_counts[emitting],
            self._write_positions[agent_ids[emitting]], next_observations[emitting],
            terminals[emitting],
            torch.where(
                boundaries[emitting], torch.ones_like(emission_counts[emitting]),
                emission_counts[emitting],
            ),
        )
        self._counts[agent_ids] = torch.where(
            boundaries, torch.zeros_like(new_counts),
            torch.clamp(new_counts, max=self.n_steps - 1),
        )
        return emitted

    def flush(self, agent_ids=None):
        if agent_ids is None:
            selected = torch.arange(self.num_agents, device=self.device)
        else:
            selected = torch.as_tensor(agent_ids, device=self.device, dtype=torch.long)
        pending = self._counts[selected] > 0
        selected = selected[pending]
        if selected.numel() == 0:
            return self._empty_result()
        counts = self._counts[selected]
        emitted = self._emit_prefixes(
            selected, counts, self._write_positions[selected],
            self._last_next_observations[selected],
        )
        self._counts[selected] = 0
        return emitted

    def _emit_prefixes(
        self, agent_ids, counts, write_positions, successor_observations,
        terminals=None, minimum_horizons=None,
    ):
        if agent_ids.numel() == 0:
            return self._empty_result()
        if terminals is None:
            terminals = torch.zeros_like(counts, dtype=torch.bool)
        if minimum_horizons is None:
            minimum_horizons = torch.ones_like(counts)
        observation_rows = []
        action_rows = []
        reward_rows = []
        next_observation_rows = []
        discount_rows = []
        horizon_rows = []
        accumulated_rewards = torch.zeros(
            agent_ids.numel(), dtype=torch.float32, device=self.device,
        )
        for horizon in range(1, self.n_steps + 1):
            available = counts >= horizon
            if not bool(torch.any(available)):
                break
            available_ids = agent_ids[available]
            start_positions = (write_positions[available] - horizon) % self.n_steps
            accumulated_rewards[available] = (
                self._rewards[available_ids, start_positions]
                + self.gamma * accumulated_rewards[available]
            )
            ready = available & (minimum_horizons <= horizon)
            if not bool(torch.any(ready)):
                continue
            ready_ids = agent_ids[ready]
            start_positions = (write_positions[ready] - horizon) % self.n_steps
            observation_rows.append(self._observations[ready_ids, start_positions])
            action_rows.append(self._actions[ready_ids, start_positions])
            reward_rows.append(accumulated_rewards[ready])
            next_observation_rows.append(successor_observations[ready])
            discounts = torch.full(
                (ready_ids.numel(),), self.gamma ** horizon,
                dtype=torch.float32, device=self.device,
            )
            discounts[terminals[ready]] = 0
            discount_rows.append(discounts)
            horizon_rows.append(torch.full(
                (ready_ids.numel(),), horizon, dtype=torch.int64, device=self.device,
            ))
        return self._pack_result(
            observation_rows, action_rows, reward_rows,
            next_observation_rows, discount_rows, horizon_rows,
        )

    def _empty_result(self):
        return (
            (
                self._empty((0, *self.observation_shape), torch.float32),
                self._empty((0,), torch.int64), self._empty((0,), torch.float32),
                self._empty((0, *self.observation_shape), torch.float32),
                self._empty((0,), torch.float32),
            ),
            self._empty((0,), torch.int64),
        )

    def _pack_result(
        self, observation_rows, action_rows, reward_rows,
        next_observation_rows, discount_rows, horizon_rows,
    ):
        if not observation_rows:
            return self._empty_result()
        batches = tuple(torch.cat(rows) for rows in (
            observation_rows, action_rows, reward_rows,
            next_observation_rows, discount_rows, horizon_rows,
        ))
        if self.pin_memory:
            pinned = []
            for batch in batches:
                destination = self._empty(tuple(batch.shape), batch.dtype)
                destination.copy_(batch)
                pinned.append(destination)
            batches = tuple(pinned)
        return batches[:5], batches[5]


class SequenceReplay:
    """FIFO replay with generation-checked per-agent links for multi-step targets."""

    def __init__(
        self, capacity, observation_shape, num_agents, device="cpu", pin_memory=False,
        *, store_behavior_logprobs=False,
    ):
        for name, value in (("capacity", capacity), ("num_agents", num_agents)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        requested_device = torch.device(device)
        self.transitions = TensorReplay(
            capacity, observation_shape, requested_device,
            pin_memory and requested_device.type == "cpu",
        )
        self.capacity = self.transitions.capacity
        self.device = self.transitions.device
        self.pin_memory = self.transitions.pin_memory
        self.observation_shape = self.transitions.observation_shape
        self.num_agents = num_agents
        self.behavior_logprobs = (
            torch.empty_like(self.transitions.rewards, pin_memory=self.pin_memory)
            if store_behavior_logprobs else None
        )
        self._valid = torch.zeros(capacity, dtype=torch.bool)
        self._generation = torch.zeros(capacity, dtype=torch.int64)
        self._agent_ids = torch.full((capacity,), -1, dtype=torch.int64)
        self._terminals = torch.zeros(capacity, dtype=torch.bool)
        self._truncations = torch.zeros(capacity, dtype=torch.bool)
        self._previous_indices = torch.full((capacity,), -1, dtype=torch.int64)
        self._previous_generations = torch.full((capacity,), -1, dtype=torch.int64)
        self._next_indices = torch.full((capacity,), -1, dtype=torch.int64)
        self._next_generations = torch.full((capacity,), -1, dtype=torch.int64)
        self._insertion_steps = torch.zeros(capacity, dtype=torch.int64)
        self._tail_indices = torch.full((num_agents,), -1, dtype=torch.int64)
        self._tail_generations = torch.full((num_agents,), -1, dtype=torch.int64)
        self._next_slot = 0
        self._insertion_clock = 0
        self._overwrite_cuts_since_plan = 0
        self._gap_cuts_since_plan = 0
        self._stale_link_cuts_since_plan = 0
        self.last_plan_metrics = {}
        self.last_suffix_length_counts = torch.zeros(1, dtype=torch.int64)

    def __len__(self):
        return len(self.transitions)

    def get_batch(self, indices):
        return self.transitions.get_batch(indices)

    def get_behavior_actions(self, indices):
        indices = indices.to(self.device)
        return self.transitions.actions[indices], self.behavior_logprobs[indices]

    def get_sequence_metadata(self, indices):
        indices = torch.as_tensor(indices, device="cpu", dtype=torch.int64)
        if indices.numel() and bool(torch.any((indices < 0) | (indices >= self.capacity))):
            raise ValueError("indices must be within replay capacity")
        return {
            "agent_ids": self._agent_ids[indices].clone(),
            "terminals": self._terminals[indices].clone(),
            "truncations": self._truncations[indices].clone(),
            "generations": self._generation[indices].clone(),
        }

    def clear_links(self):
        self._tail_indices.fill_(-1)
        self._tail_generations.fill_(-1)

    def reset_collection_metrics(self):
        self._overwrite_cuts_since_plan = 0
        self._gap_cuts_since_plan = 0
        self._stale_link_cuts_since_plan = 0
        for name in ("cut_overwrite_count", "cut_gap_count", "cut_stale_generation_count"):
            if name in self.last_plan_metrics:
                self.last_plan_metrics[name] = 0

    def break_chains(self, agent_ids):
        selected = torch.unique(self._agent_id_tensor(agent_ids))
        if selected.numel() == 0:
            return
        tails = self._tail_indices[selected]
        generations = self._tail_generations[selected]
        has_tail = tails >= 0
        safe = tails.clamp_min(0)
        has_tail &= self._valid[safe]
        has_tail &= self._generation[safe] == generations
        has_tail &= ~self._terminals[safe] & ~self._truncations[safe]
        self._gap_cuts_since_plan += int(has_tail.sum())
        self._tail_indices[selected] = -1
        self._tail_generations[selected] = -1

    def add_sequence(
        self, agent_ids, observations, actions, rewards, next_observations,
        discounts, terminals, truncations, *, behavior_logprobs=None,
    ):
        agent_ids = self._agent_id_tensor(agent_ids)
        batch_size = agent_ids.numel()
        observations = torch.as_tensor(observations, device=self.device, dtype=torch.float32)
        next_observations = torch.as_tensor(
            next_observations, device=self.device, dtype=torch.float32,
        )
        actions = torch.as_tensor(actions, device=self.device, dtype=torch.int64)
        rewards = torch.as_tensor(rewards, device=self.device, dtype=torch.float32)
        discounts = torch.as_tensor(discounts, device=self.device, dtype=torch.float32)
        terminals = torch.as_tensor(terminals, device="cpu", dtype=torch.bool)
        truncations = torch.as_tensor(truncations, device="cpu", dtype=torch.bool)
        if batch_size == 0:
            return

        terminal_values = terminals
        truncation_values = truncations & ~terminal_values
        discount_values = discounts.clone()
        discount_values[terminal_values.to(self.device)] = 0
        transition = observations, actions, rewards, next_observations, discount_values
        fields = list(zip(self.transitions.fields, transition))
        if self.behavior_logprobs is not None:
            behavior_logprobs = torch.as_tensor(behavior_logprobs, device=self.device, dtype=torch.float32)
            if behavior_logprobs.shape != (batch_size,):
                raise ValueError("Retrace requires one behavior log-probability per action")
            fields.append((self.behavior_logprobs, behavior_logprobs))

        incoming = torch.arange(batch_size, dtype=torch.int64)
        retained_start = max(0, batch_size - self.capacity)
        retained_rows = incoming[retained_start:]
        retained_count = retained_rows.numel()
        start_slot = self._next_slot
        retained_slots = (start_slot + retained_rows) % self.capacity
        if batch_size >= self.capacity and len(self):
            self._evict_slots(torch.nonzero(self._valid, as_tuple=False).flatten())
        else:
            self._evict_slots(retained_slots[self._valid[retained_slots]])

        retained_agents = agent_ids[retained_rows]
        previous = self._tail_indices[retained_agents].clone()
        previous_generations = self._tail_generations[retained_agents].clone()
        has_previous = previous >= 0
        safe_previous = previous.clamp_min(0)
        has_previous &= self._valid[safe_previous]
        has_previous &= self._generation[safe_previous] == previous_generations
        has_previous &= self._agent_ids[safe_previous] == retained_agents
        has_previous &= ~self._terminals[safe_previous] & ~self._truncations[safe_previous]

        generations = self._generation[retained_slots] + 1
        destination = retained_slots.to(self.device)
        source = retained_rows.to(self.device)
        for storage, values in fields:
            storage[destination] = values[source]
        self._generation[retained_slots] = generations
        self._valid[retained_slots] = True
        self._agent_ids[retained_slots] = retained_agents
        self._terminals[retained_slots] = terminal_values[retained_rows]
        self._truncations[retained_slots] = truncation_values[retained_rows]
        self._previous_indices[retained_slots] = torch.where(has_previous, previous, -1)
        self._previous_generations[retained_slots] = torch.where(
            has_previous, previous_generations, -1,
        )
        self._next_indices[retained_slots] = -1
        self._next_generations[retained_slots] = -1
        self._insertion_steps[retained_slots] = self._insertion_clock + retained_rows + 1
        predecessor = previous[has_previous]
        self._next_indices[predecessor] = retained_slots[has_previous]
        self._next_generations[predecessor] = generations[has_previous]

        ending = terminal_values[retained_rows] | truncation_values[retained_rows]
        continuing_agents = retained_agents[~ending]
        self._tail_indices[continuing_agents] = retained_slots[~ending]
        self._tail_generations[continuing_agents] = generations[~ending]
        self._tail_indices[retained_agents[ending]] = -1
        self._tail_generations[retained_agents[ending]] = -1
        self._insertion_clock += batch_size
        self._next_slot = (start_slot + batch_size) % self.capacity
        self.transitions._size = min(self.capacity, len(self) + retained_count)

    def build_epoch_batches(self, horizon, logical_batch_size):
        """Shuffle disjoint chain segments into logical batches and local offsets."""
        for name, value in (("horizon", horizon), ("logical_batch_size", logical_batch_size)):
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        resident = torch.nonzero(self._valid, as_tuple=False).flatten()
        row_count = resident.numel()
        self.last_suffix_length_counts = torch.zeros(1, dtype=torch.int64)
        if row_count == 0:
            self.last_plan_metrics = self._empty_metrics()
            return []

        successors, predecessors, stale_count = self._resident_links(resident)
        self._stale_link_cuts_since_plan += stale_count
        ordered, roots, depths = self._ordered_chain_rows(resident, predecessors)
        chain_start = torch.ones(row_count, dtype=torch.bool)
        chain_start[1:] = roots[1:] != roots[:-1]
        chain_ids = torch.cumsum(chain_start.to(torch.int64), 0) - 1
        chain_starts = torch.nonzero(chain_start, as_tuple=False).flatten()
        chain_lengths = torch.cat((chain_starts[1:], torch.tensor([row_count]))) - chain_starts
        group_ids = chain_ids * (self.capacity + 1) + torch.div(
            depths, horizon, rounding_mode="floor",
        )
        segment_start = torch.ones(row_count, dtype=torch.bool)
        segment_start[1:] = group_ids[1:] != group_ids[:-1]
        segment_starts = torch.nonzero(segment_start, as_tuple=False).flatten()
        segment_ends = torch.cat((segment_starts[1:], torch.tensor([row_count])))
        segment_lengths = segment_ends - segment_starts
        at_horizon = (depths + 1).remainder(horizon) == 0
        horizon_cuts = int(at_horizon.sum()) - int(
            (at_horizon & (successors[ordered] < 0)).sum()
        )

        segment_count = segment_lengths.numel()
        segment_order = torch.randperm(segment_count)
        row_segment_ids = torch.cumsum(segment_start.to(torch.int64), 0) - 1
        segment_ranks = torch.empty(segment_count, dtype=torch.int64)
        segment_ranks[segment_order] = torch.arange(segment_count, dtype=torch.int64)
        row_positions = torch.arange(row_count, dtype=torch.int64)
        within_segment = row_positions - segment_starts[row_segment_ids]
        maximum_segment_length = int(segment_lengths.max())
        shuffle_keys = (
            segment_ranks[row_segment_ids] * (maximum_segment_length + 1) + within_segment
        )
        shuffled_order = torch.argsort(shuffle_keys)
        shuffled_indices = ordered[shuffled_order]
        shuffled_ends = torch.cumsum(segment_lengths[segment_order], 0)
        logical_boundaries = (
            torch.arange(logical_batch_size, row_count, logical_batch_size, dtype=torch.int64)
            if logical_batch_size < row_count else torch.zeros(0, dtype=torch.int64)
        )
        boundaries = torch.unique(torch.cat((
            torch.tensor([0, row_count]), shuffled_ends, logical_boundaries,
        )), sorted=True)
        logical_cuts = int((~torch.isin(logical_boundaries, shuffled_ends)).sum())
        plans = []
        for start in range(0, row_count, logical_batch_size):
            end = min(start + logical_batch_size, row_count)
            indices = shuffled_indices[start:end].clone()
            offsets = boundaries[(boundaries >= start) & (boundaries <= end)] - start
            plans.append((indices, offsets.clone()))

        suffix_lengths = self._suffix_lengths(boundaries, row_count)
        self.last_suffix_length_counts = torch.bincount(
            suffix_lengths, minlength=int(suffix_lengths.max()) + 1,
        ).to(dtype=torch.int64, device="cpu")
        ages = self._insertion_clock - self._insertion_steps[resident]
        chain_lengths = chain_lengths.to(torch.float32)
        suffix_lengths_float = suffix_lengths.to(torch.float32)
        terminal_count = int(self._terminals[resident].sum())
        truncation_count = int(self._truncations[resident].sum())
        chain_end_count = int((successors[resident] < 0).sum())
        self.last_plan_metrics = {
            "row_count": int(row_count), "segment_count": int(segment_count),
            "logical_batch_count": len(plans),
            "sequence_length_mean": float(chain_lengths.mean()),
            "sequence_length_median": float(torch.quantile(chain_lengths, 0.5)),
            "sequence_length_p90": float(torch.quantile(chain_lengths, 0.9)),
            "sequence_length_max": int(chain_lengths.max()),
            "segment_length_mean": float(segment_lengths.float().mean()),
            "segment_length_max": int(segment_lengths.max()),
            "target_suffix_length_mean": float(suffix_lengths_float.mean()),
            "target_suffix_length_median": float(torch.quantile(suffix_lengths_float, 0.5)),
            "target_suffix_length_p90": float(torch.quantile(suffix_lengths_float, 0.9)),
            "target_suffix_length_max": int(suffix_lengths.max()),
            "target_suffix_fraction_ge_32": float((suffix_lengths >= 32).float().mean()),
            "target_suffix_fraction_ge_64": float((suffix_lengths >= 64).float().mean()),
            "target_suffix_fraction_ge_128": float((suffix_lengths >= 128).float().mean()),
            "cut_terminal_count": terminal_count,
            "cut_truncation_count": truncation_count,
            "cut_unlinked_chain_end_count": chain_end_count - terminal_count - truncation_count,
            "cut_overwrite_count": int(self._overwrite_cuts_since_plan),
            "cut_gap_count": int(self._gap_cuts_since_plan),
            "cut_stale_generation_count": int(self._stale_link_cuts_since_plan),
            "cut_horizon_count": horizon_cuts, "cut_logical_batch_count": logical_cuts,
            "replay_age_mean": float(ages.float().mean()),
            "replay_age_median": float(torch.quantile(ages.float(), 0.5)),
            "replay_age_p90": float(torch.quantile(ages.float(), 0.9)),
            "replay_age_max": int(ages.max()),
        }
        return plans

    def _evict_slots(self, slots):
        active = slots
        if active.numel() == 0:
            return
        old_generations = self._generation[active]
        previous = self._previous_indices[active]
        following = self._next_indices[active]
        prev_generation = self._previous_generations[active]
        next_generation = self._next_generations[active]
        previous = previous[(previous >= 0) & (self._generation[previous] == prev_generation)]
        following = following[(following >= 0) & (self._generation[following] == next_generation)]
        # Count each broken edge once when both of its endpoints are evicted together.
        outside = (~torch.isin(previous, active)).sum()
        self._overwrite_cuts_since_plan += int(outside) + following.numel()
        self._next_indices[previous] = -1
        self._next_generations[previous] = -1
        self._previous_indices[following] = -1
        self._previous_generations[following] = -1

        agents = self._agent_ids[active]
        stale_tail = (self._tail_indices[agents] == active) & (
            self._tail_generations[agents] == old_generations
        )
        if bool(stale_tail.any()):
            self._tail_indices[agents[stale_tail]] = -1
            self._tail_generations[agents[stale_tail]] = -1
        self._previous_indices[active] = -1
        self._previous_generations[active] = -1
        self._next_indices[active] = -1
        self._next_generations[active] = -1
        self._valid[active] = False

    def _resident_links(self, resident):
        successors = torch.full((self.capacity,), -1, dtype=torch.int64)
        predecessors = torch.full_like(successors, -1)
        stale_count = 0
        for forward, indices, generations in (
            (True, self._next_indices, self._next_generations),
            (False, self._previous_indices, self._previous_generations),
        ):
            links = indices[resident]
            present = links >= 0
            current = present & (self._generation[links] == generations[resident])
            stale = resident[present & ~current]
            stale_count += stale.numel()
            indices[stale] = -1
            generations[stale] = -1
            if forward:
                successors[resident[current]] = links[current]
                predecessors[links[current]] = resident[current]
        return successors, predecessors, stale_count

    def _ordered_chain_rows(self, resident_indices, predecessors):
        ancestor = predecessors.clone()
        roots = torch.arange(self.capacity, dtype=torch.int64)
        depths = torch.zeros(self.capacity, dtype=torch.int64)
        depths[resident_indices] = (predecessors[resident_indices] >= 0).to(torch.int64)
        for _ in range(max(1, math.ceil(math.log2(self.capacity + 1)))):
            active = ancestor >= 0
            safe = ancestor.clamp_min(0)
            depths += torch.where(active, depths[safe], torch.zeros_like(depths))
            roots = torch.where(active, roots[safe], roots)
            ancestor = torch.where(active, ancestor[safe], -1)
        roots = roots[resident_indices]
        depths = depths[resident_indices]
        order = torch.argsort(roots * self.capacity + depths)
        ordered = resident_indices[order]
        roots = roots[order]
        depths = depths[order]
        return ordered, roots, depths

    @staticmethod
    def _suffix_lengths(boundaries, row_count):
        positions = torch.arange(row_count, dtype=torch.int64)
        ends = boundaries[1:]
        segment_ids = torch.searchsorted(ends, positions, right=True)
        return ends[segment_ids] - positions

    def _empty_metrics(self):
        metrics = {
            "row_count": 0, "segment_count": 0, "logical_batch_count": 0,
            "sequence_length_mean": 0.0, "sequence_length_median": 0.0,
            "sequence_length_p90": 0.0, "sequence_length_max": 0,
            "segment_length_mean": 0.0, "segment_length_max": 0,
            "target_suffix_length_mean": 0.0, "target_suffix_length_median": 0.0,
            "target_suffix_length_p90": 0.0, "target_suffix_length_max": 0,
            "target_suffix_fraction_ge_32": 0.0, "target_suffix_fraction_ge_64": 0.0,
            "target_suffix_fraction_ge_128": 0.0, "cut_terminal_count": 0,
            "cut_truncation_count": 0, "cut_unlinked_chain_end_count": 0,
            "cut_horizon_count": 0, "cut_logical_batch_count": 0,
            "replay_age_mean": 0.0, "replay_age_median": 0.0,
            "replay_age_p90": 0.0, "replay_age_max": 0,
        }
        metrics.update(
            cut_overwrite_count=int(self._overwrite_cuts_since_plan),
            cut_gap_count=int(self._gap_cuts_since_plan),
            cut_stale_generation_count=int(self._stale_link_cuts_since_plan),
        )
        return metrics

    @staticmethod
    def _agent_id_tensor(values):
        return torch.as_tensor(values, device="cpu", dtype=torch.int64)


def _rows_by_suffix_depth(segment_offsets, device):
    """Visit packed segments from their last row back to their first."""
    offsets = torch.as_tensor(segment_offsets, device="cpu", dtype=torch.int64)
    starts = offsets[:-1]
    lengths = offsets[1:] - starts
    maximum_length = int(lengths.max())
    row_groups = []
    group_offsets = [0]
    for depth in range(1, maximum_length + 1):
        active = lengths >= depth
        row_groups.append(starts[active] + lengths[active] - depth)
        group_offsets.append(group_offsets[-1] + int(active.sum()))
    grouped_rows = torch.cat(row_groups).to(device=device)
    for depth in range(1, maximum_length + 1):
        yield grouped_rows[group_offsets[depth - 1]:group_offsets[depth]]


@torch.no_grad()
def compute_pql_targets(rewards, discounts, next_values, segment_offsets, trace_lambda):
    """Scan backward by suffix depth across all segments in the logical batch."""
    rewards = torch.as_tensor(rewards, dtype=torch.float32)
    device = rewards.device
    discounts = torch.as_tensor(discounts, device=device, dtype=torch.float32)
    next_values = torch.as_tensor(next_values, device=device, dtype=torch.float32)
    targets = torch.empty_like(rewards)
    if rewards.numel() == 0:
        return targets.detach()
    for depth, rows in enumerate(_rows_by_suffix_depth(segment_offsets, device), start=1):
        if depth == 1:
            targets[rows] = rewards[rows] + discounts[rows] * next_values[rows]
        else:
            targets[rows] = rewards[rows] + discounts[rows] * (
                (1.0 - trace_lambda) * next_values[rows]
                + trace_lambda * targets[rows + 1]
            )
    return targets.detach()


@torch.no_grad()
def compute_retrace_targets(one_step_targets, discounts, trace_coefficients, recorded_q,
                           segment_offsets):
    """Each successor contributes its own clipped correction to the preceding row."""
    targets = one_step_targets.detach().clone()
    if targets.numel() == 0:
        return targets
    groups = _rows_by_suffix_depth(segment_offsets, targets.device)
    for rows in itertools.islice(groups, 1, None):
        successors = rows + 1
        correction = trace_coefficients[successors] * (targets[successors] - recorded_q[successors])
        targets[rows] += discounts[rows] * correction
    return targets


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
    _METRIC_COUNT = 10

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
    )

    def __init__(self, device):
        self.device = torch.device(device)
        self.sums = torch.zeros(self._METRIC_COUNT, device=self.device, dtype=torch.float64)
        self.counts = torch.zeros_like(self.sums)
        self.maxima = torch.full_like(self.sums, -torch.inf)
        self.minima = torch.full_like(self.sums, torch.inf)

    @torch.no_grad()
    def add_policy(self, logits, probabilities, minimum_q, alpha):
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
        if scores.numel() == 0:
            raise ValueError("Experience filtering requires a nonempty candidate batch")
        finite = (torch.isfinite(scores) & (scores >= 0)).all().to(torch.int32)
        if self.distributed:
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
        if not finite.item():
            raise FloatingPointError("SAC TD-error scores must be finite and nonnegative")

        current_max = scores.max()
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
    """Discrete SAC over a fixed replay capacity.

    Receive masks qualify the preceding action. Truncations bootstrap from
    their pre-reset observations. agent_steps counts all received rows globally.
    """

    def __init__(
        self, config, vecenv=None, policy=None, critic=None, replay=None,
        logger=None, *, reset_env=True,
    ):
        if vecenv is None or policy is None or critic is None or replay is None:
            raise NotImplementedError(
                "Supply vecenv, policy, critic and replay to PuffeSAC, "
                "or use train(...) to construct Drive components from configuration."
            )
        if config is None:
            raise ValueError("Supply a SAC training config dictionary")
        if not isinstance(config.get("log_collapse_diagnostics", False), bool):
            raise ValueError("log_collapse_diagnostics must be a boolean")

        config = {**DEFAULT_CONFIG, **config}
        config["experience_filter"] = _normalize_experience_filter_config(
            config.get("experience_filter")
        )
        if config["experience_filter"] is not None:
            _validate_filter_forward(critic, "critic")
            if config["experience_filter"]["apply_to"] == "actor_critic":
                _validate_filter_forward(policy, "actor")
        config = resolve_sac_batch_sizes(config, vecenv)
        _validate_return_estimator(config, replay)
        if config["return_estimator"] in SEQUENCE_ESTIMATORS:
            if (replay.capacity != config["batch_size"] or replay.num_agents != vecenv.num_agents
                    or replay.observation_shape != tuple(vecenv.single_observation_space.shape)):
                raise ValueError(
                    "Sequence replay capacity, observation shape and agent count must match configuration"
                )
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
                    "initial_alpha", "replay_update_ratio", "tau", "adam_eps"):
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
        if config["replay_update_ratio"] > 1:
            raise ValueError("Require replay_update_ratio <= 1")
        if config["target_entropy"] is None:
            config["target_entropy"] = DEFAULT_ENTROPY_FRACTION * math.log(config["action_count"])
        if (not _is_finite_real(config["target_entropy"])
                or not 0 <= config["target_entropy"] <= math.log(config["action_count"])):
            raise ValueError("target_entropy must be in [0, log(action_count)]")
        resolved_target_entropy_count = required_count
        if resolved_target_entropy_count is None:
            resolved_target_entropy_count = config["update_epochs"] * math.ceil(
                config["batch_size"] / config["minibatch_size"]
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
        if config["experience_filter"] is None:
            self.experience_filter = None
        else:
            self.experience_filter = _ExperienceFilter(config["experience_filter"], self.device)
            self._filtered_critic_metric_sums = torch.zeros(
                5, device=self.device, dtype=torch.float64,
            )
            self._filtered_actor_metric_sums = torch.zeros(
                5, device=self.device, dtype=torch.float64,
            )
        self.vecenv = vecenv
        self.batch_size = config["batch_size"]
        self.refresh_count = math.ceil(self.batch_size * config["replay_update_ratio"])
        if len(replay) > self.batch_size:
            raise ValueError("Initial replay length must not exceed batch_size capacity")
        if config["n_steps"] > 1 and len(replay):
            raise ValueError("n_steps > 1 requires an empty initial replay")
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

        self.total_agents = vecenv.num_agents
        self.minibatch_size = config["minibatch_size"]
        self.max_minibatch_size = config["max_minibatch_size"]
        if self.distributed:
            schedule = torch.tensor(
                [self.batch_size, self.minibatch_size, self.max_minibatch_size,
                 config["update_epochs"]],
                device=self.device, dtype=torch.int64,
            )
            minimum = schedule.clone()
            maximum = schedule.clone()
            dist.all_reduce(minimum, op=dist.ReduceOp.MIN)
            dist.all_reduce(maximum, op=dist.ReduceOp.MAX)
            if not torch.equal(minimum, maximum):
                raise RuntimeError("SAC logical-update schedule differs across ranks")
        self.observations = torch.zeros(
            self.total_agents, *vecenv.single_observation_space.shape,
            device=self.device, dtype=torch.float32,
        )
        self.actions = torch.zeros(self.total_agents, device=self.device, dtype=torch.int64)
        self.pending_behavior_logprobs = None
        if config["return_estimator"] == "retrace":
            self.pending_behavior_logprobs = torch.empty_like(self.actions, dtype=torch.float32)
            self.retrace_coefficient_sum = torch.zeros((), device=self.device, dtype=torch.float64)
            self.retrace_edge_count = 0
        self.pending = torch.zeros(self.total_agents, device=self.device, dtype=torch.bool)
        self.replay = replay
        self.replay_eviction_order = None
        self.replay_eviction_cursor = 0
        self.n_step_accumulator = None
        if config["n_steps"] > 1:
            self.n_step_accumulator = NStepAccumulator(
                self.total_agents,
                vecenv.single_observation_space.shape,
                config["n_steps"],
                config["gamma"],
                device=replay.device,
                pin_memory=getattr(replay, "pin_memory", False),
            )
        self.nstep_logged_horizon_sum = 0
        self.nstep_logged_insert_count = 0
        self.nstep_logged_quota_discarded = 0
        self.nstep_logged_pending_starts = 0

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
        scheduler_steps = max(1, math.ceil(
            config["total_timesteps"] / (self.world_size * self.refresh_count)
        ))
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
        self.utilization = ppo.Utilization()
        try:
            if reset_env:
                vecenv.async_reset(reset_seed)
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
        if (len(self.replay) or self.global_step or self.epoch or self.valid_inserts
                or self.learner_updates or self.sampled_transitions):
            raise ValueError("Restore requires a fresh trainer and empty replay")
        state = torch.load(path, map_location=self.device, weights_only=False)
        if (state.get("state_version") != STATE_VERSION or state.get("algorithm") != "sac"
                or state.get("scope") != "learner_only"):
            raise ValueError(
                "Unsupported SAC checkpoint format; expected learner-only SAC state version 5"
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
            "log_collapse_diagnostics",
        }
        saved_config = {**DEFAULT_CONFIG, **state["config"]}
        saved_config.pop("learning_starts", None)
        if same_run and saved_config["run_name"] != self.config["run_name"]:
            raise ValueError(
                "Auto-discovered SAC checkpoint run_name does not match the target run_name"
            )
        for key, value in saved_config.items():
            if key not in operational_config and self.config[key] != value:
                raise ValueError(f"Checkpoint config mismatch: {key}")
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
        self.pending.zero_()
        self.observations.zero_()
        self.actions.zero_()
        n_step_accumulator = self.n_step_accumulator
        if n_step_accumulator is not None:
            n_step_accumulator.clear()
        if self.config["return_estimator"] in SEQUENCE_ESTIMATORS:
            self.replay.clear_links()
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

    def _consume_final_observation_infos(self, infos, env_ids, required_rows):
        final_id_batches = []
        final_observation_batches = []
        metric_infos = []
        for info in infos:
            if not isinstance(info, dict) or FINAL_OBSERVATIONS_INFO_KEY not in info:
                metric_infos.append(info)
                continue

            payload = info[FINAL_OBSERVATIONS_INFO_KEY]
            final_id_batches.append(payload["env_ids"])
            final_observation_batches.append(payload["observations"])
            if len(info) > 1:
                metric_infos.append({key: value for key, value in info.items()
                                     if key != FINAL_OBSERVATIONS_INFO_KEY})

        if not final_id_batches:
            final_agent_ids = np.empty(0, dtype=np.int64)
            final_observations = None
        else:
            final_agent_ids = np.concatenate(final_id_batches)
            final_observations = np.concatenate(final_observation_batches)
            final_order = np.argsort(final_agent_ids)
            final_agent_ids = final_agent_ids[final_order]
            final_observations = final_observations[final_order]

        if required_rows:
            agent_ids = env_ids.detach().cpu().numpy()
            required_agent_ids = agent_ids[required_rows]
            final_positions = np.searchsorted(final_agent_ids, required_agent_ids)
            present = final_positions < final_agent_ids.size
            present_rows = np.flatnonzero(present)
            present[present_rows] = (
                final_agent_ids[final_positions[present_rows]]
                == required_agent_ids[present_rows]
            )
            if not present.all():
                missing_agent_ids = required_agent_ids[~present].tolist()
                raise ValueError(
                    "Missing pre-reset final observations for truncated transitions; "
                    f"agent IDs: {missing_agent_ids[:8]}"
                )
        return final_agent_ids, final_observations, metric_infos

    @torch.no_grad()
    def observe_transition(
        self, observations, rewards, terminals, truncations, infos, env_ids, masks,
    ):
        """Assemble completed pending transitions without changing pending actions."""
        observations = torch.as_tensor(observations, device=self.device, dtype=torch.float32)
        rewards = torch.as_tensor(rewards, device=self.device, dtype=torch.float32)
        terminals = torch.as_tensor(terminals, device=self.device, dtype=torch.bool)
        truncations = torch.as_tensor(truncations, device=self.device, dtype=torch.bool)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        masks = torch.as_tensor(masks, device=self.device, dtype=torch.bool)

        completed = self.pending[env_ids] & masks
        unsupported_truncations = completed & truncations & ~terminals
        required_final_rows = torch.nonzero(unsupported_truncations, as_tuple=False).squeeze(-1)
        final_agent_ids, final_observations, metric_infos = self._consume_final_observation_infos(
            infos, env_ids, required_final_rows.detach().cpu().tolist()
        )
        completed_rows = torch.nonzero(completed, as_tuple=False).squeeze(-1)
        transition_ids = env_ids[completed_rows]
        terminal_transitions = terminals[completed_rows]
        next_observations = observations[completed_rows]
        truncated_transitions = truncations[completed_rows] & ~terminal_transitions
        if truncated_transitions.any():
            truncated_agent_ids = transition_ids[truncated_transitions].detach().cpu().numpy()
            final_positions = np.searchsorted(final_agent_ids, truncated_agent_ids)
            final_batch = final_observations[final_positions]
            next_observations[truncated_transitions] = torch.as_tensor(
                final_batch, device=self.device, dtype=torch.float32
            )
        # Terminal rows need no successor; use a finite, already-owned state.
        next_observations[terminal_transitions] = self.observations[
            transition_ids[terminal_transitions]
        ]
        discounts = self.config["gamma"] * (~terminal_transitions).to(torch.float32)
        transitions = (
            self.observations[transition_ids],
            self.actions[transition_ids],
            rewards[completed_rows],
            next_observations,
            discounts,
        )
        return transitions, metric_infos

    @torch.no_grad()
    def record_actions(self, observations, actions, env_ids, behavior_logprobs=None):
        """Copy the observations and actions sent for stable agent-slot IDs."""
        observations = torch.as_tensor(observations, device=self.device, dtype=torch.float32)
        actions = torch.as_tensor(actions, device=self.device, dtype=torch.long).reshape(-1)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        self.observations[env_ids] = observations
        self.actions[env_ids] = actions
        if self.pending_behavior_logprobs is not None:
            self.pending_behavior_logprobs[env_ids] = behavior_logprobs
        self.pending[env_ids] = True

    @torch.no_grad()
    def evaluate(self):
        """Collect policy transitions and replace replay rows for one epoch."""
        estimator = self.config["return_estimator"]
        sequence_enabled = estimator in SEQUENCE_ESTIMATORS
        n_step_accumulator = self.n_step_accumulator
        if self.device.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        profile = self.profile
        epoch = self.epoch
        profile("eval", epoch)
        profile("eval_misc", epoch, nest=True)
        replay_size = len(self.replay)
        refresh_indices = None
        if replay_size < self.batch_size:
            insert_target = self.batch_size - replay_size
        else:
            insert_target = self.refresh_count
            if not sequence_enabled and self.replay_eviction_order is None:
                self.replay_eviction_order = torch.randperm(replay_size, device="cpu")
            if not sequence_enabled:
                refresh_positions = (
                    torch.arange(insert_target, device="cpu") + self.replay_eviction_cursor
                ) % replay_size
                refresh_indices = self.replay_eviction_order[refresh_positions]
        received_budget = max(
            0, math.ceil((self.config["total_timesteps"] - self.agent_steps) / self.world_size)
        )
        received_count_total = 0
        valid_inserts = 0
        inserted_horizon_sum = 0
        inserted_horizon_count = 0
        quota_discarded = 0
        for _ in range(received_budget):
            profile("env", epoch)
            observations, rewards, terminals, truncations, infos, env_ids, masks = (
                self.vecenv.recv()
            )
            profile("eval_misc", epoch)
            observations = torch.as_tensor(observations, device=self.device, dtype=torch.float32)
            rewards = torch.as_tensor(rewards, device=self.device, dtype=torch.float32)
            terminals = torch.as_tensor(terminals, device=self.device, dtype=torch.bool)
            truncations = torch.as_tensor(truncations, device=self.device, dtype=torch.bool)
            env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            masks = torch.as_tensor(masks, device=self.device, dtype=torch.bool)
            received_count = env_ids.numel()
            received_count_total += received_count
            self.global_step += received_count

            transitions, infos = self.observe_transition(
                observations, rewards, terminals, truncations, infos, env_ids, masks,
            )
            if sequence_enabled:
                completed = self.pending[env_ids] & masks
                self.replay.break_chains(env_ids[~completed])
                transition_ids = env_ids[completed]
                transition_terminals = terminals[completed]
                transition_truncations = truncations[completed]
            effective_horizons = None
            if n_step_accumulator is not None:
                completed = self.pending[env_ids] & masks
                completed_rows = torch.nonzero(completed, as_tuple=False).squeeze(-1)
                transition_ids = env_ids[completed_rows]
                invalid_ids = env_ids[~completed]
                flushed_transitions, flushed_horizons = n_step_accumulator.flush(invalid_ids)
                appended_transitions, appended_horizons = n_step_accumulator.append(
                    transition_ids,
                    transitions[0],
                    transitions[1],
                    transitions[2],
                    transitions[3],
                    terminals[completed_rows],
                    truncations[completed_rows],
                )
                transitions = tuple(
                    torch.cat((flushed, appended), dim=0)
                    for flushed, appended in zip(flushed_transitions, appended_transitions)
                )
                effective_horizons = torch.cat((flushed_horizons, appended_horizons), dim=0)
            quota_discarded += transitions[0].shape[0]
            self.stats["obs/max"].append(observations.max().item())
            self.stats["obs/min"].append(observations.min().item())
            self.stats["obs/mean"].append(observations.mean().item())

            profile("eval_forward", epoch)
            with self.amp_context:
                logits = self.policy(observations)
            actions, behavior_logprobs, _, continuous_actions = pytorch.sample_logits(
                logits.float(), env_continuous=self.env_continuous, policy=self.uncompiled_policy
            )

            transition_count = transitions[0].shape[0]
            remaining_quota = insert_target - valid_inserts
            selected_rows = None
            if transition_count > remaining_quota:
                selected_rows = torch.randperm(
                    transition_count, device=transitions[0].device
                )[:remaining_quota]
                transitions = tuple(transition[selected_rows] for transition in transitions)
                if sequence_enabled:
                    retained = torch.zeros(
                        transition_count, dtype=torch.bool, device=transition_ids.device,
                    )
                    retained[selected_rows] = True
                    self.replay.break_chains(transition_ids[~retained])
                    transition_ids = transition_ids[selected_rows]
                    transition_terminals = transition_terminals[selected_rows]
                    transition_truncations = transition_truncations[selected_rows]
                if effective_horizons is not None:
                    effective_horizons = effective_horizons[selected_rows]
            transition_count = transitions[0].shape[0]
            if transition_count:
                profile("eval_copy", epoch)
                if sequence_enabled:
                    self.replay.add_sequence(
                        transition_ids, *transitions, transition_terminals, transition_truncations,
                        behavior_logprobs=(self.pending_behavior_logprobs[transition_ids]
                            if estimator == "retrace" else None),
                    )
                elif replay_size < self.batch_size:
                    self.replay.add(*transitions)
                else:
                    replace_indices = refresh_indices[
                        valid_inserts:valid_inserts + transition_count
                    ]
                    self.replay.replace(replace_indices, *transitions)
                    self.replay_eviction_cursor = (
                        self.replay_eviction_cursor + transition_count
                    ) % replay_size
                valid_inserts += transition_count
                if effective_horizons is None:
                    inserted_horizon_sum += transition_count
                else:
                    inserted_horizon_sum += int(effective_horizons.sum().item())
                inserted_horizon_count += transition_count
                quota_discarded -= transition_count

            profile("eval_misc", epoch)
            for info in infos:
                for key, value in pufferlib.unroll_nested_dict(info):
                    if isinstance(value, np.ndarray):
                        value = value.tolist()
                    if isinstance(value, (list, tuple)):
                        self.stats[key].extend(value)
                    else:
                        self.stats[key].append(value)

            # Copy before send can overwrite shared observations. Keep the final pending send.
            profile("eval_copy", epoch)
            self.record_actions(observations, actions, env_ids, behavior_logprobs)
            profile("env", epoch)
            if self.env_continuous:
                self.vecenv.send(continuous_actions.detach().cpu().numpy())
            else:
                self.vecenv.send(actions.detach().cpu().numpy())
            if valid_inserts >= insert_target or received_count_total >= received_budget:
                break

        local_valid_inserts = valid_inserts
        if self.distributed:
            deltas = torch.tensor(
                [received_count_total, valid_inserts],
                device=self.device,
                dtype=torch.int64,
            )
            dist.all_reduce(deltas, op=dist.ReduceOp.SUM)
            received_count_total, valid_inserts = deltas.tolist()
        self.agent_steps += received_count_total
        if n_step_accumulator is not None and self.agent_steps >= self.config["total_timesteps"]:
            tail_transitions, tail_horizons = n_step_accumulator.flush()
            tail_count = tail_transitions[0].shape[0]
            quota_discarded += tail_count
            remaining_quota = max(0, insert_target - local_valid_inserts)
            selected_rows = None
            if tail_count > remaining_quota:
                selected_rows = torch.randperm(
                    tail_count, device=tail_transitions[0].device,
                )[:remaining_quota]
                tail_transitions = tuple(field[selected_rows] for field in tail_transitions)
                tail_horizons = tail_horizons[selected_rows]
            final_insert_count = tail_transitions[0].shape[0]
            if final_insert_count:
                if replay_size < self.batch_size:
                    self.replay.add(*tail_transitions)
                else:
                    replace_indices = refresh_indices[
                        local_valid_inserts:local_valid_inserts + final_insert_count
                    ]
                    self.replay.replace(replace_indices, *tail_transitions)
                    self.replay_eviction_cursor = (
                        self.replay_eviction_cursor + final_insert_count
                    ) % replay_size
                inserted_horizon_sum += int(tail_horizons.sum().item())
                inserted_horizon_count += final_insert_count
                local_valid_inserts += final_insert_count
                quota_discarded -= final_insert_count
            additional_insert_count = final_insert_count
            if self.distributed:
                additional_count = torch.tensor(
                    additional_insert_count, device=self.device, dtype=torch.int64,
                )
                dist.all_reduce(additional_count, op=dist.ReduceOp.SUM)
                additional_insert_count = int(additional_count.item())
            valid_inserts += additional_insert_count
        self.valid_inserts += valid_inserts
        self.nstep_logged_horizon_sum += inserted_horizon_sum
        self.nstep_logged_insert_count += inserted_horizon_count
        self.nstep_logged_quota_discarded += quota_discarded
        self.nstep_logged_pending_starts = (
            n_step_accumulator.pending_count if n_step_accumulator is not None else 0
        )
        profile.end()
        return pufferlib.utils.reduce_environment_metrics(self.stats)

    def train(self):
        """Optimize from replay after evaluate(); one call increments epoch once."""
        experience_filter = self.experience_filter
        if experience_filter is not None:
            experience_filter.begin_cycle()
            self._filtered_critic_metric_sums.zero_()
            self._filtered_actor_metric_sums.zero_()
        if self.device.type == "cuda":
            torch.compiler.cudagraph_mark_step_begin()
        profile = self.profile
        epoch = self.epoch
        profile("train", epoch)
        profile("train_misc", epoch, nest=True)
        losses = defaultdict(float)
        replay_ready = True
        if self.distributed:
            ready = torch.tensor(
                int(len(self.replay) == self.batch_size),
                device=self.device,
                dtype=torch.int32,
            )
            dist.all_reduce(ready, op=dist.ReduceOp.MIN)
            replay_ready = bool(ready.item())
        if replay_ready:
            updates = self._train_sac_transition(losses, profile, epoch)
        else:
            updates = 0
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
    def _compute_targets(self, mb_rewards, mb_next_obs, mb_discounts):
        next_value, _, _ = self._soft_bootstrap(mb_next_obs)
        return mb_rewards + mb_discounts * next_value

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

    def _sequence_bootstraps(self, slots, selected):
        """Evaluate selected successor states within their original microbatch boundaries."""
        for start in range(0, slots.numel(), self.max_minibatch_size):
            rows = selected[start:start + self.max_minibatch_size].nonzero(as_tuple=True)[0] + start
            if rows.numel():
                next_obs = self.replay.transitions.next_observations[slots[rows]]
                next_obs = next_obs.to(self.device, non_blocking=True)
                yield rows.to(self.device), self._soft_bootstrap(next_obs)

    @torch.no_grad()
    def _prepare_sequence_targets(self, replay_indices, segment_offsets):
        """Freeze scalar returns for a logical batch before filtering or gradient microbatches."""
        slots = replay_indices.to(self.replay.device)
        rewards = self.replay.transitions.rewards[slots].to(self.device)
        replay_discounts = self.replay.transitions.discounts[slots]
        bootstrap = replay_discounts != 0
        discounts = replay_discounts.to(self.device)
        next_values = torch.zeros_like(rewards)
        if self.config["return_estimator"] == "pql":
            for rows, (values, _, _) in self._sequence_bootstraps(slots, bootstrap):
                next_values[rows] = values
            return compute_pql_targets(
                rewards, discounts, next_values, segment_offsets, self.config["pql_lambda"])

        # Linked rows also supply the next action's ratio when gamma is zero.
        linked = torch.ones_like(bootstrap)
        linked[segment_offsets[1:] - 1] = False
        bootstrap |= linked
        linked = linked.to(self.device)
        actions, log_mu = (field.to(self.device) for field in self.replay.get_behavior_actions(slots))
        coefficients = torch.zeros_like(rewards)
        recorded_q = torch.empty_like(rewards)
        for rows, (values, logprobs, minimum_q) in self._sequence_bootstraps(slots, bootstrap):
            next_values[rows] = values
            has_successor = linked[rows]
            successors = rows[has_successor] + 1
            next_actions = actions[successors]
            recorded_q[successors] = minimum_q[has_successor, next_actions]
            log_ratio = logprobs[has_successor, next_actions] - log_mu[successors]
            coefficients[successors] = self.config["retrace_lambda"] * log_ratio.clamp_max(0).exp()

        self.retrace_coefficient_sum += coefficients.sum(dtype=torch.float64)
        self.retrace_edge_count += slots.numel() - (len(segment_offsets) - 1)
        return compute_retrace_targets(
            rewards + discounts * next_values, discounts, coefficients, recorded_q, segment_offsets)

    @torch.no_grad()
    def _prepare_n_step_targets(self, replay_indices):
        """Cache the existing n-step targets for one original logical batch."""
        target_values = torch.empty(replay_indices.numel(), device=self.device, dtype=torch.float32)
        for micro_start in range(0, replay_indices.numel(), self.max_minibatch_size):
            micro_indices = replay_indices[micro_start:micro_start + self.max_minibatch_size]
            _, _, mb_rewards, mb_next_obs, mb_discounts = self.replay.get_batch(micro_indices)
            mb_rewards = mb_rewards.to(self.device, non_blocking=True)
            mb_next_obs = mb_next_obs.to(self.device, non_blocking=True)
            mb_discounts = mb_discounts.to(self.device, non_blocking=True)
            mb_targets = self._compute_targets(mb_rewards, mb_next_obs, mb_discounts)
            target_values[micro_start:micro_start + micro_indices.numel()] = mb_targets.float()
        return target_values

    @torch.no_grad()
    def _score_experience_filter_candidates(self, replay_indices, targets):
        """Score every original candidate once with the current online twin critics."""
        scores = torch.empty(replay_indices.numel(), device=self.device, dtype=torch.float32)
        for micro_start in range(0, replay_indices.numel(), self.max_minibatch_size):
            micro_indices = replay_indices[micro_start:micro_start + self.max_minibatch_size]
            mb_obs, mb_actions, _, _, _ = (
                tensor.to(self.device, non_blocking=True)
                for tensor in self.replay.get_batch(micro_indices)
            )
            with self.amp_context:
                q1, q2 = self.critic(mb_obs)
            action_indices = mb_actions.unsqueeze(-1)
            q1_recorded = q1.float().gather(1, action_indices).squeeze(-1)
            q2_recorded = q2.float().gather(1, action_indices).squeeze(-1)
            target_chunk = targets[micro_start:micro_start + micro_indices.numel()]
            scores[micro_start:micro_start + micro_indices.numel()] = torch.maximum(
                (target_chunk - q1_recorded).abs(),
                (target_chunk - q2_recorded).abs(),
            )
        return scores

    def _critic_loss_sum(self, mb_obs, mb_actions, mb_targets):
        """Return per-row critic loss and metric sums for filtered updates."""
        with self.amp_context:
            q1, q2 = self.critic_train(mb_obs)
        q1 = q1.float().gather(1, mb_actions.unsqueeze(-1)).squeeze(-1)
        q2 = q2.float().gather(1, mb_actions.unsqueeze(-1)).squeeze(-1)
        mb_targets = mb_targets.float()
        loss_rows = (q1 - mb_targets).square() + (q2 - mb_targets).square()
        diagnostics = self._collapse_diagnostics_tracker
        if diagnostics is not None:
            diagnostics.add_td_errors(q1, q2, mb_targets)
        return loss_rows.sum(), q1.detach().sum(), q2.detach().sum(), mb_targets.detach().sum()

    def _train_filtered_critic(
        self, replay_indices, targets, keep_mask, global_retained_count,
        profile, epoch, diagnostics,
    ):
        """Fit retained rows with synchronized DDP rounds, including empty ranks."""
        if global_retained_count == 0:
            return

        retained_positions = torch.nonzero(keep_mask, as_tuple=False).flatten()
        retained_positions_cpu = retained_positions.to(device="cpu")
        local_retained_count = retained_positions_cpu.numel()
        local_round_count = math.ceil(local_retained_count / self.max_minibatch_size)
        round_count = torch.tensor(local_round_count, device=self.device, dtype=torch.int64)
        if self.distributed:
            dist.all_reduce(round_count, op=dist.ReduceOp.MAX)
        global_round_count = int(round_count.item())
        if global_round_count <= 0:
            raise RuntimeError("Nonempty global SAC critic selection has no synchronized rounds")

        self.critic_optimizer.zero_grad(set_to_none=True)
        local_metric_sums = torch.zeros(5, device=self.device, dtype=torch.float64)
        for round_idx in range(global_round_count):
            micro_start = round_idx * self.max_minibatch_size
            micro_end = min(micro_start + self.max_minibatch_size, local_retained_count)
            has_local_rows = micro_start < micro_end
            if has_local_rows:
                candidate_positions_cpu = retained_positions_cpu[micro_start:micro_end]
                candidate_positions = candidate_positions_cpu.to(self.device, non_blocking=True)
                micro_indices = replay_indices[candidate_positions_cpu]
                profile("train_copy", epoch)
                mb_obs, mb_actions, _, _, _ = (
                    tensor.to(self.device, non_blocking=True)
                    for tensor in self.replay.get_batch(micro_indices)
                )
                mb_targets = targets[candidate_positions]
            else:
                candidate_positions = None
                micro_indices = replay_indices[:1]
                profile("train_copy", epoch)
                mb_obs = self.replay.get_batch(micro_indices)[0].to(
                    self.device, non_blocking=True,
                )
                mb_actions = None
                mb_targets = None
            profile("train_forward", epoch)
            last_global_round = round_idx + 1 == global_round_count
            sync_context = (
                self.ddp_critic.no_sync()
                if self.distributed and not last_global_round
                else nullcontext()
            )
            with sync_context:
                if has_local_rows:
                    loss_sum, q1_sum, q2_sum, target_sum = self._critic_loss_sum(
                        mb_obs, mb_actions, mb_targets,
                    )
                    gradient_loss = loss_sum * (self.world_size / global_retained_count)
                    local_metric_sums += torch.stack((
                        loss_sum.detach().to(torch.float64),
                        q1_sum.to(torch.float64),
                        q2_sum.to(torch.float64),
                        target_sum.to(torch.float64),
                        torch.tensor(
                            micro_end - micro_start, device=self.device, dtype=torch.float64,
                        ),
                    ))
                else:
                    with self.amp_context:
                        q1, q2 = self.critic_train(mb_obs)
                    gradient_loss = (q1.float().sum() + q2.float().sum()) * 0.0
                profile("learn", epoch)
                gradient_loss.backward()

        global_metric_sums = local_metric_sums.clone()
        if self.distributed:
            dist.all_reduce(global_metric_sums, op=dist.ReduceOp.SUM)
        self._filtered_critic_metric_sums += global_metric_sums

        if self.config["max_grad_norm"] is not None:
            critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config["max_grad_norm"],
            )
            if diagnostics is not None:
                diagnostics.add_grad_norm("critic", critic_grad_norm, self.config["max_grad_norm"])
        self.critic_optimizer.step()
        self.experience_filter.mark_critic_step()

    def _critic_loss(self, mb_obs, mb_actions, mb_targets):
        with self.amp_context:
            q1, q2 = self.critic_train(mb_obs)
        q1 = q1.float()
        q2 = q2.float()
        q1 = q1.gather(1, mb_actions.unsqueeze(-1)).squeeze(-1)
        q2 = q2.gather(1, mb_actions.unsqueeze(-1)).squeeze(-1)
        loss = F.mse_loss(q1, mb_targets) + F.mse_loss(q2, mb_targets)
        diagnostics = self._collapse_diagnostics_tracker
        if diagnostics is not None:
            diagnostics.add_td_errors(q1, q2, mb_targets)
        return loss, q1.detach().mean(), q2.detach().mean()

    def _policy_loss(self, mb_obs):
        loss_rows, entropy_rows = self._policy_loss_rows(mb_obs)
        return loss_rows.mean(), entropy_rows.mean()

    def _policy_loss_rows(self, mb_obs, record_diagnostics=True):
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
        loss_rows = (probs * (alpha * logprobs - minimum_q)).sum(-1)
        entropy_rows = -(probs * logprobs).sum(-1)
        diagnostics = self._collapse_diagnostics_tracker
        if record_diagnostics and diagnostics is not None:
            diagnostics.add_policy(logits, probs, minimum_q, alpha)
        return loss_rows, entropy_rows.detach()

    def _train_filtered_actor(
        self, replay_indices, keep_mask, global_retained_count, profile, epoch, diagnostics,
    ):
        """Fit retained rows with synchronized DDP rounds, including empty ranks."""
        if global_retained_count == 0:
            return None

        retained_positions = torch.nonzero(keep_mask, as_tuple=False).flatten()
        retained_positions_cpu = retained_positions.to(device="cpu")
        local_retained_count = retained_positions_cpu.numel()
        local_round_count = math.ceil(local_retained_count / self.max_minibatch_size)
        round_count = torch.tensor(local_round_count, device=self.device, dtype=torch.int64)
        if self.distributed:
            dist.all_reduce(round_count, op=dist.ReduceOp.MAX)
        global_round_count = int(round_count.item())
        if global_round_count <= 0:
            raise RuntimeError("Nonempty global SAC actor selection has no synchronized rounds")

        self.optimizer.zero_grad(set_to_none=True)
        local_metric_sums = torch.zeros(2, device=self.device, dtype=torch.float64)
        for round_idx in range(global_round_count):
            micro_start = round_idx * self.max_minibatch_size
            micro_end = min(micro_start + self.max_minibatch_size, local_retained_count)
            has_local_rows = micro_start < micro_end
            if has_local_rows:
                candidate_positions_cpu = retained_positions_cpu[micro_start:micro_end]
                micro_indices = replay_indices[candidate_positions_cpu]
                profile("train_copy", epoch)
                mb_obs = self.replay.get_batch(micro_indices)[0].to(
                    self.device, non_blocking=True,
                )
            else:
                # DDP requires every rank to run the same number of forwards.
                # The state-free policy validation makes this sentinel safe.
                micro_indices = replay_indices[:1]
                profile("train_copy", epoch)
                mb_obs = self.replay.get_batch(micro_indices)[0].to(
                    self.device, non_blocking=True,
                )
            profile("train_forward", epoch)
            last_global_round = round_idx + 1 == global_round_count
            sync_context = (
                self.ddp_policy.no_sync()
                if self.distributed and not last_global_round
                else nullcontext()
            )
            with sync_context:
                loss_rows, entropy_rows = self._policy_loss_rows(
                    mb_obs, record_diagnostics=has_local_rows,
                )
                if has_local_rows:
                    loss_sum = loss_rows.sum()
                    gradient_loss = loss_sum * (self.world_size / global_retained_count)
                    local_metric_sums += torch.stack((
                        loss_sum.detach().to(torch.float64),
                        entropy_rows.sum().to(torch.float64),
                    ))
                else:
                    gradient_loss = loss_rows.sum() * 0.0
                profile("learn", epoch)
                gradient_loss.backward()

        global_metric_sums = local_metric_sums.clone()
        if self.distributed:
            dist.all_reduce(global_metric_sums, op=dist.ReduceOp.SUM)

        if self.config["max_grad_norm"] is not None:
            actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                self.policy.parameters(), self.config["max_grad_norm"],
            )
            if diagnostics is not None:
                diagnostics.add_grad_norm("actor", actor_grad_norm, self.config["max_grad_norm"])
        self.optimizer.step()
        self.experience_filter.mark_actor_step(global_retained_count)
        return {
            "policy_loss_sum": global_metric_sums[0].item(),
            "entropy_sum": global_metric_sums[1].item(),
            "policy_loss": (global_metric_sums[0] / global_retained_count).item(),
            "entropy": (global_metric_sums[1] / global_retained_count).item(),
            "local_entropy_sum": local_metric_sums[1],
            "local_retained_count": local_retained_count,
            "actor_rows": global_retained_count,
        }

    def _update_target_entropy(
        self, entropy_sum, logical_batch_count, agent_steps=None, global_mean_entropy=None,
    ):
        target_entropy_controller = self.target_entropy_controller
        if target_entropy_controller is None:
            return
        if global_mean_entropy is None:
            entropy_totals = torch.stack((
                entropy_sum.detach().to(dtype=torch.float64),
                torch.tensor(logical_batch_count, device=self.device, dtype=torch.float64),
            ))
            if self.distributed:
                dist.all_reduce(entropy_totals, op=dist.ReduceOp.SUM)
            global_mean_entropy = (entropy_totals[0] / entropy_totals[1]).item()
        if agent_steps is None:
            agent_steps = self.agent_steps
        target_entropy_controller.observe(
            global_mean_entropy,
            agent_steps=agent_steps,
        )

    def _train_sac_transition(self, losses, profile, epoch):
        experience_filter = self.experience_filter
        estimator = self.config["return_estimator"]
        sequence_enabled = estimator in SEQUENCE_ESTIMATORS
        if self.config["log_collapse_diagnostics"]:
            diagnostics = self._collapse_diagnostics_tracker
            if diagnostics is None:
                diagnostics = SACCollapseDiagnostics(self.device)
                self._collapse_diagnostics_tracker = diagnostics
        else:
            diagnostics = None
            self._collapse_diagnostics_tracker = None
        replay_size = len(self.replay)
        if replay_size < self.batch_size:
            return 0
        minibatches_per_epoch = math.ceil(replay_size / self.minibatch_size)
        total_minibatches = self.config["update_epochs"] * minibatches_per_epoch
        total_sampled_transitions = replay_size * self.config["update_epochs"]
        replay_indices = None
        sequence_batches = None
        completed_update_count = 0
        for logical_update_idx in range(total_minibatches):
            minibatch_idx = logical_update_idx % minibatches_per_epoch
            if minibatch_idx == 0:
                if sequence_enabled:
                    sequence_batches = self.replay.build_epoch_batches(
                        self.config[f"{estimator}_horizon"], self.minibatch_size,
                    )
                else:
                    replay_indices = torch.randperm(replay_size, device="cpu")
            start_idx = minibatch_idx * self.minibatch_size
            if sequence_enabled:
                mb_indices, segment_offsets = sequence_batches[minibatch_idx]
                if experience_filter is not None:
                    profile("filter_target", epoch)
                sequence_targets = self._prepare_sequence_targets(mb_indices, segment_offsets)
                if experience_filter is not None:
                    profile("filter_score", epoch)
            else:
                mb_indices = replay_indices[start_idx:start_idx + self.minibatch_size]
            logical_batch_count = mb_indices.numel()
            filter_metrics = None
            if experience_filter is None:
                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss_value = 0.0
                q1_value = 0.0
                q2_value = 0.0
                target_value = 0.0
                for micro_start in range(0, logical_batch_count, self.max_minibatch_size):
                    micro_indices = mb_indices[micro_start:micro_start + self.max_minibatch_size]
                    micro_count = micro_indices.numel()
                    profile("train_copy", epoch)
                    mb_obs, mb_actions, mb_rewards, mb_next_obs, mb_discounts = (
                        tensor.to(self.device, non_blocking=True)
                        for tensor in self.replay.get_batch(micro_indices)
                    )
                    profile("train_forward", epoch)
                    last_microbatch = micro_start + micro_count == logical_batch_count
                    sync_context = (
                        self.ddp_critic.no_sync()
                        if self.distributed and not last_microbatch
                        else nullcontext()
                    )
                    with sync_context:
                        if sequence_enabled:
                            mb_targets = sequence_targets[micro_start:micro_start + micro_count]
                        else:
                            mb_targets = self._compute_targets(
                                mb_rewards, mb_next_obs, mb_discounts,
                            )
                        critic_loss, q1, q2 = self._critic_loss(mb_obs, mb_actions, mb_targets)
                        profile("learn", epoch)
                        (critic_loss * (micro_count / logical_batch_count)).backward()
                    critic_loss_value += (
                        critic_loss.detach().item() * micro_count / logical_batch_count
                    )
                    q1_value += q1.item() * micro_count / logical_batch_count
                    q2_value += q2.item() * micro_count / logical_batch_count
                    target_value += mb_targets.mean().item() * micro_count / logical_batch_count

                if self.config["max_grad_norm"] is not None:
                    critic_grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.critic.parameters(), self.config["max_grad_norm"],
                    )
                    if diagnostics is not None:
                        diagnostics.add_grad_norm(
                            "critic", critic_grad_norm, self.config["max_grad_norm"],
                        )
                self.critic_optimizer.step()

                update_losses = dict(
                    critic_loss=critic_loss_value,
                    q1=q1_value,
                    q2=q2_value,
                    target=target_value,
                )
            else:
                if sequence_enabled:
                    filter_targets = sequence_targets
                else:
                    profile("filter_target", epoch)
                    filter_targets = self._prepare_n_step_targets(mb_indices)
                    profile("filter_score", epoch)
                candidate_scores = self._score_experience_filter_candidates(
                    mb_indices, filter_targets,
                )
                profile("filter_select", epoch)
                keep_mask, filter_metrics = experience_filter.select(candidate_scores)
                self._train_filtered_critic(
                    mb_indices,
                    filter_targets,
                    keep_mask,
                    filter_metrics["retained_count"],
                    profile,
                    epoch,
                    diagnostics,
                )
                update_losses = {}
                if (experience_filter.config["apply_to"] == "actor_critic"
                        and filter_metrics["retained_count"] == 0):
                    self.sampled_transitions += logical_batch_count * self.world_size
                    continue
            actor_metrics = None
            if (experience_filter is not None
                    and experience_filter.config["apply_to"] == "actor_critic"):
                actor_metrics = self._train_filtered_actor(
                    mb_indices, keep_mask, filter_metrics["retained_count"],
                    profile, epoch, diagnostics,
                )
                policy_loss_value = actor_metrics["policy_loss"]
                mean_entropy = torch.tensor(actor_metrics["entropy"], device=self.device)
                update_losses["policy_loss"] = policy_loss_value
                update_losses["entropy"] = mean_entropy.item()
            else:
                self.optimizer.zero_grad(set_to_none=True)
                policy_loss_value = 0.0
                entropy_sum = torch.zeros((), device=self.device)
                for micro_start in range(0, logical_batch_count, self.max_minibatch_size):
                    micro_indices = mb_indices[micro_start:micro_start + self.max_minibatch_size]
                    micro_count = micro_indices.numel()
                    profile("train_copy", epoch)
                    mb_obs = self.replay.get_batch(micro_indices)[0].to(
                        self.device, non_blocking=True,
                    )
                    profile("train_forward", epoch)
                    last_microbatch = micro_start + micro_count == logical_batch_count
                    sync_context = (
                        self.ddp_policy.no_sync()
                        if self.distributed and not last_microbatch else nullcontext()
                    )
                    with sync_context:
                        policy_loss, entropy = self._policy_loss(mb_obs)
                        profile("learn", epoch)
                        (policy_loss * micro_count / logical_batch_count).backward()
                    policy_loss_value += (
                        policy_loss.detach().item() * micro_count / logical_batch_count
                    )
                    entropy_sum += entropy * micro_count

                if self.config["max_grad_norm"] is not None:
                    actor_grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.policy.parameters(), self.config["max_grad_norm"],
                    )
                    if diagnostics is not None:
                        diagnostics.add_grad_norm(
                            "actor", actor_grad_norm, self.config["max_grad_norm"],
                        )
                self.optimizer.step()
                mean_entropy = entropy_sum / logical_batch_count
                if experience_filter is not None:
                    actor_metrics = {
                        "local_entropy_sum": entropy_sum,
                        "local_retained_count": logical_batch_count,
                        "actor_rows": filter_metrics["candidate_count"],
                    }
                    experience_filter.mark_actor_step(actor_metrics["actor_rows"])
                    actor_metric_sums = torch.tensor(
                        [policy_loss_value * logical_batch_count, entropy_sum.item()],
                        device=self.device, dtype=torch.float64,
                    )
                    if self.distributed:
                        dist.all_reduce(
                            actor_metric_sums, op=dist.ReduceOp.SUM,
                        )
                    actor_metrics.update({
                        "policy_loss_sum": actor_metric_sums[0].item(),
                        "entropy_sum": actor_metric_sums[1].item(),
                        "policy_loss": (actor_metric_sums[0] / actor_metrics["actor_rows"]).item(),
                        "entropy": (actor_metric_sums[1] / actor_metrics["actor_rows"]).item(),
                    })

            if diagnostics is not None:
                diagnostics.add_entropy_update_mean(mean_entropy)
            if experience_filter is None or experience_filter.config["apply_to"] == "critic":
                update_losses["policy_loss"] = policy_loss_value
                update_losses["entropy"] = mean_entropy.item()
            if self.config["learn_alpha"]:
                controller = self.target_entropy_controller
                target_entropy = (
                    controller.target_entropy if controller else self.config["target_entropy"]
                )
                alpha_loss = self.log_alpha * (mean_entropy - target_entropy)
                self.alpha_optimizer.zero_grad(set_to_none=True)
                alpha_loss.backward()
                if self.distributed:
                    dist.all_reduce(
                        self.log_alpha.grad, op=dist.ReduceOp.SUM,
                    )
                    self.log_alpha.grad.div_(self.world_size)
                self.alpha_optimizer.step()
                update_losses["alpha_loss"] = alpha_loss.detach().item()
                if experience_filter is not None:
                    experience_filter.mark_alpha_step()
                if experience_filter is None or experience_filter.config["apply_to"] == "critic":
                    self._update_target_entropy(entropy_sum, logical_batch_count)
                else:
                    self._update_target_entropy(
                        actor_metrics["local_entropy_sum"], actor_metrics["local_retained_count"],
                        global_mean_entropy=actor_metrics["entropy"],
                    )
            update_losses["alpha"] = self.alpha.item()
            if experience_filter is not None and actor_metrics is not None:
                actor_rows = actor_metrics["actor_rows"]
                self._filtered_actor_metric_sums[0] += actor_metrics["policy_loss_sum"]
                self._filtered_actor_metric_sums[1] += actor_metrics["entropy_sum"]
                self._filtered_actor_metric_sums[2] += actor_rows
                if (experience_filter.config["apply_to"] == "actor_critic"
                        and "alpha_loss" in update_losses):
                    self._filtered_actor_metric_sums[3] += update_losses["alpha_loss"] * actor_rows
                    self._filtered_actor_metric_sums[4] += actor_rows

            profile("train_misc", epoch)
            # Polyak-update all target parameters and buffers, including encoders.
            with torch.no_grad():
                online = dict(self.uncompiled_critic.named_parameters()) | dict(
                    self.uncompiled_critic.named_buffers()
                )
                targets = dict(self.uncompiled_target_critic.named_parameters()) | dict(
                    self.uncompiled_target_critic.named_buffers()
                )
                for key, target in targets.items():
                    if target.is_floating_point():
                        target.lerp_(online[key], self.config["tau"])
                    else:
                        target.copy_(online[key])
            if experience_filter is not None:
                experience_filter.mark_target_step()

            self.learner_updates += 1
            self.sampled_transitions += logical_batch_count * self.world_size
            completed_update_count += 1
            profile("train_misc", epoch)
            for key, value in update_losses.items():
                losses[key] += value * logical_batch_count / total_sampled_transitions
        return completed_update_count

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
        if self.distributed:
            self.losses = {
                key: ppo.dist_mean(value, self.device)
                for key, value in sorted(self.losses.items())
            }
        experience_filter = self.experience_filter
        if experience_filter is not None:
            metric_sums = self._filtered_critic_metric_sums
            retained_rows = int(metric_sums[4].item())
            if retained_rows:
                self.losses.update({
                    "critic_loss": (metric_sums[0] / retained_rows).item(),
                    "q1": (metric_sums[1] / retained_rows).item(),
                    "q2": (metric_sums[2] / retained_rows).item(),
                    "target": (metric_sums[3] / retained_rows).item(),
                })
            actor_sums = self._filtered_actor_metric_sums
            actor_rows = int(actor_sums[2].item())
            if actor_rows:
                self.losses.update({
                    "policy_loss": (actor_sums[0] / actor_rows).item(),
                    "entropy": (actor_sums[1] / actor_rows).item(),
                })
            alpha_rows = int(actor_sums[4].item())
            if alpha_rows and experience_filter.config["apply_to"] == "actor_critic":
                self.losses["alpha_loss"] = (actor_sums[3] / alpha_rows).item()
        performance = {key: value["elapsed"] for key, value in self.profile}
        nstep_metrics = torch.tensor(
            [
                self.nstep_logged_horizon_sum,
                self.nstep_logged_insert_count,
                self.nstep_logged_quota_discarded,
                self.nstep_logged_pending_starts,
            ],
            device=self.device,
            dtype=torch.float64,
        )
        if self.distributed:
            dist.all_reduce(nstep_metrics, op=dist.ReduceOp.SUM)
        inserted_horizon_sum, inserted_horizon_count, quota_discarded, pending_starts = (
            nstep_metrics.tolist()
        )
        logs = {
            "SPS": ppo.dist_sum(self.sps, self.device),
            "agent_steps": self.agent_steps,
            "uptime": self.uptime,
            "epoch": self.epoch,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
            "alpha_learning_rate": self.alpha_optimizer.param_groups[0]["lr"],
            "replay/size": len(self.replay),
            "replay/valid_inserts": self.valid_inserts,
            "replay/sampled_transitions": self.sampled_transitions,
            "replay/mean_effective_horizon": inserted_horizon_sum / max(inserted_horizon_count, 1),
            "replay/pending_starts": int(pending_starts),
            "replay/quota_discarded": int(quota_discarded),
            "sac/n_steps": self.config["n_steps"],
            "sac/learner_updates": self.learner_updates,
            **{f"environment/{key}": value for key, value in self.stats.items()},
            **{f"losses/{key}": value for key, value in self.losses.items()},
            **{f"performance/{key}": value for key, value in performance.items()},
        }
        if experience_filter is not None:
            logs.update(experience_filter.metrics())
        estimator = self.config["return_estimator"]
        if estimator in SEQUENCE_ESTIMATORS:
            # Distribution summaries are explicitly rank-local, not averaged quantiles.
            logs.update({
                f"sac/{estimator}_horizon": self.config[f"{estimator}_horizon"],
                f"sac/{estimator}_lambda": self.config[f"{estimator}_lambda"],
                **{f"replay/{estimator}_rank0/{key}": value
                   for key, value in self.replay.last_plan_metrics.items()},
            })
        if estimator == "retrace":
            logs["replay/retrace_rank0/edge_count"] = self.retrace_edge_count
            if self.retrace_edge_count:
                logs["replay/retrace_rank0/mean_coefficient"] = (
                    self.retrace_coefficient_sum.item() / self.retrace_edge_count)
            self.retrace_coefficient_sum.zero_()
            self.retrace_edge_count = 0
        elif estimator == "pql":
            suffix_counts = self.replay.last_suffix_length_counts[1:].to(torch.float64)
            if suffix_counts.sum() > 0:
                tail_weights = self.config["pql_lambda"] ** torch.arange(
                    suffix_counts.numel(), dtype=torch.float64,
                )
                logs["replay/pql_rank0/mean_retained_tail_weight"] = (
                    (tail_weights * suffix_counts).sum() / suffix_counts.sum()
                ).item()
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
        self.nstep_logged_horizon_sum = 0
        self.nstep_logged_insert_count = 0
        self.nstep_logged_quota_discarded = 0
        if self.config["return_estimator"] in SEQUENCE_ESTIMATORS:
            self.replay.reset_collection_metrics()
        if self.rank != 0:
            return None
        self.logger.log(logs, self.agent_steps)
        return logs

    def close(self):
        if self.closed:
            return self.final_model_path
        self.closed = True
        n_step_accumulator = self.n_step_accumulator
        if n_step_accumulator is not None:
            n_step_accumulator.clear()
        close_error = None
        try:
            self.vecenv.close()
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

        target_entropy_controller = self.target_entropy_controller
        state = {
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
            "sampled_transitions": self.sampled_transitions,
            "best_score": self.best_score,
            "model_name": model_name,
            "run_metadata": {"run_id": getattr(self.logger, "run_id", self.config["run_name"]),
                             "env": self.config["env"]},
            "rng_state": ppo.capture_rng_state(),
        }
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


def train(env_name="puffer_drive", args=None, vecenv=None, policy=None, critic=None,
    replay=None, logger=None, early_stop_fn=None):
    """Collect a replay refresh and optimize over it until the global received-row budget."""
    args = copy.deepcopy(args) if args is not None else load_config(env_name)
    full_config = "train" in args
    train_args = args["train"] if full_config else args
    model_path, load_id = args.get("load_model_path"), args.get("load_id")
    state_path, same_run = _resolve_resume_state_path(train_args, model_path, load_id)
    owned, device, world_size, rank = _initialize_process_group(
        train_args.get("device", DEFAULT_CONFIG["device"]), ppo)
    learner = None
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
            args["env"]["capture_final_observations"] = True
            args = normalize_sac_puffer_drive_config(args, "training")
            validate_sac_puffer_drive_config(args, "training")
            if vecenv is None:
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
            if vecenv is None:
                vecenv = ppo.load_env(env_name, args, seed=env_seed)
            if not vecenv.driver_env.capture_final_observations:
                raise ValueError("SAC collection requires capture_final_observations=True")
            config = resolve_sac_batch_sizes(config, vecenv)
            train_args.update(
                batch_size=config["batch_size"], minibatch_size=config["minibatch_size"])
            if policy is None:
                policy = load_policy(args, vecenv, env_name)
            elif model_path:
                _load_actor_weights(policy, model_path, device, ppo)
            if critic is None:
                critic = DriveSACCritic(vecenv.driver_env, **args["policy"]).to(device=device)
            if replay is None:
                on_cpu = config.get("cpu_offload", DEFAULT_CONFIG["cpu_offload"])
                placement = dict(device="cpu" if on_cpu else device,
                    pin_memory=on_cpu and torch.device(device).type == "cuda")
                shape = vecenv.single_observation_space.shape
                estimator = config.get("return_estimator", "n_step")
                if estimator in SEQUENCE_ESTIMATORS:
                    replay = SequenceReplay(
                        config["batch_size"], shape, vecenv.num_agents,
                        store_behavior_logprobs=estimator == "retrace", **placement,
                    )
                else:
                    replay = TensorReplay(config["batch_size"], shape, **placement)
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

        learner = PuffeSAC(config, vecenv, policy, critic, replay, logger)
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
            if vecenv is not None:
                with suppress(Exception):
                    vecenv.close()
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
    """Run PufferLib vector autotune with SAC's final-observation payload enabled."""
    _require_single_process("vector autotune")
    vector_batch_size = args["vec"]["batch_size"]
    num_envs = args["vec"]["num_envs"]
    if not isinstance(num_envs, int) or isinstance(num_envs, bool) or num_envs <= 0:
        raise ValueError("SAC vector autotune requires vec.num_envs to be a positive integer")
    if vector_batch_size == "auto":
        vector_batch_size = 1 if num_envs == 1 else num_envs // 2
    elif vector_batch_size is None:
        vector_batch_size = num_envs
    if type(vector_batch_size) is not int or vector_batch_size <= 0:
        raise ValueError(
            "SAC vector autotune requires vec.batch_size to resolve to a positive integer "
            "(environment instances, not SAC replay capacity)"
        )

    package = args["package"]
    module_name = "pufferlib.ocean" if package == "ocean" else f"pufferlib.environments.{package}"
    env_module = importlib.import_module(module_name)
    env_constructor = env_module.env_creator(args["env_name"])
    env_kwargs = dict(args["env"], capture_final_observations=True)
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
    args = load_config(env_name, overrides=overrides, recipe=recipe)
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
