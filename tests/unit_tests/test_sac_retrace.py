"""Semantic checks for fixed-row SAC collection and multi-step targets."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from pufferlib import pufferl_sac as sac


class _TwoAgentEnv:
    num_agents = agents_per_batch = 2
    single_observation_space = SimpleNamespace(shape=(1,))
    single_action_space = SimpleNamespace(n=2)

    def __init__(self):
        self.tick = 0
        self.sent = {}

    def recv(self):
        ids = torch.tensor([0, 1] if self.tick % 2 == 0 else [1, 0])
        self.states = 2 * self.tick + ids
        terminal = (self.tick == 2) & (ids == 0)
        timeout = (self.tick == 2) & (ids == 1)
        self.tick += 1
        return self.states[:, None], self.states.float(), terminal, timeout, [], ids, ids >= 0

    def send(self, actions):
        self.sent.update(zip(self.states.tolist(), actions.tolist()))


class _TwinCritic(nn.Linear):
    def forward(self, observations):
        return super().forward(observations).chunk(2, dim=-1)


@pytest.fixture
def make_learner(tmp_path, monkeypatch):
    monkeypatch.setattr(sac.ppo, "Utilization", object)
    monkeypatch.setattr(sac.PuffeSAC, "print_dashboard", lambda *args, **kwargs: None)

    def make(estimator="retrace", **settings):
        actor = nn.Linear(1, 2)
        critic = _TwinCritic(1, 4)
        with torch.no_grad():
            actor.weight.zero_()
            actor.bias.copy_(torch.tensor([0.8, 0.2]).log())
            critic.weight.copy_(torch.tensor([[0.1], [0.2], [0.3], [0.1]]))
            critic.bias.copy_(torch.tensor([1., 3., 2., -1.]))
        config = dict(action_count=2, data_dir=str(tmp_path), return_estimator=estimator,
            total_timesteps=96, bptt_horizon=4, minibatch_size=64,
            max_minibatch_size=2, checkpoint_interval=None, gamma=0.9, retrace_lambda=0.8)
        return sac.PuffeSAC({**config, **settings}, [_TwoAgentEnv() for _ in range(3)],
            actor, critic, reset_env=False)

    return make


@pytest.mark.parametrize(("normalize", "cap"), [(False, None), (True, None), (False, 2), (False, 4)])
def test_actor_q_scale_is_per_state_and_actor_only(make_learner, normalize, cap):
    learner = make_learner(estimator="pql", normalize_actor_q=normalize, actor_q_gap_cap=cap)
    observations = torch.tensor([[0.], [1.], [2.]])
    with torch.no_grad():
        # The twin critics disagree, and the last state has tied minimum Qs.
        learner.critic.weight.copy_(torch.tensor([[1.], [-1.], [0.], [0.]]))
        learner.critic.bias.copy_(torch.tensor([0., 4., 3., 3.]))
        learner.target_critic.load_state_dict(learner.critic.state_dict())
    raw_q = torch.tensor([[0., 3.], [1., 3.], [2., 2.]])
    actor_q = torch.tensor([[-1., 1.], [-1., 1.], [0., 0.]]) if normalize else raw_q
    if cap is not None:
        actor_q = torch.tensor([[0., 0.2 * cap], [1., 1. + 0.2 * cap], [2., 2.]])
    learner._collapse_diagnostics_tracker = sac.SACCollapseDiagnostics(learner.device)
    log_pi = learner.policy(observations).log_softmax(-1)
    expected = (log_pi.exp() * (learner.alpha * log_pi - actor_q)).sum(-1)
    raw_values = (log_pi.exp() * (raw_q - learner.alpha * log_pi)).sum(-1)
    loss, _ = learner._policy_loss_rows(observations)
    metrics = learner._collapse_diagnostics_tracker.reduce_and_reset()
    assert metrics["diagnostics/policy/q_action_gap_over_alpha_mean"] == pytest.approx(5 / (3 * 0.2))
    if cap is not None:
        assert metrics["diagnostics/policy/q_gap_cap_fraction"] == pytest.approx(2 / 3)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(learner._soft_bootstrap(observations)[0], raw_values)
    loss.sum().backward()
    torch.testing.assert_close(learner.policy.bias.grad,
                               torch.autograd.grad(expected.sum(), learner.policy.bias)[0])
    assert all(parameter.grad is None for parameter in learner.critic.parameters())


def test_short_pql_run_keeps_long_lr_schedule(make_learner):
    learner = make_learner(estimator="pql", total_timesteps=40, lr_schedule_timesteps=96, anneal_lr=True)
    full_run = make_learner(estimator="pql", total_timesteps=96, anneal_lr=True)
    for _ in range(3):
        learner.evaluate()
        learner.train()
        full_run.evaluate()
        full_run.train()
    assert learner.agent_steps == learner.config["total_timesteps"] == 40
    for name in ("scheduler", "critic_scheduler", "alpha_scheduler"):
        short, full = getattr(learner, name), getattr(full_run, name)
        assert short.T_max == full.T_max == 10
        assert short.get_last_lr() == full.get_last_lr()
        assert 0 < short.get_last_lr()[0] < short.base_lrs[0]


def test_two_row_retrace_uses_the_successor_correction(make_learner):
    learner = make_learner(bptt_horizon=3, critic_entropy_in_target=False)
    learner.evaluate()
    with torch.no_grad():
        learner.target_critic.weight.zero_()
        learner.target_critic.bias.fill_(1.)
    learner.actions[0] = torch.tensor([0, 1, 0])
    learner.logprobs[0] = torch.tensor([0., math.log(0.8), 0.])
    learner.rewards[0, 1:] = torch.tensor([2.1, 5.])
    actual = learner._row_targets(torch.tensor([0]), 3)
    # Y0 = 3 + .9 * (.8 * .2/.8) * (5 - 1).
    torch.testing.assert_close(actual, torch.tensor([[3.72, 5.]]))


@pytest.mark.parametrize("device,replay_device", [("cpu", "cpu"), ("cuda", "cpu"), ("cuda", "cuda")])
@pytest.mark.parametrize("entropy", [True, False])
def test_retrace_matches_forward_sum_and_one_step(make_learner, entropy, device, replay_device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for replay placement check")
    learner = make_learner(device=device, cpu_offload=replay_device == "cpu", bptt_horizon=5,
        critic_entropy_in_target=entropy)
    learner.evaluate()
    rows = torch.tensor([0], device=replay_device)
    learner.terminals[0].zero_()
    actions = torch.tensor([0, 1, 0, 1, 0], device=device)
    learner.actions[0] = actions.to(replay_device)
    learner.logprobs[0] = torch.tensor([0., math.log(0.8), -1000., math.log(0.2), 0.])
    with torch.no_grad():
        obs = learner.observations[0].to(device)
        probs = learner.policy(obs).softmax(-1)
        min_q = torch.minimum(*learner.target_critic(obs))
        q = min_q.gather(1, actions[:, None]).flatten()
        alpha = learner.alpha if entropy else 0.
        values = (probs * (min_q - alpha * probs.log())).sum(-1)
        one_step = learner.rewards[0, 1:].to(device) + 0.9 * values[1:]
    expected = one_step.clone()
    for start in range(4):
        weight = 1.
        for col in range(start + 1, 4):
            weight *= 0.9 * (0., 0.2, 0.8, 0.8)[col]
            expected[start] += weight * (one_step[col] - q[col])

    for chunk in (1, 3, 5):
        learner.max_minibatch_size = chunk
        actual = learner._row_targets(rows, 5)[0]
        torch.testing.assert_close(actual, expected)
        assert not actual.requires_grad
    learner.config["retrace_lambda"] = 0.
    torch.testing.assert_close(learner._row_targets(rows, 5)[0], one_step)


def test_zero_discount_returns_rewards_and_counts_linked_edges(make_learner):
    learner = make_learner(gamma=0.)
    learner.evaluate()
    targets = learner._row_targets(torch.arange(6), 4)
    torch.testing.assert_close(targets, learner.rewards[:, 1:], atol=0, rtol=0)
    assert learner.retrace_edge_count == 6
    assert learner.retrace_coefficient_sum.item() == pytest.approx(6 * 0.8)


def test_collection_preserves_behavior_across_policy_change_quota_and_fifo(make_learner):
    learner = make_learner(total_timesteps=50)
    learner.evaluate()
    with torch.no_grad():
        learner.policy.bias.copy_(torch.tensor([0.1, 0.9]).log())
    for group in range(3):
        learner.evaluate()
        for idx, env in enumerate(learner.vecenvs):
            for row in range(2 * idx, 2 * idx + 2):
                width = learner.group_lengths[idx]
                expected_start = 8 if idx <= group else 0
                states = learner.observations[row, :width, 0].tolist()
                assert states == list(range(expected_start + row % 2, expected_start + 2 * width, 2))
                for col, state in enumerate(states):
                    action = learner.actions[row, col].item()
                    assert action == env.sent[state]
                    probs = (0.1, 0.9) if idx <= group else (0.8, 0.2)
                    assert learner.logprobs[row, col].item() == pytest.approx(math.log(probs[action]))
    learner.evaluate()
    assert learner.group_lengths == [1, 4, 4]
    assert learner.agent_steps == 50 and learner.valid_inserts == 36
    learner.train()
    assert learner.sampled_transitions == 12


@pytest.mark.parametrize("estimator,filtered", [
    ("retrace", True), ("retrace", False), ("pql", False), ("n_step", False),
])
def test_cpu_update_uses_expected_targets(make_learner, estimator, filtered):
    learner = make_learner(estimator, experience_filter=(
        {"threshold_scale": 0.6} if filtered else None))
    learner.evaluate()
    # Row zero stops at col 2. Its first stopped action is still eligible with reward zero.
    learner.masks[0, 3] = False
    learner.rewards[0, 3] = 0.
    learner.terminals[0, 3] = True
    # Simultaneous terminal and truncation suppresses all bootstrapping.
    learner.truncations[0, 2] = True
    # Exclude a start in a different row.
    learner.masks[-1, 0] = False
    with torch.no_grad():
        learner.policy.weight.copy_(torch.tensor([[0.3], [-0.4]]))
        probs = learner.policy(learner.observations).softmax(-1)
        q1, q2 = learner.critic(learner.observations)
        values = (probs * (torch.minimum(q1, q2) - learner.alpha * probs.log())).sum(-1)
        actions = learner.actions.unsqueeze(-1)
        q1, q2 = (q.gather(-1, actions).squeeze(-1) for q in (q1, q2))
        targets = learner.rewards[:, 1:] + .9 * values[:, 1:]
        targets[::2, 1] = learner.rewards[::2, 2]  # true terminal
        targets[1::2, 1] = learner.rewards[1::2, 2] + .9 * values[1::2, 1]  # timeout
        targets[0, 2] = 0.
        if estimator == "retrace":
            ratio = probs[:, 1].gather(1, actions[:, 1]).flatten() / learner.logprobs[:, 1].exp()
            coeff = .8 * ratio.clamp_max(1)
            targets[:, 0] += .9 * coeff * (targets[:, 1] - torch.minimum(q1, q2)[:, 1])
        elif estimator == "pql":
            targets[:, 0] += .9 * .95 * (targets[:, 1] - values[:, 1])
        else:
            targets[:, 0] = learner.rewards[:, 1] + .9 * targets[:, 1]
        valid = learner.masks[:, :-1]
        targets = targets[valid]
        q1, q2 = q1[:, :-1][valid], q2[:, :-1][valid]
        errors = torch.maximum((targets - q1).abs(), (targets - q2).abs())
        keep = errors >= (0.6 * errors.max() if filtered else 0.)
        expected_loss = ((targets - q1).square() + (targets - q2).square())[keep].mean()
    learner.last_log_time = 0.
    logs = learner.train()
    assert learner.learner_updates == 1 and learner.sampled_transitions == 17
    assert logs["losses/target"] == pytest.approx(targets[keep].mean().item(), rel=1e-6)
    assert logs["losses/critic_loss"] == pytest.approx(expected_loss.item(), rel=1e-6)
    if estimator == "retrace":
        assert logs["replay/retrace_rank0/edge_count"] == 5
        assert logs["replay/retrace_rank0/mean_coefficient"] == pytest.approx(coeff[:-1].mean().item())
