"""Semantic checks for off-policy, entropy-regularized Retrace returns."""

import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from pufferlib import pufferl_sac as sac


def test_two_row_retrace_uses_the_successor_correction():
    targets = sac.compute_retrace_targets(
        one_step_targets=torch.tensor([3., 5.]),
        discounts=torch.tensor([0.9, 0.]),
        trace_coefficients=torch.tensor([0., 0.2]),
        recorded_q=torch.tensor([0., 1.]),
        segment_offsets=[0, 2],
    )
    torch.testing.assert_close(targets, torch.tensor([3.72, 5.]))


class _TwoAgentEnv:
    num_agents = 2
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
        infos = []
        if timeout.any():
            infos.append({sac.FINAL_OBSERVATIONS_INFO_KEY: {
                "env_ids": ids[timeout].numpy(), "observations": [[40.]],
            }})
        self.tick += 1
        return self.states[:, None], self.states.float(), terminal, timeout, infos, ids, ids >= 0

    def send(self, actions):
        self.sent.update(zip(self.states.tolist(), actions.tolist()))


class _TwinCritic(nn.Linear):
    def forward(self, observations):
        return super().forward(observations).chunk(2, dim=-1)


@pytest.fixture
def make_learner(tmp_path, monkeypatch):
    monkeypatch.setattr(sac.ppo, "Utilization", object)
    monkeypatch.setattr(sac.PuffeSAC, "print_dashboard", lambda *args, **kwargs: None)

    def make(estimator="retrace", capacity=6, replay_device="cpu", **settings):
        env = _TwoAgentEnv()
        actor = nn.Linear(1, 2)
        critic = _TwinCritic(1, 4)
        with torch.no_grad():
            actor.weight.zero_()
            actor.bias.copy_(torch.tensor([0.8, 0.2]).log())
            critic.weight.copy_(torch.tensor([[0.1], [0.2], [0.3], [0.1]]))
            critic.bias.copy_(torch.tensor([1., 3., 2., -1.]))
        if estimator == "n_step":
            replay = sac.TensorReplay(capacity, (1,))
        else:
            replay = sac.SequenceReplay(
                capacity, (1,), env.num_agents, device=replay_device,
                pin_memory=replay_device == "cpu" and settings.get("device") == "cuda",
                store_behavior_logprobs=estimator == "retrace",
            )
        config = dict(action_count=2, data_dir=str(tmp_path), return_estimator=estimator,
            total_timesteps=64, batch_size=capacity, minibatch_size=capacity,
            max_minibatch_size=2, checkpoint_interval=None, gamma=0.9, retrace_lambda=0.8)
        config.update(settings)
        return sac.PuffeSAC(config, env, actor, critic, replay, reset_env=False)

    return make


@pytest.mark.parametrize("device,replay_device", [("cpu", "cpu"), ("cuda", "cpu"), ("cuda", "cuda")])
@pytest.mark.parametrize("entropy", [True, False])
def test_retrace_matches_forward_sum_and_one_step(make_learner, entropy, device, replay_device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for replay placement check")
    learner = make_learner(device=device, replay_device=replay_device, critic_entropy_in_target=entropy)
    actions = torch.tensor([0, 1, 0, 1, 0])
    log_mu = torch.tensor([0., math.log(0.8), -1000., math.log(0.2), 0.])
    for row, action in enumerate(actions):
        learner.replay.add_sequence([0], [[row]], [action], [row + 1.], [[row + 1]],
            [0.9], [row == 3], [False], behavior_logprobs=log_mu[row:row + 1])
    indices = torch.arange(5)
    offsets = torch.tensor([0, 4, 5])
    obs, actions, rewards, next_obs, discounts = (
        field.to(device) for field in learner.replay.get_batch(indices)
    )

    # Independent forward sum of soft Bellman residuals, one suffix at a time.
    with torch.no_grad():
        probs = learner.policy(next_obs).softmax(-1)
        q = torch.minimum(*learner.target_critic(obs)).gather(1, actions[:, None]).flatten()
        next_q = torch.minimum(*learner.target_critic(next_obs))
        alpha = learner.alpha if entropy else 0.
        one_step = rewards + discounts * (probs * (next_q - alpha * probs.log())).sum(-1)
    expected = one_step.clone()
    # pi/mu for the three successor actions is 1/4, above 1, and exactly 1.
    coefficients = [0., 0.2, 0.8, 0.8]
    for start in range(4):
        weight = 1.
        for row in range(start + 1, 4):
            weight *= discounts[row - 1].item() * coefficients[row]
            expected[start] += weight * (one_step[row] - q[row])

    for chunk in (1, 3, 5):
        learner.max_minibatch_size = chunk
        actual = learner._prepare_sequence_targets(indices, offsets)
        torch.testing.assert_close(actual, expected)
        assert not actual.requires_grad
    assert learner.retrace_edge_count == 9
    assert learner.retrace_coefficient_sum.item() / 9 == pytest.approx(0.6)
    learner.replay.behavior_logprobs[0] = -40.
    learner.replay.transitions.rewards[4] += 200.
    torch.testing.assert_close(learner._prepare_sequence_targets(indices, offsets)[:4], expected[:4])
    sac_targets = learner._prepare_n_step_targets(indices)
    torch.testing.assert_close(learner._prepare_sequence_targets(indices, torch.arange(6)), sac_targets)
    learner.config["retrace_lambda"] = 0.
    torch.testing.assert_close(learner._prepare_sequence_targets(indices, offsets), sac_targets)


def test_zero_discount_returns_rewards_and_counts_linked_edges(make_learner):
    learner = make_learner(gamma=0.)
    learner.evaluate()
    (indices, offsets), = learner.replay.build_epoch_batches(128, 6)
    rewards = learner.replay.get_batch(indices)[2]
    targets = learner._prepare_sequence_targets(indices, offsets)
    torch.testing.assert_close(targets, rewards, atol=0, rtol=0)
    assert learner.retrace_edge_count == 2
    assert learner.retrace_coefficient_sum.item() == pytest.approx(2 * 0.8)


def test_collection_preserves_behavior_across_policy_change_quota_and_fifo(make_learner):
    learner = make_learner(capacity=5, replay_update_ratio=0.6)
    learner.evaluate()
    policy_change_state = 2 * learner.vecenv.tick
    with torch.no_grad():
        learner.policy.bias.copy_(torch.tensor([0.1, 0.9]).log())
    learner.evaluate()
    indices = torch.arange(5)
    states, _, _, _, _ = learner.replay.get_batch(indices)
    states = states.flatten().tolist()
    actions, log_mu = learner.replay.get_behavior_actions(indices)
    expected = []
    for state, action in zip(states, actions.tolist()):
        assert action == learner.vecenv.sent[state]
        probs = (0.8, 0.2) if state < policy_change_state else (0.1, 0.9)
        expected.append(math.log(probs[action]))
    assert min(states) < policy_change_state <= max(states)
    assert learner.valid_inserts == 8 and learner.nstep_logged_quota_discarded == 2
    torch.testing.assert_close(log_mu, torch.tensor(expected))


@pytest.mark.parametrize("estimator,filtered", [
    ("retrace", True), ("retrace", False), ("pql", False), ("n_step", False),
])
def test_cpu_update_uses_expected_targets(make_learner, estimator, filtered):
    learner = make_learner(estimator, experience_filter=(
        {"threshold_scale": 0.6} if filtered else None))
    learner.evaluate()
    indices = torch.arange(6)
    obs, actions, rewards, next_obs, discounts = learner.replay.get_batch(indices)
    # Tick two ends both chains. Agent zero terminates, agent one times out at state 40.
    assert discounts[obs.flatten() == 2].item() == 0.
    assert next_obs[obs.flatten() == 3].item() == 40.
    with torch.no_grad():
        # The current actor now depends on the state; the stored behavior was constant.
        learner.policy.weight.copy_(torch.tensor([[0.3], [-0.4]]))
        probs = learner.policy(next_obs).softmax(-1)
        next_q = torch.minimum(*learner.target_critic(next_obs))
        values = (probs * (next_q - learner.alpha * probs.log())).sum(-1)
        targets = rewards + discounts * values
        q1, q2 = (head.gather(1, actions[:, None]).flatten() for head in learner.critic(obs))
        coefficients = []
        for state in (0, 1):
            row = (obs.flatten() == state).nonzero().item()
            successor = (obs.flatten() == state + 2).nonzero().item()
            if estimator == "retrace":
                action = actions[successor].item()
                ratio = probs[row, action].item() / (0.8, 0.2)[action]
                coefficient = 0.8 * min(1., ratio)
                coefficients.append(coefficient)
                baseline = min(q1[successor], q2[successor])
                targets[row] += discounts[row] * coefficient * (targets[successor] - baseline)
            elif estimator == "pql":
                targets[row] += discounts[row] * 0.95 * (targets[successor] - values[row])
        errors = torch.maximum((targets - q1).abs(), (targets - q2).abs())
        keep = errors >= (0.6 * errors.max() if filtered else 0.)
        expected_loss = ((targets - q1).square() + (targets - q2).square())[keep].mean()
    if filtered:
        assert 0 < keep.sum() < len(keep)
    learner.last_log_time = 0.
    logs = learner.train()
    assert learner.learner_updates == 1
    assert logs["losses/target"] == pytest.approx(targets[keep].mean().item(), rel=1e-6)
    assert logs["losses/critic_loss"] == pytest.approx(expected_loss.item(), rel=1e-6)
    if estimator == "retrace":
        assert logs["replay/retrace_rank0/edge_count"] == 2
        assert logs["replay/retrace_rank0/mean_coefficient"] == pytest.approx(sum(coefficients) / 2)
