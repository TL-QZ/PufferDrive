"""Per-update measurements for the unfiltered, single-chunk PQL16 cap experiment."""
import json
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector as vector


SAMPLES = 128  # per rank
INTERVAL = 50
HISTORY = 20
DENSE_INTERVAL = 5
DENSE_UPDATES = 100


def entropy(logp):
    return -(logp.exp() * logp).sum(-1)


def kl(logp, logq):
    return (logp.exp() * (logp - logq)).sum(-1)


def gap(values):
    first, second = values.topk(2).values.unbind(-1)
    return first - second


class UpdateProbe:
    def __init__(self, learner):
        cfg = learner.config
        if (learner.experience_filter or learner.max_minibatch_size < learner.minibatch_size
                or cfg["cpu_offload"] or cfg["return_estimator"] != "pql" or cfg["normalize_actor_q"]
                or not cfg["learn_alpha"] or cfg["actor_q_gap_cap"] is None or cfg["optimizer"] not in ("adam", "adamw")):
            raise ValueError("PQL diagnostics require the unfiltered single-chunk capped recipe")
        self.root = Path(cfg["data_dir"]) / "diagnostics"
        self.root.mkdir(parents=True, exist_ok=True)
        self.rng = torch.Generator(device=learner.device).manual_seed(10000 + learner.rank)
        self.behavior = learner.rewards.new_empty((*learner.actions.shape, cfg["action_count"]))
        self.latest = {}
        self.pending = []
        self.trigger = None

    @torch.no_grad()
    def begin(self, learner, slots, targets, width, candidates):
        self.count = slots.numel()
        self.scale = candidates / learner.world_size
        self.stats = dict(alpha=learner.alpha)
        self.cap = learner.config["actor_q_gap_cap"]
        self.index = torch.randperm(self.count, device=slots.device, generator=self.rng)[:SAMPLES]
        chosen = slots[self.index]
        # Rewards arrive one column after the action. Stop the PQL recursion at reset or padding.
        offset = torch.arange(width - 1, device=slots.device)
        column = chosen[:, None] % learner.horizon + 1 + offset
        row = chosen[:, None] // learner.horizon
        pos = row, column.clamp_max(width - 1)
        terminal, timeout, valid = learner.terminals[pos], learner.truncations[pos], learner.masks[pos]
        continues = valid & ~terminal & ~timeout
        alive = F.pad(continues[:, :-1].cumprod(1), (1, 0), value=1).bool() & (column < width)
        discount = learner.config["gamma"] * learner.config["pql_lambda"]
        reward_part = (learner.rewards[pos].masked_fill(~alive, 0) * discount ** offset).sum(1)
        self.rows = dict(rank=torch.full_like(chosen, learner.rank), slot=chosen,
            action=learner.actions.flatten()[chosen], behavior=self.behavior.flatten(0, 1)[chosen],
            obs=learner.observations.flatten(0, 1)[chosen], target=targets[self.index],
            reward=learner.rewards.flatten()[chosen + 1], terminal=terminal[:, 0],
            timeout=timeout[:, 0], valid_next=valid[:, 0], horizon=alive.sum(1),
            reward_part=reward_part, bootstrap_part=targets[self.index] - reward_part)
        self.actions, self.targets = learner.actions.flatten()[slots, None], targets

    @torch.no_grad()
    def critic(self, q1, q2):
        self.rows.update(q1_before=q1[self.index], q2_before=q2[self.index])
        errors = [q.float().gather(1, self.actions).flatten() - self.targets for q in (q1, q2)]
        self.abs_td = (errors[0].abs() + errors[1].abs()) / 2

    @torch.no_grad()
    def actor(self, logits, q1, q2, effective, alpha):
        # Empty ranks backpropagate a dummy row. Exclude it from all measurements.
        self.logits = logits
        logits.retain_grad()
        self.rows.update(logits=logits[self.index], q1=q1[self.index], q2=q2[self.index],
                         effective=effective[self.index])
        raw = torch.minimum(q1, q2)[:self.count]
        logp = logits[:self.count].float().log_softmax(-1)
        raw_opt = (raw / alpha).log_softmax(-1)
        opt = (effective[:self.count] / alpha).log_softmax(-1)
        maximum = logp.amax(-1).exp()
        self.full = dict(gap=gap(raw), abs_td=self.abs_td, entropy_raw=entropy(raw_opt),
            entropy_effective=entropy(opt), kl_actor_effective=kl(logp, opt),
            max_prob=maximum, near_deterministic=(maximum >= .99).float(),
            above_cap_bound=(maximum > torch.sigmoid(alpha.new_tensor(self.cap))).float(),
            cap_fraction=(raw > effective[:self.count]).any(-1).float(), logit_gap=gap(logp),
            logit_range=logp.amax(-1) - logp.amin(-1), effective_gap=gap(effective[:self.count]))

    @torch.no_grad()
    def before_step(self, learner):
        # Undo the DDP loss multiplier to recover the signed per-decision derivative.
        self.rows["grad"] = self.logits.grad[self.index].float() * self.scale
        del self.logits
        # Match eager execution and batch shape on both sides of the actor step.
        with learner.amp_context:
            obs = self.rows["obs"]
            self.rows["before"] = learner.uncompiled_policy(obs).float() if len(obs) else self.rows["logits"]
        if learner.rank == 0:
            params = [p for p in learner.uncompiled_policy.parameters() if p.grad is not None]
            self.params = params
            self.previous = vector(params)
            grad = vector(p.grad for p in params)
            if learner.learner_updates:
                momentum = vector(learner.optimizer.state[p]["exp_avg"] for p in params)
                self.stats["momentum_grad_cos"] = F.cosine_similarity(grad, momentum, dim=0)

    @torch.no_grad()
    def finish(self, learner, batch_entropy):
        obs = self.rows["obs"]
        if len(obs):
            with learner.amp_context:
                self.rows["after"] = learner.uncompiled_policy(obs).float()
            self.rows["after_fp32"] = learner.uncompiled_policy(obs)
            self.rows["q1_fp32"], self.rows["q2_fp32"] = learner.uncompiled_critic(obs)
        else:
            self.rows.update(dict.fromkeys(("after", "after_fp32", "q1_fp32", "q2_fp32"), self.rows["logits"]))

        # One fixed-size collective, including uneven last batches and empty ranks.
        sizes = [v.shape[1] if v.ndim == 2 else 1 for v in self.rows.values()]
        sample = torch.cat([v.float().view(len(obs), size) for v, size in zip(self.rows.values(), sizes)], 1)
        full = torch.stack(list(self.full.values()), 1)
        packet = torch.cat([F.pad(full, (0, 0, 0, learner.minibatch_size - self.count), value=-1).flatten(),
                            F.pad(sample, (0, 0, 0, SAMPLES - len(obs)), value=-1).flatten()])
        if learner.distributed:
            gathered = packet.new_empty(learner.world_size * packet.numel())
            dist.all_gather_into_tensor(gathered, packet)
            packet = gathered
        if learner.rank:
            return
        delta = vector(self.params) - self.previous
        self.stats.update(param_step=delta.norm(), relative_step=delta.norm() / self.previous.norm(),
            alpha_after=learner.alpha, alpha_momentum=learner.alpha_optimizer.state[learner.log_alpha]["exp_avg"],
            entropy=batch_entropy)
        metrics = {key: value.item() for key, value in self.stats.items()}
        metrics.update(update=learner.learner_updates, agent_steps=learner.agent_steps,
                       lr=learner.optimizer.param_groups[0]["lr"])
        packet = packet.view(learner.world_size, -1).cpu()
        split = learner.minibatch_size * len(self.full)
        full = packet[:, :split].reshape(-1, len(self.full))
        full = full[full[:, 0] != -1]
        metrics.update(zip(self.full, full.mean(0).tolist()))
        raw = full[:, 0] / metrics["alpha"]
        metrics.update(valid=len(raw), gap_over_alpha=raw.mean().item(), gap_std=raw.std(correction=0).item(),
            gap_max=raw.max().item(),
            effective_gap_over_alpha=metrics["effective_gap"] / metrics["alpha"])
        percentiles = (50, 75, 90, 95, 97.5, 99)
        levels = torch.tensor(percentiles, dtype=torch.float64) / 100
        for percentile, value in zip(percentiles, torch.quantile(raw.double(), levels)):
            metrics[f"gap_p{percentile}"] = value.item()
        sample = packet[:, split:].reshape(-1, sum(sizes))
        sample = sample[sample[:, 0] != -1]
        rows = {key: value.squeeze(1) if self.rows[key].ndim == 1 else value
                for key, value in zip(self.rows, sample.split(sizes, 1))}
        self.measure(rows, metrics)
        self.latest = {"pql16/" + key: value for key, value in metrics.items() if key != "agent_steps"}
        with (self.root / "updates.jsonl").open("a") as stream:
            print(json.dumps(metrics), file=stream)
        self.pending.append(dict(update=learner.learner_updates, alpha=metrics["alpha"], **rows))
        if len(self.pending) == INTERVAL or learner.agent_steps >= learner.config["total_timesteps"]:
            torch.save(self.pending, self.root / f"rows_{learner.learner_updates:06d}.pt")
            self.pending.clear()
        self.snapshot(learner, metrics)

    @staticmethod
    def measure(rows, metrics):
        alpha = metrics["alpha"]
        z, after = rows["before"], rows["after"]
        logp = rows["logits"].log_softmax(-1)
        before_logp, next_logp = z.log_softmax(-1), after.log_softmax(-1)
        p, q = logp.exp(), rows["effective"]
        raw = torch.minimum(rows["q1"], rows["q2"])
        opt, raw_opt = (q / alpha).log_softmax(-1), (raw / alpha).log_softmax(-1)
        advantage = q - (p * q).sum(-1, keepdim=True)
        gq, gh = -p * advantage, alpha * p * (logp + entropy(logp)[:, None])
        delta = after - z
        delta -= delta.mean(-1, keepdim=True)
        rows.update(grad_q=gq, grad_entropy=gh,
            td1=rows["q1_before"].gather(1, rows["action"].long()[:, None]).flatten() - rows["target"],
            td2=rows["q2_before"].gather(1, rows["action"].long()[:, None]).flatten() - rows["target"])
        loss_change = alpha * (kl(next_logp, opt) - kl(before_logp, opt))
        favorite = p.argmax(-1, keepdim=True)
        values = dict(entropy=entropy(logp), entropy_change=entropy(next_logp) - entropy(before_logp),
            kl_behavior=kl(rows["behavior"].log_softmax(-1), logp), kl_step=kl(before_logp, next_logp),
            kl_actor_raw=kl(logp, raw_opt), kl_raw_actor=kl(raw_opt, logp), kl_effective_actor=kl(opt, logp),
            raw_max_prob=raw_opt.exp().amax(-1), effective_max_prob=opt.exp().amax(-1),
            actor_q_agree=(favorite.flatten() == raw.argmax(-1)).float(),
            favorite_rank=1. + (raw > raw.gather(1, favorite)).sum(-1),
            prob_q_best=p.gather(1, raw.argmax(-1, keepdim=True)),
            q_range=raw.amax(-1) - raw.amin(-1), q_std=raw.std(-1, correction=0),
            advantage_rms=(p * advantage.square()).sum(-1).sqrt(),
            twin_gap=(rows["q1"] - rows["q2"]).abs(), twin_agree=(rows["q1"].argmax(-1) == rows["q2"].argmax(-1)).float(),
            critic_gap_change=gap(raw) - gap(torch.minimum(rows["q1_before"], rows["q2_before"])),
            grad_q=gq.norm(dim=1), grad_entropy=gh.norm(dim=1), grad_cos=F.cosine_similarity(gq, gh),
            grad_error=(rows["grad"] - gq - gh).abs(), step_cos=F.cosine_similarity(-rows["grad"], delta),
            logit_step=delta.norm(dim=1), logit_gap_change=gap(after) - gap(z),
            loss_change=loss_change, loss_increase=(loss_change > 0).float(),
            forward_logit_error=(rows["logits"] - z).abs(), precision_logit_error=(after - rows["after_fp32"]).abs(),
            precision_q_error=(raw - torch.minimum(rows["q1_fp32"], rows["q2_fp32"])).abs())
        metrics.update({"sample_" + key: value.mean().item() for key, value in values.items()})
        metrics["sample_marginal_entropy"] = torch.special.entr(p.mean(0)).sum().item()

    def snapshot(self, learner, metrics):
        update = learner.learner_updates
        if self.trigger is None and metrics["entropy"] < 1.0:
            self.trigger = update
        if self.trigger is None:
            if update % INTERVAL:
                return
        elif update - self.trigger > DENSE_UPDATES or (update - self.trigger) % DENSE_INTERVAL:
            return
        path = self.root / f"state_{update:06d}.pt"
        torch.save(learner._learner_state(), path.with_suffix(".tmp"))
        path.with_suffix(".tmp").replace(path)
        if self.trigger is None and update > HISTORY * INTERVAL:
            (self.root / f"state_{update - HISTORY * INTERVAL:06d}.pt").unlink(missing_ok=True)
