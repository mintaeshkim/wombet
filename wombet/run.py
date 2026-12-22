"""Run alternating world-model refinement and target policy learning."""

import csv
import json
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path

import torch

from .agent import AdaptiveMix, Agent
from .planning import generate_prior
from .replay import Replay, concatenate, mixed_batch
from .task import ACTION_DIM, EPISODE_STEPS, make_tasks
from .world_model import WorldModel


@dataclass(frozen=True)
class Config:
    seed: int = 7
    source_steps: int = 1800
    target_steps: int = 1400
    rounds: int = 2
    model_updates: int = 180
    offline_updates: int = 320
    rollouts: int = 24
    rollout_length: int = 32
    planning_horizon: int = 10
    batch_size: int = 128
    gamma: float = 0.97
    penalty: float = 2.0
    min_return: float | None = None
    max_uncertainty: float | None = None

    def __post_init__(self):
        counts = (
            self.source_steps,
            self.target_steps,
            self.rounds,
            self.model_updates,
            self.rollouts,
            self.rollout_length,
            self.planning_horizon,
            self.batch_size,
        )
        if min(counts) < 1 or self.offline_updates < 0:
            raise ValueError(
                "Training counts must be positive, with optional offline updates."
            )
        if self.rounds > self.target_steps:
            raise ValueError("Rounds cannot exceed the number of target steps.")
        if not 0 <= self.gamma < 1 or not isfinite(self.penalty) or self.penalty < 0:
            raise ValueError(
                "Use a discount in [0, 1) and a finite nonnegative penalty."
            )
        if self.min_return is not None and not isfinite(self.min_return):
            raise ValueError("The minimum return must be finite.")
        limit = self.max_uncertainty
        if limit is not None and (not isfinite(limit) or limit < 0):
            raise ValueError(
                "The uncertainty threshold must be finite and nonnegative."
            )


@dataclass
class Evaluation:
    mean_return: float
    mean_distance: float
    path: torch.Tensor


@torch.no_grad()
def evaluate(actor, task, seed, episodes=8):
    rng = torch.Generator().manual_seed(seed)
    states = task.reset(episodes, rng)
    positions = [states[0, :2]]
    returns = torch.zeros(episodes, 1)
    for _ in range(EPISODE_STEPS):
        states, rewards = task.step(states, actor(states))
        returns += rewards
        positions.append(states[0, :2])
    distance = (states[:, :2] - task.goal).norm(dim=1)
    return Evaluation(
        returns.mean().item(), distance.mean().item(), torch.stack(positions)
    )


def _observe_source(source, count, rng):
    replay = Replay(count)
    for i in range(count):
        if i % EPISODE_STEPS == 0:
            state = source.reset(1, rng)[0]
        # Temporally correlated exploration covers more of the workspace.
        if i % 7 == 0:
            direction = 2 * torch.rand(ACTION_DIM, generator=rng) - 1
        action = 0.8 * direction + 0.2 * (2 * torch.rand(ACTION_DIM, generator=rng) - 1)
        next_state, reward = source.step(state, action)
        replay.add(state, action, next_state, reward)
        state = next_state
    return replay.batch


def _write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train(config, output):
    from .plot import save_summary

    torch.manual_seed(config.seed)
    rng = torch.Generator().manual_seed(config.seed + 1)
    evaluation_seed = config.seed + 10_000
    output = Path(output)
    output.mkdir(parents=True)
    source, target = make_tasks()
    source_data = _observe_source(source, config.source_steps, rng)
    online = Replay(config.target_steps)
    model = WorldModel(source_data)
    agent = Agent(config.gamma, config.penalty)
    mixing = AdaptiveMix()
    target_state = target.reset(1, rng)[0]
    metrics, filter_rows = [], []
    first_filter = None
    before = None
    fraction = 0.0

    def measure(step):
        result = evaluate(agent.actor, target, evaluation_seed)
        metrics.append(
            {
                "target_steps": step,
                "mean_return": result.mean_return,
                "mean_final_distance": result.mean_distance,
                "prior_fraction": fraction,
                "online_td_ema": mixing.td_ema,
            }
        )
        print(
            f"Target steps {step:4d} | return {result.mean_return:6.2f} | prior {fraction:.0%}",
            flush=True,
        )
        return result

    for iteration in range(config.rounds):
        # Refine only with observed transitions from the two tasks.
        observed = concatenate(source_data, online.batch)
        model.fit(observed, config.model_updates, rng)
        prior, stats = generate_prior(
            model,
            source,
            target,
            rng,
            rollouts=config.rollouts,
            length=config.rollout_length,
            horizon=config.planning_horizon,
            gamma=config.gamma,
            penalty=config.penalty,
            min_return=config.min_return,
            max_uncertainty=config.max_uncertainty,
        )
        print(
            f"Round {iteration + 1} | model fitted on {observed.size} transitions | "
            f"kept {int(stats.accepted.sum())}/{config.rollouts} synthetic trajectories",
            flush=True,
        )
        filter_rows.extend(
            {
                "round": iteration + 1,
                "trajectory": i,
                "source_return": score,
                "mean_disagreement": uncertainty,
                "accepted": accepted,
                "min_return": stats.min_return,
                "max_uncertainty": stats.max_uncertainty,
                "observed_transitions": observed.size,
            }
            for i, (score, uncertainty, accepted) in enumerate(
                zip(
                    stats.returns.tolist(),
                    stats.uncertainty.tolist(),
                    stats.accepted.tolist(),
                )
            )
        )
        if iteration == 0:
            first_filter = stats
            if prior.size and config.offline_updates:
                for _ in range(config.offline_updates):
                    agent.pretrain(prior.sample(config.batch_size, rng), rng)
                fraction = 1.0
            before = measure(0)

        end = (iteration + 1) * config.target_steps // config.rounds
        for step in range(online.size + 1, end + 1):
            action = agent.act(target_state, rng)
            next_state, reward = target.step(target_state, action)
            online.add(target_state, action, next_state, reward)
            target_state = next_state
            if step % EPISODE_STEPS == 0:
                target_state = target.reset(1, rng)[0]

            recent = online.batch
            if step == 1 or step % 25 == 0:
                td = agent.online_td_error(
                    recent.take(slice(-512, None)).sample(config.batch_size, rng), rng
                )
                mixing.observe(td)
            update, fraction = mixed_batch(
                prior, recent, config.batch_size, mixing.fraction, rng
            )
            agent.update(update, rng)
            if step % 100 == 0 or step == end:
                after = measure(step)

    torch.save(agent.actor.state_dict(), output / "policy.pt")
    _write_rows(output / "metrics.csv", metrics)
    _write_rows(output / "trajectories.csv", filter_rows)
    (output / "config.json").write_text(
        json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8"
    )
    save_summary(output / "demo.png", first_filter, metrics, before, after, target.goal)
    print(f"Saved policy, CSV logs, and demo.png to {output}", flush=True)
