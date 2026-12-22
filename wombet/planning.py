"""Uncertainty-penalized CEM, trajectory filtering, and reward relabeling."""

from dataclasses import dataclass

import torch

from .replay import Batch
from .task import ACTION_DIM, STATE_DIM


@torch.no_grad()
def _sequence_scores(model, states, actions, reward, gamma, penalty):
    count, candidates, horizon, _ = actions.shape
    predicted = (
        states[:, None, :].expand(count, candidates, STATE_DIM).reshape(-1, STATE_DIM)
    )
    scores = torch.zeros(count * candidates)
    for t in range(horizon):
        action = actions[:, :, t].reshape(-1, ACTION_DIM)
        means, _, uncertainty = model.predict(predicted, action)
        score = reward(predicted, action) - penalty * uncertainty
        scores += gamma**t * score.squeeze(-1)
        predicted = means.mean(dim=0)
    return scores.reshape(count, candidates)


@torch.no_grad()
def plan(model, states, reward, rng, *, horizon, gamma, penalty):
    """Fit a distribution over action sequences and return each best first action."""
    count = states.shape[0]
    candidates, elites, iterations = 48, 8, 2
    mean = torch.zeros(count, horizon, ACTION_DIM)
    std = torch.full_like(mean, 0.8)
    rows = torch.arange(count)[:, None]
    for _ in range(iterations):
        noise = torch.randn(count, candidates, horizon, ACTION_DIM, generator=rng)
        sequences = (mean[:, None] + std[:, None] * noise).clamp(-1.0, 1.0)
        sequences[:, 0] = mean
        scores = _sequence_scores(model, states, sequences, reward, gamma, penalty)
        best = sequences[rows, scores.topk(elites, dim=1).indices]
        mean = best.mean(dim=1)
        std = best.std(dim=1, unbiased=False).clamp_min(0.12)
    return best[:, 0, 0]


@dataclass
class Filter:
    returns: torch.Tensor
    uncertainty: torch.Tensor
    accepted: torch.Tensor
    min_return: float
    max_uncertainty: float


def filter_trajectories(returns, uncertainty, *, min_return=None, max_uncertainty=None):
    """Accept only trajectories that meet both source-side thresholds."""
    if not (torch.isfinite(returns).all() and torch.isfinite(uncertainty).all()):
        raise FloatingPointError("The world model produced a non-finite rollout.")

    if min_return is None:
        min_return = float(returns.quantile(0.40))
    if max_uncertainty is None:
        max_uncertainty = float(uncertainty.quantile(0.60))
    accepted = (returns >= min_return) & (uncertainty <= max_uncertainty)
    return Filter(returns, uncertainty, accepted, min_return, max_uncertainty)


@torch.no_grad()
def generate_prior(
    model,
    source,
    target,
    rng,
    *,
    rollouts,
    length,
    horizon,
    gamma,
    penalty,
    min_return=None,
    max_uncertainty=None,
):
    """Generate synthetic source trajectories, then label accepted states for the target."""
    states = source.reset(rollouts, rng)
    rows = torch.arange(rollouts)
    # Keep one ensemble member per rollout so model variation is consistent in time.
    members = torch.randint(len(model.members), (rollouts,), generator=rng)
    history = []
    for _ in range(length):
        actions = plan(
            model,
            states,
            source.reward,
            rng,
            horizon=horizon,
            gamma=gamma,
            penalty=penalty,
        )
        means, scales, uncertainty = model.predict(states, actions)
        noise = torch.randn(states.shape, generator=rng)
        next_states = means[members, rows] + scales[members, rows] * noise
        history.append(
            (states, actions, next_states, source.reward(states, actions), uncertainty)
        )
        states = next_states

    states, actions, next_states, rewards, uncertainty = [
        torch.stack(values, dim=1) for values in zip(*history)
    ]
    discount = gamma ** torch.arange(length)
    returns = (rewards.squeeze(-1) * discount).sum(dim=1)
    stats = filter_trajectories(
        returns,
        uncertainty.mean(dim=1).squeeze(-1),
        min_return=min_return,
        max_uncertainty=max_uncertainty,
    )

    keep = stats.accepted
    states = states[keep].reshape(-1, STATE_DIM)
    actions = actions[keep].reshape(-1, ACTION_DIM)
    next_states = next_states[keep].reshape(-1, STATE_DIM)
    uncertainty = uncertainty[keep].reshape(-1, 1)
    # The synthetic horizon is a time limit, so its last transition can bootstrap.
    target_rewards = target.reward(states, actions)
    return Batch(
        states,
        actions,
        next_states,
        target_rewards,
        torch.zeros_like(target_rewards),
        uncertainty,
    ), stats
