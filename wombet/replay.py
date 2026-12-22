"""Transition batches and mixed sampling from prior and target experience."""

from typing import NamedTuple

import torch

from .task import ACTION_DIM, STATE_DIM


class Batch(NamedTuple):
    states: torch.Tensor
    actions: torch.Tensor
    next_states: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    uncertainty: torch.Tensor

    @property
    def size(self):
        return self.states.shape[0]

    def take(self, indices):
        return Batch(*(column[indices] for column in self))

    def sample(self, count, rng):
        return self.take(torch.randint(self.size, (count,), generator=rng))


def concatenate(*batches):
    return Batch(*(torch.cat(columns) for columns in zip(*batches)))


class Replay:
    """Preallocate one row per environment step for a finite training run."""

    def __init__(self, capacity):
        self._data = Batch(
            torch.empty(capacity, STATE_DIM),
            torch.empty(capacity, ACTION_DIM),
            torch.empty(capacity, STATE_DIM),
            torch.empty(capacity, 1),
            torch.zeros(capacity, 1),
            torch.zeros(capacity, 1),
        )
        self.size = 0

    def add(self, state, action, next_state, reward, terminated=False):
        i = self.size
        self._data.states[i] = state
        self._data.actions[i] = action
        self._data.next_states[i] = next_state
        self._data.rewards[i] = reward
        self._data.terminated[i] = terminated
        self.size += 1

    @property
    def batch(self):
        return self._data.take(slice(self.size))


def mixed_batch(prior, online, size, prior_fraction, rng):
    """Sample from both sets with replacement and report the realized fraction."""
    if not online.size:
        return prior.sample(size, rng), 1.0
    if not prior.size:
        return online.sample(size, rng), 0.0

    n_prior = round(size * prior_fraction)
    if n_prior == 0:
        return online.sample(size, rng), 0.0
    if n_prior == size:
        return prior.sample(size, rng), 1.0
    return (
        concatenate(prior.sample(n_prior, rng), online.sample(size - n_prior, rng)),
        n_prior / size,
    )
