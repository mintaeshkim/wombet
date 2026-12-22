"""Off-policy actor-critic with pessimistic targets and TD-based replay mixing."""

from copy import deepcopy

import torch
from torch import nn

from .task import ACTION_DIM, STATE_DIM


class Actor(nn.Module):
    """Squashed Gaussian policy with a fixed exploration standard deviation."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(STATE_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, ACTION_DIM),
        )

    def forward(self, states, rng=None):
        actions = self.network(states)
        if rng is not None:
            actions = actions + 0.25 * torch.randn(actions.shape, generator=rng)
        return actions.tanh()


def _critic():
    return nn.Sequential(
        nn.Linear(STATE_DIM + ACTION_DIM, 64),
        nn.LayerNorm(64),
        nn.ReLU(),
        nn.Linear(64, 64),
        nn.LayerNorm(64),
        nn.ReLU(),
        nn.Linear(64, 1),
    )


class Agent:
    def __init__(self, gamma, penalty):
        self.gamma = gamma
        self.penalty = penalty
        self.actor = Actor()
        self.critics = nn.ModuleList([_critic(), _critic()])
        self.target_critics = deepcopy(self.critics).requires_grad_(False)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=3e-4)
        self.critic_optimizer = torch.optim.Adam(self.critics.parameters(), lr=3e-4)

    @torch.no_grad()
    def act(self, states, rng=None):
        return self.actor(states, rng)

    @staticmethod
    def values(critics, states, actions):
        inputs = torch.cat((states, actions), dim=-1)
        return torch.stack([critic(inputs) for critic in critics])

    @torch.no_grad()
    def bellman_target(self, data, rng):
        next_actions = self.actor(data.next_states, rng)
        future = (
            self.values(self.target_critics, data.next_states, next_actions)
            .min(dim=0)
            .values
        )
        # Observed target transitions have zero uncertainty and keep their full reward.
        return (
            data.rewards
            - self.penalty * data.uncertainty
            + self.gamma * (1.0 - data.terminated) * future
        )

    def _train_critics(self, data, rng):
        target = self.bellman_target(data, rng)
        values = self.values(self.critics, data.states, data.actions)
        critic_loss = (values - target).square().mean()
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        self.critic_optimizer.step()

        with torch.no_grad():
            for target_param, param in zip(
                self.target_critics.parameters(), self.critics.parameters()
            ):
                target_param.lerp_(param, 0.01)

    def _train_actor(self, loss):
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.actor_optimizer.step()

    def pretrain(self, prior, rng):
        """Warm-start the demo policy on actions supported by the prior."""
        self._train_critics(prior, rng)
        action_error = self.actor(prior.states) - prior.actions
        self._train_actor(action_error.square().mean())

    def update(self, data, rng):
        self._train_critics(data, rng)
        self.critics.requires_grad_(False)
        actions = self.actor(data.states, rng)
        actor_loss = (
            -self.values(self.critics, data.states, actions).min(dim=0).values.mean()
        )
        self._train_actor(actor_loss)
        self.critics.requires_grad_(True)

    @torch.no_grad()
    def online_td_error(self, data, rng):
        target = self.bellman_target(data, rng)
        values = self.values(self.critics, data.states, data.actions)
        return (values - target).abs().mean().item()


class AdaptiveMix:
    """Use an EMA of recent target TD error to set the offline fraction."""

    def __init__(self, gain=1.0, beta=0.20, minimum=0.10, maximum=0.75):
        self.gain, self.beta = gain, beta
        self.minimum, self.maximum = minimum, maximum
        self.td_ema = None
        self.fraction = maximum

    def observe(self, td_error):
        previous = td_error if self.td_ema is None else self.td_ema
        self.td_ema = (1 - self.beta) * previous + self.beta * td_error
        self.fraction = min(self.maximum, max(self.minimum, self.gain * self.td_ema))
        return self.fraction
