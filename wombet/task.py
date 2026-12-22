"""Two point-mass tasks with shared dynamics and different starts and rewards."""

import torch

STATE_DIM = 4
ACTION_DIM = 2
POSITION_LIMIT = 1.65
EPISODE_STEPS = 42


class PointMass:
    """A continuous 2D task. State contains position followed by velocity."""

    def __init__(self, start, goal):
        self.start = torch.tensor(start, dtype=torch.float32)
        self.goal = torch.tensor(goal, dtype=torch.float32)

    def reset(self, count, rng):
        position = self.start + 0.40 * (torch.rand(count, 2, generator=rng) - 0.5)
        return torch.cat((position, torch.zeros_like(position)), dim=-1)

    def reward(self, states, actions):
        distance_sq = (states[..., :2] - self.goal).square().sum(-1, keepdim=True)
        speed_sq = states[..., 2:].square().sum(-1, keepdim=True)
        effort = actions.square().sum(-1, keepdim=True)
        return 1.0 - 0.6 * distance_sq - 0.14 * speed_sq - 0.025 * effort

    def step(self, states, actions):
        actions = actions.clamp(-1.0, 1.0)
        position, velocity = states[..., :2], states[..., 2:]
        velocity = 0.80 * velocity + 0.26 * actions + 0.018 * (2 * position).sin()
        proposed = position + 0.14 * velocity
        next_position = proposed.clamp(-POSITION_LIMIT, POSITION_LIMIT)
        velocity = torch.where(proposed == next_position, velocity, 0.0)
        next_states = torch.cat((next_position, velocity), dim=-1)
        return next_states, self.reward(states, actions)


def make_tasks():
    return (
        PointMass(start=(-0.78, -0.43), goal=(0.60, 0.35)),
        PointMass(start=(-0.82, -0.15), goal=(0.58, 0.67)),
    )
