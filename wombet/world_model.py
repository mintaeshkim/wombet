"""Bootstrapped probabilistic ensemble for state-delta prediction."""

import torch
from torch import nn

from .task import ACTION_DIM, STATE_DIM


class WorldModel(nn.Module):
    def __init__(self, source, ensemble_size=3):
        super().__init__()
        self.members = nn.ModuleList(
            nn.Sequential(
                nn.Linear(STATE_DIM + ACTION_DIM, 48),
                nn.SiLU(),
                nn.Linear(48, 48),
                nn.SiLU(),
                nn.Linear(48, 2 * STATE_DIM),
            )
            for _ in range(ensemble_size)
        )
        # Keep this normalization fixed when additional target data arrives.
        scale = (source.next_states - source.states).std(dim=0, unbiased=False)
        self.register_buffer("delta_scale", scale.clamp_min(0.02))

    def fit(self, data, updates, rng, batch_size=128):
        inputs = torch.cat((data.states, data.actions), dim=-1)
        deltas = (data.next_states - data.states) / self.delta_scale

        for member in self.members:
            optimizer = torch.optim.Adam(member.parameters(), lr=2e-3)
            bootstrap = torch.randint(data.size, (data.size,), generator=rng)
            for _ in range(updates):
                indices = bootstrap[
                    torch.randint(data.size, (batch_size,), generator=rng)
                ]
                mean, log_std = member(inputs[indices]).chunk(2, dim=-1)
                log_std = log_std.clamp(-4.0, 1.0)
                residual = (deltas[indices] - mean) * (-log_std).exp()
                loss = (0.5 * residual.square() + log_std).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

    @torch.no_grad()
    def predict(self, states, actions):
        inputs = torch.cat((states, actions), dim=-1)
        output = torch.stack([member(inputs) for member in self.members])
        delta, log_std = output.chunk(2, dim=-1)
        means = states.unsqueeze(0) + delta * self.delta_scale
        scales = log_std.clamp(-4.0, 1.0).exp() * self.delta_scale
        disagreement = (
            means.var(dim=0, unbiased=False).mean(dim=-1, keepdim=True).sqrt()
        )
        return means, scales, disagreement
