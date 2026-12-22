"""Small regression checks for the transfer equations."""

import unittest

import torch

from wombet.agent import AdaptiveMix, Agent
from wombet.planning import filter_trajectories, generate_prior, plan
from wombet.replay import Batch, mixed_batch
from wombet.task import make_tasks


class FixedDynamics:
    members = (None,)

    def predict(self, states, actions):
        means = states.unsqueeze(0)
        return means, torch.zeros_like(means), actions[..., :1].clamp_min(0)


class WOMBETTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.rng = torch.Generator().manual_seed(3)

    def test_planning_penalizes_disagreement(self):
        def reward(states, actions):
            return actions[..., :1]

        inputs = (FixedDynamics(), torch.zeros(1, 4), reward)
        optimistic = plan(*inputs, self.rng, horizon=1, gamma=0.97, penalty=0)
        self.rng.manual_seed(3)
        robust = plan(*inputs, self.rng, horizon=1, gamma=0.97, penalty=2)
        self.assertGreater(float(optimistic[0, 0]), 0.8)
        self.assertLess(abs(float(robust[0, 0])), 0.1)

    def test_filter_and_target_relabeling(self):
        stats = filter_trajectories(
            torch.tensor([4.0, 8.0, 8.0, 4.0]),
            torch.tensor([0.1, 0.1, 0.8, 0.8]),
            min_return=5,
            max_uncertainty=0.2,
        )
        self.assertEqual(stats.accepted.tolist(), [False, True, False, False])

        source, target = make_tasks()
        prior, stats = generate_prior(
            FixedDynamics(),
            source,
            target,
            self.rng,
            rollouts=4,
            length=3,
            horizon=2,
            gamma=0.97,
            penalty=2.0,
            min_return=-100,
            max_uncertainty=1.0,
        )
        self.assertEqual(prior.size, 12)
        self.assertTrue(bool(stats.accepted.all()))
        torch.testing.assert_close(
            prior.rewards, target.reward(prior.states, prior.actions)
        )
        self.assertFalse(
            torch.allclose(prior.rewards, source.reward(prior.states, prior.actions))
        )

    def test_prior_only_penalty_and_adaptive_mix(self):
        states = torch.zeros(2, 4)
        prior = Batch(
            states,
            torch.zeros(2, 2),
            states,
            torch.ones(2, 1),
            torch.ones(2, 1),
            torch.full((2, 1), 0.25),
        )
        online = prior._replace(uncertainty=torch.zeros(2, 1))
        batch, prior_fraction = mixed_batch(prior, online, 8, 0.75, self.rng)
        self.assertEqual(prior_fraction, 0.75)
        agent = Agent(gamma=0.97, penalty=2.0)
        target = agent.bellman_target(batch, self.rng).flatten()
        # The example marks these transitions terminal to isolate the reward term.
        torch.testing.assert_close(target[:6], torch.full((6,), 0.5))
        torch.testing.assert_close(target[6:], torch.ones(2))

        mixing = AdaptiveMix()
        self.assertEqual(mixing.observe(2), 0.75)
        for _ in range(20):
            mixing.observe(0)
        self.assertEqual(mixing.fraction, 0.10)


if __name__ == "__main__":
    unittest.main()
