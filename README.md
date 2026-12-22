# WOMBET

Official implementation of **World Model-Based Experience Transfer for Robust and Sample-efficient Reinforcement Learning** by Mintae Kim and Koushil Sreenath (L4DC 2026). [Paper](https://proceedings.mlr.press/v331/kim26a.html) · [arXiv](https://arxiv.org/abs/2604.08958v3)

![WOMBET workflow showing model-based prior generation, adaptive target replay, and observed target data feeding back into the world model](media/wombet-workflow.png)

The CPU demo transfers experience between two 2D point-mass tasks with shared dynamics and different starts and goals.

## Run the demo

Use Python 3.11 and run these commands from the repository root.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m wombet train --output runs/demo
python -m wombet evaluate runs/demo/policy.pt
```

Training writes the policy, evaluation metrics, per-trajectory filter decisions, and `demo.png` to `runs/demo/`. Use `python -m wombet train --help` to change the seed or training budget. [See the demo results for seed 7.](media/demo.png)

## How it works

1. Fit an ensemble of probabilistic dynamics models to observed source transitions. Ensemble disagreement estimates prediction uncertainty.
2. Use cross-entropy model predictive control to choose actions by maximizing predicted source reward minus an uncertainty penalty.
3. Keep synthetic rollouts that meet **both** the return and uncertainty thresholds. Recompute the reward for every accepted transition using the target task.
4. Warm-start the demo actor by fitting the accepted actions. During fine-tuning, the actor maximizes the lower of two LayerNorm critics. The Bellman target penalizes uncertainty on prior samples, and a moving average of recent target TD error adjusts the prior sampling fraction.
5. Refit the world model with the observed target transitions and regenerate the prior between rounds.

By default, the filter accepts returns at or above the 40th percentile and disagreement at or below the 60th percentile of that round's candidates. Use `--min-return` and `--max-uncertainty` for absolute thresholds.

## Code

- Ensemble fitting and uncertainty in [`world_model.py`](wombet/world_model.py)
- Planning, filtering, and relabeling in [`planning.py`](wombet/planning.py)
- Actor-critic updates and the replay schedule in [`agent.py`](wombet/agent.py)
- The source-to-target training loop in [`run.py`](wombet/run.py)

## Citation

```bibtex
@inproceedings{kim2026wombet,
  title     = {WOMBET: World Model-Based Experience Transfer for Robust and Sample-efficient Reinforcement Learning},
  author    = {Kim, Mintae and Sreenath, Koushil},
  booktitle = {Proceedings of the 8th Annual Learning for Dynamics and Control Conference},
  series    = {Proceedings of Machine Learning Research},
  volume    = {331},
  pages     = {1121--1133},
  year      = {2026},
  url       = {https://proceedings.mlr.press/v331/kim26a.html}
}
```
