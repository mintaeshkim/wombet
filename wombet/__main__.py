"""Train WOMBET on a small continuous-control task or evaluate a saved policy."""

import argparse
from pathlib import Path

import torch

from .agent import Actor
from .run import Config, evaluate, train
from .task import make_tasks


def main():
    parser = argparse.ArgumentParser(prog="python -m wombet", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="run source-to-target transfer")
    defaults = Config()
    training.add_argument("--output", type=Path, default=Path("runs/demo"))
    training.add_argument("--seed", type=int, default=defaults.seed)
    training.add_argument("--source-steps", type=int, default=defaults.source_steps)
    training.add_argument("--target-steps", type=int, default=defaults.target_steps)
    training.add_argument("--rounds", type=int, default=defaults.rounds)
    training.add_argument("--model-updates", type=int, default=defaults.model_updates)
    training.add_argument(
        "--offline-updates", type=int, default=defaults.offline_updates
    )
    training.add_argument("--rollouts", type=int, default=defaults.rollouts)
    training.add_argument(
        "--penalty",
        type=float,
        default=defaults.penalty,
        help="uncertainty penalty weight",
    )
    training.add_argument(
        "--min-return", type=float, help="minimum discounted source return"
    )
    training.add_argument(
        "--max-uncertainty", type=float, help="maximum mean ensemble disagreement"
    )

    evaluation = commands.add_parser(
        "evaluate", help="run the target task with a saved actor"
    )
    evaluation.add_argument("policy", type=Path)
    evaluation.add_argument("--seed", type=int, default=defaults.seed)
    args = parser.parse_args()
    torch.set_num_threads(1)

    if not 0 <= args.seed <= 2**32 - 1:
        parser.error("--seed must be an integer between 0 and 4294967295")
    if args.command == "evaluate":
        if not args.policy.is_file():
            parser.error(f"policy does not exist: {args.policy}")
        actor = Actor()
        actor.load_state_dict(
            torch.load(args.policy, weights_only=True, map_location="cpu")
        )
        result = evaluate(actor, make_tasks()[1], args.seed + 10_000)
        print(
            f"Mean target return {result.mean_return:.2f} | final distance {result.mean_distance:.3f}"
        )
        return

    options = vars(args).copy()
    options.pop("command")
    output = options.pop("output")
    try:
        config = Config(**options)
    except ValueError as error:
        parser.error(str(error))
    if output.exists():
        parser.error(f"choose a new output directory: {output} already exists")
    train(config, output)


if __name__ == "__main__":
    main()
