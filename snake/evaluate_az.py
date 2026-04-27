"""Evaluate an AlphaZero snake over N games."""

import argparse

import numpy as np
import torch

from .env import SnakeEnv
from .mcts import MCTS
from .network import SnakeAZNet
from .train import pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AZ-Snake")
    parser.add_argument("-c", "--checkpoint", type=str, default="checkpoints_az/best_model.pt")
    parser.add_argument("-n", "--games", type=int, default=20)
    parser.add_argument("--simulations", type=int, default=100)
    args = parser.parse_args()

    device = pick_device()
    network = SnakeAZNet().to(device)
    network.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    network.eval()
    mcts = MCTS(network, num_simulations=args.simulations, device=device)

    scores: list[int] = []
    causes: dict[str, int] = {}
    env = SnakeEnv()

    for g in range(args.games):
        env.reset()
        info: dict = {}
        while not env.done:
            policy = mcts.search(env, temperature=0.0)
            action = int(np.argmax(policy))
            _, _, _, info = env.step(action)
        scores.append(env.score)
        causes[info.get("cause", "?")] = causes.get(info.get("cause", "?"), 0) + 1
        print(f"  game {g+1}/{args.games}: score {env.score} ({info.get('cause')})")

    print(f"\nGames:     {args.games}")
    print(f"Score avg: {np.mean(scores):.2f}  max: {max(scores)}  min: {min(scores)}")
    print(f"Causes:    {causes}")


if __name__ == "__main__":
    main()
