"""Watch an AlphaZero snake play (with MCTS at inference)."""

import argparse
import os
import time

import numpy as np
import torch

from .env import SnakeEnv
from .mcts import MCTS
from .network import SnakeAZNet
from .train import pick_device
from .watch import render


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch AZ-Snake play with MCTS")
    parser.add_argument("-c", "--checkpoint", type=str, default="checkpoints_az/best_model.pt")
    parser.add_argument("--simulations", type=int, default=100)
    parser.add_argument("--delay", type=float, default=0.05)
    parser.add_argument("--games", type=int, default=1)
    args = parser.parse_args()

    device = pick_device()
    network = SnakeAZNet().to(device)
    network.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
    network.eval()
    mcts = MCTS(network, num_simulations=args.simulations, device=device)

    env = SnakeEnv()
    for _ in range(args.games):
        env.reset()
        info: dict = {}
        while not env.done:
            os.system("clear")
            print(render(env))
            print(f"MCTS sims/move: {args.simulations}")
            policy = mcts.search(env, temperature=0.0)
            action = int(np.argmax(policy))
            _, _, _, info = env.step(action)
            time.sleep(args.delay)
        os.system("clear")
        print(render(env))
        cause = info.get("cause", "?")
        print(f"Game over — {cause}  (length {len(env.snake)}, {env.steps} steps)")
        time.sleep(1.5)


if __name__ == "__main__":
    main()
