"""Evaluate a trained snake over N games."""

import argparse

import numpy as np
import torch

from .env import SnakeEnv
from .model import SnakeCNN
from .safety import safe_action
from .train import pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Snake AI")
    parser.add_argument("-c", "--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("-n", "--games", type=int, default=100)
    parser.add_argument("--no-safe", action="store_true", help="Disable BFS safety wrapper")
    args = parser.parse_args()

    device = pick_device()
    model = SnakeCNN().to(device)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location=device, weights_only=True)
    )
    model.eval()

    env = SnakeEnv()
    scores = []
    steps = []
    causes: dict[str, int] = {}

    for _ in range(args.games):
        state = env.reset()
        info: dict = {}
        while not env.done:
            with torch.no_grad():
                s = torch.from_numpy(state).unsqueeze(0).to(device)
                q = model(s).squeeze(0).cpu().tolist()
            if args.no_safe:
                action = int(max(range(len(q)), key=lambda i: q[i]))
            else:
                action = safe_action(env, q)
            state, _, _, info = env.step(action)
        scores.append(env.score)
        steps.append(env.steps)
        causes[info.get("cause", "?")] = causes.get(info.get("cause", "?"), 0) + 1

    print(f"Games:     {args.games}")
    print(f"Score avg: {np.mean(scores):.2f}  max: {max(scores)}  min: {min(scores)}")
    print(f"Steps avg: {np.mean(steps):.1f}")
    print(f"Causes:    {causes}")


if __name__ == "__main__":
    main()
