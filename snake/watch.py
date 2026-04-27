"""Watch a trained snake play in the terminal."""

import argparse
import json
import os
import time

import torch

from .env import SnakeEnv
from .model import SnakeCNN
from .safety import safe_action
from .train import pick_device

ACTION_NAMES = {0: "up", 1: "down", 2: "left", 3: "right"}


def render(env: SnakeEnv) -> str:
    head = env.snake[-1]
    body = set(list(env.snake)[:-1])
    lines = []
    border = "+" + "-" * (env.cols * 2) + "+"
    lines.append(border)
    for r in range(env.rows):
        row = "|"
        for c in range(env.cols):
            if (r, c) == head:
                row += "\033[92m██\033[0m"  # green
            elif (r, c) in body:
                row += "\033[32m██\033[0m"  # dark green
            elif env.food is not None and (r, c) == env.food:
                row += "\033[91m██\033[0m"  # red
            else:
                row += "  "
        row += "|"
        lines.append(row)
    lines.append(border)
    lines.append(f"Score: {env.score}  Steps: {env.steps}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch Snake AI play")
    parser.add_argument("-c", "--checkpoint", type=str, default="checkpoints/best_model.pt")
    parser.add_argument("--delay", type=float, default=0.08)
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--log", type=str, default=None, help="Write JSONL log of moves to this path")
    parser.add_argument("--no-safe", action="store_true", help="Disable BFS safety wrapper")
    args = parser.parse_args()

    device = pick_device()
    model = SnakeCNN().to(device)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location=device, weights_only=True)
    )
    model.eval()

    log_file = open(args.log, "w") if args.log else None

    env = SnakeEnv()
    try:
        for game_idx in range(args.games):
            state = env.reset()
            step_idx = 0
            info: dict = {}
            while not env.done:
                os.system("clear")
                print(render(env))
                with torch.no_grad():
                    s = torch.from_numpy(state).unsqueeze(0).to(device)
                    q = model(s).squeeze(0).cpu().tolist()
                if args.no_safe:
                    action = int(max(range(len(q)), key=lambda i: q[i]))
                else:
                    action = safe_action(env, q)
                head_before = env.snake[-1]
                direction_before = ACTION_NAMES[env.direction]
                body_before = [list(p) for p in env.snake]
                food_before = list(env.food) if env.food is not None else None
                next_state, reward, done, info = env.step(action)

                if log_file:
                    log_file.write(json.dumps({
                        "game": game_idx,
                        "step": step_idx,
                        "head": list(head_before),
                        "direction_before": direction_before,
                        "length": len(body_before),
                        "body": body_before,
                        "food": food_before,
                        "q": {ACTION_NAMES[i]: round(qv, 4) for i, qv in enumerate(q)},
                        "action": ACTION_NAMES[action],
                        "reward": round(reward, 4),
                        "done": done,
                        "cause": info.get("cause"),
                    }) + "\n")
                    log_file.flush()

                state = next_state
                step_idx += 1
                time.sleep(args.delay)
            os.system("clear")
            print(render(env))
            cause = info.get("cause", "?")
            print(f"Game over — {cause}  (length {len(env.snake)}, {env.steps} steps)")
            time.sleep(1.5)
    finally:
        if log_file:
            log_file.close()
            print(f"Wrote log to {args.log}")


if __name__ == "__main__":
    main()
