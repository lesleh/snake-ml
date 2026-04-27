"""AlphaZero training: alternate self-play and gradient updates."""

import argparse
import random
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim import Adam

from .network import SnakeAZNet
from .selfplay import label_history, play_game
from .train import pick_device

CHECKPOINT_DIR = Path("checkpoints_az")


def train_step(
    network: SnakeAZNet,
    optimizer: Adam,
    batch: list[tuple[np.ndarray, np.ndarray, float]],
    device: torch.device,
) -> tuple[float, float]:
    states = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
    policies = torch.from_numpy(np.stack([b[1] for b in batch])).to(device)
    values = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=device)

    p_logits, v = network(states)
    log_p = F.log_softmax(p_logits, dim=1)
    policy_loss = -(policies * log_p).sum(dim=1).mean()
    value_loss = F.mse_loss(v.squeeze(1), values)
    loss = policy_loss + value_loss

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
    optimizer.step()

    return float(policy_loss.item()), float(value_loss.item())


def main() -> None:
    parser = argparse.ArgumentParser(description="AlphaZero training for Snake")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--games-per-iter", type=int, default=20)
    parser.add_argument("--simulations", type=int, default=50)
    parser.add_argument("--train-steps", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--buffer-size", type=int, default=100_000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--checkpoint", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    CHECKPOINT_DIR.mkdir(exist_ok=True)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = pick_device()
    print(f"Device: {device}")

    network = SnakeAZNet().to(device)
    total_params = sum(p.numel() for p in network.parameters())
    print(f"Network parameters: {total_params:,}")

    if args.checkpoint:
        network.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
        print(f"Loaded checkpoint: {args.checkpoint}")

    optimizer = Adam(network.parameters(), lr=args.lr, weight_decay=1e-4)
    replay: deque = deque(maxlen=args.buffer_size)

    best_avg = -float("inf")

    def handle_interrupt(signum, frame):
        print("\nInterrupted. Saving model...")
        torch.save(network.state_dict(), CHECKPOINT_DIR / "interrupted.pt")
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_interrupt)

    for it in range(1, args.iterations + 1):
        # Self-play
        sp_start = time.time()
        scores: list[int] = []
        steps_list: list[int] = []
        for g in range(args.games_per_iter):
            history, score, steps = play_game(
                network,
                num_simulations=args.simulations,
                device=device,
            )
            replay.extend(label_history(history, score))
            scores.append(score)
            steps_list.append(steps)
        sp_time = time.time() - sp_start

        # Train
        tr_start = time.time()
        if len(replay) >= args.batch_size:
            losses_p = []
            losses_v = []
            for _ in range(args.train_steps):
                batch = random.sample(replay, args.batch_size)
                lp, lv = train_step(network, optimizer, batch, device)
                losses_p.append(lp)
                losses_v.append(lv)
            avg_lp = np.mean(losses_p)
            avg_lv = np.mean(losses_v)
        else:
            avg_lp = float("nan")
            avg_lv = float("nan")
        tr_time = time.time() - tr_start

        avg_score = np.mean(scores)
        max_score = max(scores)
        print(
            f"Iter {it:3d} | "
            f"Score avg: {avg_score:5.2f} max: {max_score:3d} | "
            f"Steps avg: {np.mean(steps_list):5.1f} | "
            f"Replay: {len(replay):6d} | "
            f"P-loss: {avg_lp:.4f} V-loss: {avg_lv:.4f} | "
            f"SP: {sp_time:.0f}s Tr: {tr_time:.0f}s"
        )

        torch.save(network.state_dict(), CHECKPOINT_DIR / "latest.pt")
        if avg_score > best_avg:
            best_avg = avg_score
            torch.save(network.state_dict(), CHECKPOINT_DIR / "best_model.pt")

    print("Training complete.")


if __name__ == "__main__":
    main()
