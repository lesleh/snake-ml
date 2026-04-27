"""DQN training loop for Snake."""

import argparse
import copy
import random
import signal
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
from torch.optim import Adam

from .env import NUM_ACTIONS, SnakeEnv
from .model import SnakeCNN
from .safety import is_safe, safe_action

CHECKPOINT_DIR = Path("checkpoints")


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train(model, env, num_episodes, device, start_epsilon=1.0, use_safety=False):
    optimizer = Adam(model.parameters(), lr=3e-4)
    target_model = copy.deepcopy(model)
    target_model.eval()
    target_update_freq = 500  # steps

    replay_buffer: deque = deque(maxlen=100_000)
    batch_size = 256
    gamma = 0.99
    epsilon = start_epsilon
    epsilon_decay = 0.9995
    epsilon_min = 0.01
    min_replay = 2_000

    best_score = 0
    recent_scores: deque = deque(maxlen=100)
    recent_rewards: deque = deque(maxlen=100)
    recent_causes: deque = deque(maxlen=100)
    global_step = 0
    batch_start = time.time()

    for episode in range(1, num_episodes + 1):
        state = env.reset()
        total_reward = 0.0
        last_info: dict = {}

        while not env.done:
            if random.random() < epsilon:
                if use_safety:
                    # Random among safe actions; fall back to any action if all unsafe
                    safe = [a for a in range(NUM_ACTIONS) if is_safe(env, a)]
                    action = random.choice(safe) if safe else random.randrange(NUM_ACTIONS)
                else:
                    action = random.randrange(NUM_ACTIONS)
            else:
                with torch.no_grad():
                    s = torch.from_numpy(state).unsqueeze(0).to(device)
                    q = model(s).squeeze(0).cpu().tolist()
                if use_safety:
                    action = safe_action(env, q)
                else:
                    action = int(max(range(len(q)), key=lambda i: q[i]))

            next_state, reward, done, last_info = env.step(action)
            replay_buffer.append((state, action, reward, next_state, done))
            state = next_state
            total_reward += reward
            global_step += 1

            if len(replay_buffer) >= min_replay:
                batch = random.sample(replay_buffer, batch_size)
                states = torch.from_numpy(np.stack([b[0] for b in batch])).to(device)
                actions = torch.tensor([b[1] for b in batch], dtype=torch.long, device=device)
                rewards = torch.tensor([b[2] for b in batch], dtype=torch.float32, device=device)
                next_states = torch.from_numpy(np.stack([b[3] for b in batch])).to(device)
                dones = torch.tensor([b[4] for b in batch], dtype=torch.float32, device=device)

                q = model(states).gather(1, actions.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    # Double DQN: online net picks the action, target net evaluates it
                    next_actions = model(next_states).argmax(dim=1, keepdim=True)
                    next_q = target_model(next_states).gather(1, next_actions).squeeze(1)
                    target = rewards + gamma * next_q * (1.0 - dones)
                loss = torch.nn.functional.smooth_l1_loss(q, target)

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()

                if global_step % target_update_freq == 0:
                    target_model.load_state_dict(model.state_dict())

        recent_scores.append(env.score)
        recent_rewards.append(total_reward)
        recent_causes.append(last_info.get("cause", "?"))
        epsilon = max(epsilon_min, epsilon * epsilon_decay)

        if env.score > best_score:
            best_score = env.score
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best_model.pt")

        if episode % 50 == 0:
            elapsed = time.time() - batch_start
            n = len(recent_causes) or 1
            wall = sum(1 for c in recent_causes if c == "wall")
            self_c = sum(1 for c in recent_causes if c == "self")
            timeout = sum(1 for c in recent_causes if c == "timeout")
            print(
                f"Ep {episode:5d} | "
                f"Score: {np.mean(recent_scores):5.2f} | "
                f"Reward: {np.mean(recent_rewards):6.2f} | "
                f"Best: {best_score:3d} | "
                f"Eps: {epsilon:.3f} | "
                f"W/S/T: {100*wall//n:>2d}/{100*self_c//n:>2d}/{100*timeout//n:>2d}% | "
                f"Time: {elapsed:.0f}s"
            )
            batch_start = time.time()
            torch.save(model.state_dict(), CHECKPOINT_DIR / "latest.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Snake agent with DQN")
    parser.add_argument("--episodes", type=int, default=10_000)
    parser.add_argument("--checkpoint", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--epsilon", type=float, default=1.0, help="Starting epsilon")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--safe-train", action="store_true", help="Use BFS during training rollouts (slow)")
    args = parser.parse_args()

    CHECKPOINT_DIR.mkdir(exist_ok=True)

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

    device = pick_device()
    print(f"Device: {device}")

    model = SnakeCNN().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Network parameters: {total_params:,}")

    if args.checkpoint:
        model.load_state_dict(
            torch.load(args.checkpoint, map_location=device, weights_only=True)
        )
        print(f"Loaded checkpoint: {args.checkpoint}")

    env = SnakeEnv()

    def handle_interrupt(signum, frame):
        print("\nInterrupted! Saving model...")
        torch.save(model.state_dict(), CHECKPOINT_DIR / "interrupted.pt")
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_interrupt)

    train(model, env, args.episodes, device, start_epsilon=args.epsilon, use_safety=args.safe_train)
    torch.save(model.state_dict(), CHECKPOINT_DIR / "final.pt")
    print(f"Training complete. Model saved to {CHECKPOINT_DIR / 'final.pt'}")


if __name__ == "__main__":
    main()
