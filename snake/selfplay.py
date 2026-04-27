"""Self-play loop for AlphaZero training."""

import numpy as np
import torch

from .env import SnakeEnv
from .mcts import MCTS
from .network import SnakeAZNet


def play_game(
    network: SnakeAZNet,
    num_simulations: int = 50,
    temperature_threshold: int = 30,
    device: torch.device | None = None,
    c_puct: float = 1.5,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], int, int]:
    """Play one self-play game.

    Returns: (history of (state, mcts_policy), final_score, steps)
    """
    env = SnakeEnv()
    env.reset()
    mcts = MCTS(network, num_simulations=num_simulations, c_puct=c_puct, device=device)
    history: list[tuple[np.ndarray, np.ndarray]] = []
    move_num = 0

    while not env.done:
        temperature = 1.0 if move_num < temperature_threshold else 0.3
        policy = mcts.search(env, temperature=temperature)

        history.append((env.encode().copy(), policy.copy()))

        # Sample action from policy (or argmax if temperature is very low)
        if temperature < 0.05:
            action = int(np.argmax(policy))
        else:
            action = int(np.random.choice(len(policy), p=policy))

        env.step(action)
        move_num += 1

    return history, env.score, env.steps


def score_to_value(score: int) -> float:
    return float(np.clip(score / 25.0 - 1.0, -1.0, 1.0))


def label_history(
    history: list[tuple[np.ndarray, np.ndarray]],
    final_score: int,
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Assign each visited state the same final value (single-outcome game)."""
    value = score_to_value(final_score)
    return [(s, p, value) for (s, p) in history]
