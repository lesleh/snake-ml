"""Snake environment on a 15-wide × 10-tall grid."""

from __future__ import annotations

import random
from collections import deque
from dataclasses import dataclass, field

import numpy as np

COLS = 15
ROWS = 10

# Absolute actions. Encoded so (action ^ 1) is the reverse of action.
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
DELTAS = {
    UP: (-1, 0),
    DOWN: (1, 0),
    LEFT: (0, -1),
    RIGHT: (0, 1),
}
NUM_ACTIONS = 4

# Channels: body, food, head_up, head_down, head_left, head_right, tail_age, time_pressure
NUM_CHANNELS = 8


@dataclass
class SnakeEnv:
    rows: int = ROWS
    cols: int = COLS
    rng: random.Random = field(default_factory=random.Random)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = random.Random(seed)
        mid_r, mid_c = self.rows // 2, self.cols // 2
        self.snake: deque[tuple[int, int]] = deque([
            (mid_r, mid_c - 1),
            (mid_r, mid_c),
            (mid_r, mid_c + 1),
        ])  # tail → head
        self.direction = RIGHT
        self.done = False
        self.steps = 0
        self.steps_since_food = 0
        self._place_food()
        return self.encode()

    def _place_food(self) -> None:
        empty = [
            (r, c)
            for r in range(self.rows)
            for c in range(self.cols)
            if (r, c) not in self.snake
        ]
        if not empty:
            self.food = None  # full board, win
            return
        self.food = self.rng.choice(empty)

    def _step_limit(self) -> int:
        return 100 + 30 * len(self.snake)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        if self.done:
            raise RuntimeError("step() called on terminal state; call reset()")

        # Reject 180° reversals — treat as continuing current direction
        if action ^ 1 == self.direction:
            action = self.direction
        self.direction = action

        dr, dc = DELTAS[action]
        head_r, head_c = self.snake[-1]
        new_head = (head_r + dr, head_c + dc)

        # Distance shaping (pre-move vs post-move Manhattan to food)
        if self.food is not None:
            old_d = abs(head_r - self.food[0]) + abs(head_c - self.food[1])
            new_d = abs(new_head[0] - self.food[0]) + abs(new_head[1] - self.food[1])
            shaping = 0.05 * (old_d - new_d)
        else:
            shaping = 0.0

        # Wall collision
        nr, nc = new_head
        if nr < 0 or nr >= self.rows or nc < 0 or nc >= self.cols:
            self.done = True
            return self.encode(), -1.0, True, {"cause": "wall"}

        # Self collision (allow moving into current tail square since tail will leave)
        body_after_move = set(list(self.snake)[1:])
        if new_head in body_after_move:
            self.done = True
            return self.encode(), -1.0, True, {"cause": "self"}

        ate = self.food is not None and new_head == self.food
        self.snake.append(new_head)
        if not ate:
            self.snake.popleft()

        reward = shaping - 0.03  # living penalty to discourage orbiting
        info: dict = {}
        if ate:
            reward += 5.0
            self.steps_since_food = 0
            self._place_food()
            info["ate"] = True
            if self.food is None:
                self.done = True
                info["cause"] = "win"
        else:
            self.steps_since_food += 1

        self.steps += 1
        if self.steps_since_food >= self._step_limit():
            self.done = True
            reward -= 10.0
            info["cause"] = "timeout"

        return self.encode(), reward, self.done, info

    def encode(self) -> np.ndarray:
        """8-channel state: body, food, head_up/down/left/right, tail_age, time_pressure."""
        state = np.zeros((NUM_CHANNELS, self.rows, self.cols), dtype=np.float32)
        body_iter = list(self.snake)
        body_segments = body_iter[:-1]  # tail at index 0, head-adjacent at index -1
        body_len = len(body_segments)
        # Body (excluding head) + tail-age (1.0 at tail, decreasing toward head)
        for i, (r, c) in enumerate(body_segments):
            state[0, r, c] = 1.0
            state[6, r, c] = (body_len - i) / body_len
        # Food
        if self.food is not None:
            state[1, self.food[0], self.food[1]] = 1.0
        # Head direction plane
        hr, hc = body_iter[-1]
        state[2 + self.direction, hr, hc] = 1.0
        # Time pressure: uniform plane, 0 fresh after eating, → 1 at timeout
        state[7, :, :] = min(self.steps_since_food / self._step_limit(), 1.0)
        return state

    @property
    def score(self) -> int:
        return len(self.snake) - 3

    def copy(self) -> "SnakeEnv":
        """Deep-copy current state for tree search (rng is forked)."""
        new = SnakeEnv(rows=self.rows, cols=self.cols, rng=random.Random())
        new.rng.setstate(self.rng.getstate())
        new.snake = deque(self.snake)
        new.direction = self.direction
        new.food = self.food
        new.done = self.done
        new.steps = self.steps
        new.steps_since_food = self.steps_since_food
        return new
