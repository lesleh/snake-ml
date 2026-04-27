"""BFS-based safety check: pick the best action that doesn't trap the snake."""

from collections import deque

from .env import DELTAS, SnakeEnv


def is_safe(env: SnakeEnv, action: int) -> bool:
    """True if action doesn't immediately die AND head can still reach tail after move."""
    # Mirror env.step's reversal handling
    if action ^ 1 == env.direction:
        action = env.direction

    dr, dc = DELTAS[action]
    head_r, head_c = env.snake[-1]
    new_head = (head_r + dr, head_c + dc)

    # Wall
    if new_head[0] < 0 or new_head[0] >= env.rows:
        return False
    if new_head[1] < 0 or new_head[1] >= env.cols:
        return False

    eating = env.food is not None and new_head == env.food

    # Body collision (tail vacates iff not eating)
    if eating:
        if new_head in set(env.snake):
            return False
        new_body_set = set(env.snake) | {new_head}
        new_tail = env.snake[0]
    else:
        body_after_move = set(list(env.snake)[1:])  # excludes tail
        if new_head in body_after_move:
            return False
        new_body_set = body_after_move | {new_head}
        new_tail = env.snake[1]

    # BFS from new_head to new_tail, treating other body cells as walls
    obstacles = new_body_set - {new_head, new_tail}
    visited = {new_head}
    queue: deque = deque([new_head])
    while queue:
        r, c = queue.popleft()
        if (r, c) == new_tail:
            return True
        for ddr, ddc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + ddr, c + ddc
            if (nr, nc) in visited:
                continue
            if nr < 0 or nr >= env.rows or nc < 0 or nc >= env.cols:
                continue
            if (nr, nc) in obstacles:
                continue
            visited.add((nr, nc))
            queue.append((nr, nc))
    return False


def safe_action(env: SnakeEnv, q_values: list[float]) -> int:
    """Pick highest-Q action that's safe; fall back to highest-Q if all unsafe."""
    order = sorted(range(len(q_values)), key=lambda i: -q_values[i])
    for a in order:
        if is_safe(env, a):
            return a
    return order[0]
