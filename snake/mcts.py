"""Single-player MCTS with PUCT selection for Snake."""

import math

import numpy as np
import torch

from .env import NUM_ACTIONS, SnakeEnv
from .network import SnakeAZNet


class MCTSNode:
    __slots__ = (
        "env", "parent", "action", "prior",
        "children", "visit_count", "value_sum", "is_terminal", "terminal_value",
    )

    def __init__(
        self,
        env: SnakeEnv,
        parent: "MCTSNode | None" = None,
        action: int | None = None,
        prior: float = 0.0,
    ) -> None:
        self.env = env
        self.parent = parent
        self.action = action
        self.prior = prior
        self.children: list[MCTSNode] = []
        self.visit_count = 0
        self.value_sum = 0.0
        self.is_terminal = env.done
        self.terminal_value = 0.0  # set on terminal nodes during expand

    @property
    def q_value(self) -> float:
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def is_expanded(self) -> bool:
        return len(self.children) > 0

    def select_child(self, c_puct: float) -> "MCTSNode":
        total_visits = sum(c.visit_count for c in self.children)
        sqrt_total = math.sqrt(total_visits + 1)

        best_score = -float("inf")
        best_child = self.children[0]
        for child in self.children:
            # Single-player: no sign flip — child q is from same agent's perspective
            q = child.q_value
            u = c_puct * child.prior * sqrt_total / (1 + child.visit_count)
            score = q + u
            if score > best_score:
                best_score = score
                best_child = child
        return best_child

    def expand(self, policy: np.ndarray) -> None:
        """Create one child per action; child env = current env after step(action)."""
        for a in range(NUM_ACTIONS):
            child_env = self.env.copy()
            child_env.step(a)
            self.children.append(
                MCTSNode(child_env, parent=self, action=a, prior=float(policy[a]))
            )

    def backpropagate(self, value: float) -> None:
        node: MCTSNode | None = self
        while node is not None:
            node.visit_count += 1
            node.value_sum += value
            node = node.parent


class MCTS:
    def __init__(
        self,
        network: SnakeAZNet,
        num_simulations: int = 50,
        c_puct: float = 1.5,
        device: torch.device | None = None,
    ) -> None:
        self.network = network
        self.num_simulations = num_simulations
        self.c_puct = c_puct
        self.device = device or torch.device("cpu")

    def _evaluate(self, env: SnakeEnv) -> tuple[np.ndarray, float]:
        encoded = torch.from_numpy(env.encode()).to(self.device)
        policy, value = self.network.predict(encoded)
        return policy.cpu().numpy(), value

    def _terminal_value(self, env: SnakeEnv) -> float:
        """Map a terminal score to a value in [-1, 1]."""
        # Score 0 → -1, score 25 → 0, score 50+ → 1
        return float(np.clip(env.score / 25.0 - 1.0, -1.0, 1.0))

    def search(self, env: SnakeEnv, temperature: float = 1.0) -> np.ndarray:
        """Run MCTS, return visit-count policy over actions."""
        root = MCTSNode(env.copy())

        if root.is_terminal:
            visits = np.zeros(NUM_ACTIONS, dtype=np.float32)
            visits[0] = 1.0
            return visits

        # Expand root
        policy, _ = self._evaluate(root.env)
        root.expand(policy)

        for _ in range(self.num_simulations):
            node = root
            # Selection
            while node.is_expanded() and not node.is_terminal:
                node = node.select_child(self.c_puct)

            if node.is_terminal:
                value = self._terminal_value(node.env)
            else:
                policy, value = self._evaluate(node.env)
                node.expand(policy)
            node.backpropagate(value)

        visits = np.zeros(NUM_ACTIONS, dtype=np.float32)
        for child in root.children:
            visits[child.action] = child.visit_count

        if temperature == 0:
            best = int(np.argmax(visits))
            probs = np.zeros(NUM_ACTIONS, dtype=np.float32)
            probs[best] = 1.0
            return probs

        visits_temp = visits ** (1.0 / temperature)
        total = visits_temp.sum()
        if total > 0:
            return visits_temp / total
        return np.ones(NUM_ACTIONS, dtype=np.float32) / NUM_ACTIONS
