# Snake ML

A neural network that plays Snake on a 15×10 grid. Two trainable agents:

1. **DQN** — Dueling Double-DQN with a CNN over an 8-channel grid state. Combined with a BFS safety wrapper at inference, hits a perfect game (length 150) on a meaningful fraction of evals.
2. **AlphaZero** — single-player MCTS + policy/value network. Slower, more compute-hungry, but climbs higher.

Built on PyTorch with MPS (Apple Silicon GPU) support.

## State representation

8 channels × 10 rows × 15 cols:

| Channel | Content |
|---|---|
| 0 | Body cells (excluding head) |
| 1 | Food |
| 2–5 | Head position, one plane per direction (up/down/left/right) |
| 6 | Tail age — 1.0 at tail, decreasing toward head |
| 7 | Time pressure — `steps_since_food / step_limit` |

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## DQN agent

```bash
# Train
train --episodes 25000

# Watch a trained snake play (BFS safety on by default)
watch -c checkpoints/best_model.pt

# Evaluate over N games
evaluate -n 50

# Export to ONNX for the browser
python scripts/export_onnx.py
```

Reward: +5 food, −1 death, −10 timeout, ±0.05 distance shaping, −0.03 living penalty.
Step budget: `100 + 30 × length`.

### BFS safety wrapper

At inference, every action goes through a tail-reachability check (BFS from candidate next-head to tail). If the chosen action would trap the snake, the wrapper falls back to the next-best action by Q-value. Disable with `--no-safe`.

This is a "shielded RL" technique — the network handles direction-finding, BFS handles long-horizon safety. The combination dramatically outperforms either component alone.

## AlphaZero agent

```bash
# Train (long — multiple hours on M4 Pro)
train-az --iterations 50 --games-per-iter 20 --simulations 50 --train-steps 500

# Watch
watch-az --simulations 100

# Evaluate
evaluate-az -n 20 --simulations 100
```

Single-player MCTS with PUCT selection. The same 8-channel state feeds a small ResNet (4 residual blocks, 64 channels) with separate policy (4 logits) and value (tanh scalar) heads. Self-play generates `(state, MCTS visit-count policy, final-score value)` tuples; training minimises cross-entropy on policy plus MSE on value.

## Layout

```
snake/
  env.py         # Snake env + 8-channel encoding
  model.py       # Dueling CNN (DQN)
  network.py     # ResNet with policy + value heads (AlphaZero)
  train.py       # DQN training loop
  train_az.py    # AlphaZero training loop
  mcts.py        # Single-player MCTS
  selfplay.py    # Self-play game generation
  safety.py      # BFS tail-reachability wrapper
  watch.py / watch_az.py
  evaluate.py / evaluate_az.py
scripts/
  export_onnx.py # Export DQN to ONNX for browser inference
web/             # (Planned) Vite + React + TS browser demo
```
