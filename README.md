# Double Inverted Pendulum — RL Control with PPO

A **double inverted pendulum on a cart** environment built from scratch with `pymunk` and `pygame`, trained using **Proximal Policy Optimization (PPO)** from `stable-baselines3`. The agent learns to apply horizontal forces to a cart to keep two linked poles balanced upright — a classic benchmark for reinforcement learning and control theory.

---

## Table of Contents
- [Demo](#demo)
- [Environment Design](#environment-design)
- [Reward Function Design](#reward-function-design)
- [How to Run](#how-to-run)
- [Project Structure](#project-structure)
- [FAQ](#faq)

---

## Demo

| Early Training (`agent_initial.gif`) | Fully Trained (`agent_final.gif`) |
|--------------------------------------|-----------------------------------|
| ![Early agent](media/agent_initial.gif) | ![Final agent](media/agent_final.gif) |

Learning curve comparison:

![Reward Comparison](reward_comparison.png)

---

### Environment Design

The environment (`environment.py`) implements the `gym.Env` interface using **pymunk** for 2D rigid-body physics and **pygame** for visualization.

#### Physical System

| Component | Details |
|-----------|---------|
| **Space** | `pymunk.Space` with gravity `(0, −981 cm/s²)` and damping `0.98` |
| **Cart** | Dynamic body, mass = 5 kg, constrained to horizontal track via `GrooveJoint` |
| **Track** | Static segment, ±320 px (≈ 3.2 m), episode ends if cart exits |
| **Pole 1** | Dynamic rod, mass = 1 kg, length = 150 px, connected to cart top via `PivotJoint` |
| **Pole 2** | Dynamic rod, mass = 0.5 kg, length = 120 px, connected to Pole 1 top via `PivotJoint` |
| **Timestep** | `dt = 1/60 s` (60 Hz physics) |

#### Observation Space — `Box(6,)`

| Index | Variable | Description |
|-------|----------|-------------|
| 0 | `cart_x` | Cart horizontal position (px, relative to centre) |
| 1 | `cart_vx` | Cart horizontal velocity (px/s) |
| 2 | `theta1` | Pole 1 angle from vertical (rad, CCW positive) |
| 3 | `omega1` | Pole 1 angular velocity (rad/s) |
| 4 | `theta2` | Pole 2 angle from vertical (rad) |
| 5 | `omega2` | Pole 2 angular velocity (rad/s) |

#### Action Space — `Box(1,)` in `[−1, 1]`

The agent outputs a single continuous value that is scaled to `±500 N` and applied as a horizontal force to the cart.

#### Episode Termination

An episode ends when:
- Either pole's angle exceeds **±70°** from vertical, **or**
- The cart exits the track bounds (±320 px), **or**
- The maximum step limit (1 000 steps) is reached.

---

### Reward Function Design

Both reward functions are available at initialisation: `DoublePendulumEnv(reward_type='baseline')` or `'shaped'`.

#### Baseline Reward

```
R_baseline = cos(θ₁) + cos(θ₂)
```

- **Range:** `[−2, 2]`, maximum `2.0` when both poles are perfectly upright.
- **Rationale:** The cosine of each angle gives a smooth, differentiable signal that peaks at upright (0 rad) and falls off symmetrically. It is sparse — the agent receives near-maximum reward only when genuinely balancing.
- **Limitation:** Provides no guidance about cart position or oscillation speed, which can cause the cart to drift to the edges or develop noisy, high-frequency control.

#### Shaped Reward

```
R_shaped = cos(θ₁) + cos(θ₂)          ← upright bonus (core goal)
         − 0.3 × |cart_x / track_half| ← centre penalty
         − 0.01 × (|ω₁| + |ω₂|)       ← velocity smoothness penalty
         − 0.001 × a²                  ← energy/action penalty
```

| Term | Weight | Rationale |
|------|--------|-----------|
| `cos(θ₁) + cos(θ₂)` | 1.0 | Directly rewards staying upright |
| `−\|cart_x / track_half\|` | 0.3 | Proportional penalty that grows as the cart nears track edges; keeps the agent centred so it has manoeuvring room |
| `−(\|ω₁\| + \|ω₂\|)` | 0.01 | Penalises oscillation even when upright, producing smoother, more stable control |
| `−a²` | 0.001 | L2 regularisation on actions; discourages bang-bang control and leads to energy-efficient policies |

The shaped reward typically leads to **faster convergence** and a **smoother final policy** compared to the baseline. See `reward_comparison.png` for empirical evidence.

---

### How to Run

#### Prerequisites

- **Docker + Docker Compose** (recommended), **or**
- Python 3.10+ with `pip install -r requirements.txt`

#### Option A — Docker (recommended)

```bash
# 1. Build the image
docker-compose build

# 2. Train with shaped reward (default 200 000 steps)
docker-compose run train

# 3. Train baseline reward for comparison
docker-compose run train_baseline

# 4. Generate the reward comparison plot
docker-compose run plot

# 5. Evaluate (requires X11 on Linux, or XQuartz/VcXsrv on Windows/macOS)
docker-compose run evaluate
```

Environment variables can be overridden via `.env` (create from `.env.example`):

```bash
cp .env.example .env
# Edit TIMESTEPS, REWARD_TYPE, etc.
docker-compose run train
```

#### Option B — Local Python

```bash
pip install -r requirements.txt

# Train shaped (200 k steps)
python train.py --timesteps 200000 --reward_type shaped \
                --save_path models/ppo_shaped.zip --log_dir logs/shaped

# Train baseline
python train.py --timesteps 200000 --reward_type baseline \
                --save_path models/ppo_baseline.zip --log_dir logs/baseline

# Plot comparison
python plot_rewards.py --baseline_log logs/baseline --shaped_log logs/shaped

# Evaluate + render
python evaluate.py --model_path models/ppo_shaped.zip --episodes 5

# Save GIF (headless)
python evaluate.py --model_path models/ppo_shaped.zip \
                   --headless --save_gif --gif_path media/agent_final.gif
```

#### Generating the GIFs

```bash
# Early checkpoint (e.g. after 20 000 steps)
python evaluate.py --model_path models/checkpoint_shaped/ppo_20000_steps.zip \
                   --headless --save_gif --gif_path media/agent_initial.gif

# Final model
python evaluate.py --model_path models/ppo_shaped.zip \
                   --headless --save_gif --gif_path media/agent_final.gif
```

---

## Project Structure

```
.
├── environment.py        # DoublePendulumEnv (pymunk + pygame)
├── train.py              # PPO training script
├── evaluate.py           # Evaluation + GIF capture
├── plot_rewards.py       # Reward comparison plot generator
├── requirements.txt      # Python dependencies
├── Dockerfile            # Docker image definition
├── docker-compose.yml    # Docker services
├── .env.example          # Environment variable documentation
├── models/               # Saved PPO model checkpoints
├── logs/                 # Monitor CSV training logs
│   ├── baseline/
│   └── shaped/
├── media/                # GIF demos
│   ├── agent_initial.gif
│   └── agent_final.gif
└── reward_comparison.png # Training curve comparison
```

---

## FAQ

**Q: My agent isn't learning — reward is flat.**  
Check: (1) reward signal is non-trivial (print a few values), (2) observation includes velocities, (3) try tuning `learning_rate` or increasing `n_steps` in `train.py`.

**Q: The pymunk simulation explodes.**  
Reduce `MAX_FORCE` or the physics timestep `DT`. Ensure joints have correct anchor points — a mismatch causes runaway angular velocity.

**Q: How do I run without Docker on Windows?**  
Install requirements locally (`pip install -r requirements.txt`) and run with `pygame` in a normal terminal — the window will open natively.

**Q: Where are the training logs?**  
Under `logs/<reward_type>/`, each parallel environment writes a `*.monitor.csv` that `plot_rewards.py` reads.
