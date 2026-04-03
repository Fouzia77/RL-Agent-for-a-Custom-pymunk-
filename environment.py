"""
Double Inverted Pendulum Environment
=====================================
A custom OpenAI Gym-compatible RL environment simulating a double inverted
pendulum on a cart, built with pymunk (2D rigid-body physics) and pygame
(visualization).

Observation space (6,):
    [cart_x, cart_vx, pole1_angle, pole1_omega, pole2_angle, pole2_omega]

Action space (1,) in [-1, 1]:
    Scaled to ±500 N force applied to the cart.

Reward types:
    'baseline' : cos(theta1) + cos(theta2)
    'shaped'   : baseline + center + velocity + action penalties
"""

import math
import os

import gymnasium as gym
import numpy as np
import pygame
import pymunk
import pymunk.pygame_util
from gymnasium import spaces

# ---------------------------------------------------------------------------
# Physical constants (pixels ≈ cm for this simulation)
# ---------------------------------------------------------------------------
SCREEN_W = 800
SCREEN_H = 600
CART_Y = SCREEN_H // 2          # vertical position of the track (px)
TRACK_HALF = 320                 # half-length of the usable track (px)
GRAVITY = 981                    # cm/s²  (≈ 9.81 m/s² scaled)

CART_MASS = 5.0
CART_W, CART_H = 80, 30

POLE1_MASS = 1.0
POLE1_LEN = 150                  # length in px (≈ 1.5 m)
POLE1_THICK = 8

POLE2_MASS = 0.5
POLE2_LEN = 120
POLE2_THICK = 6

MAX_FORCE = 500.0                # N — maximum force on the cart
DT = 1.0 / 60.0                  # physics timestep (s)
MAX_ANGLE_DEGREES = 70           # episode termination threshold

# Colours (RGB)
BG_COLOR      = (30, 30, 46)
TRACK_COLOR   = (137, 180, 250)
CART_COLOR    = (166, 227, 161)
POLE1_COLOR   = (250, 179, 135)
POLE2_COLOR   = (243, 139, 168)
JOINT_COLOR   = (203, 166, 247)
TEXT_COLOR    = (205, 214, 244)


# ---------------------------------------------------------------------------
# Helper: compute moment of inertia for a thin rod about one end
# ---------------------------------------------------------------------------
def _rod_moment(mass: float, length: float) -> float:
    return (1.0 / 3.0) * mass * length ** 2


class DoublePendulumEnv(gym.Env):
    """Double Inverted Pendulum on a Cart — custom pymunk/pygame environment."""

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}

    def __init__(self, reward_type: str = "shaped", render_mode: str = "human"):
        super().__init__()

        if reward_type not in ("baseline", "shaped"):
            raise ValueError(f"Unknown reward_type '{reward_type}'. Choose 'baseline' or 'shaped'.")

        self.reward_type = reward_type
        self.render_mode = render_mode

        # ------------------------------------------------------------------
        # Gymnasium spaces
        # ------------------------------------------------------------------
        obs_high = np.array([
            TRACK_HALF,          # cart x
            np.inf,              # cart vx
            np.pi,               # pole1 angle
            np.inf,              # pole1 omega
            np.pi,               # pole2 angle
            np.inf,              # pole2 omega
        ], dtype=np.float32)

        self.observation_space = spaces.Box(
            low=-obs_high, high=obs_high, dtype=np.float32
        )

        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            dtype=np.float32,
        )

        # ------------------------------------------------------------------
        # Internal state (populated by reset)
        # ------------------------------------------------------------------
        self.space: pymunk.Space = None
        self.cart_body: pymunk.Body = None
        self.pole1_body: pymunk.Body = None
        self.pole2_body: pymunk.Body = None
        self._last_action: float = 0.0
        self._step_count: int = 0
        self._max_steps: int = 1000

        # ------------------------------------------------------------------
        # Pygame (lazy init)
        # ------------------------------------------------------------------
        self._pygame_init = False
        self._screen = None
        self._clock = None
        self._font = None
        self._draw_options = None

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------
    def _init_pygame(self):
        if self._pygame_init:
            return
        pygame.init()
        if self.render_mode == "human":
            self._screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
            pygame.display.set_caption("Double Inverted Pendulum")
        else:
            self._screen = pygame.Surface((SCREEN_W, SCREEN_H))
        self._clock = pygame.time.Clock()
        try:
            self._font = pygame.font.SysFont("monospace", 16)
        except Exception:
            self._font = pygame.font.Font(None, 20)
        self._pygame_init = True

    def _build_space(self):
        """Create and populate the pymunk Space."""
        self.space = pymunk.Space()
        self.space.gravity = (0, -GRAVITY)
        self.space.damping = 0.98          # slight damping for stability

        # --- Ground / Track ---
        static_body = self.space.static_body
        track_y_phys = 0.0                 # track is at y=0 in pymunk coords
        track = pymunk.Segment(
            static_body,
            (-TRACK_HALF, track_y_phys),
            (TRACK_HALF,  track_y_phys),
            2,
        )
        track.friction = 0.0
        track.elasticity = 0.0
        self.space.add(track)

        # --- Cart ---
        cart_moment = pymunk.moment_for_box(CART_MASS, (CART_W, CART_H))
        self.cart_body = pymunk.Body(CART_MASS, cart_moment)
        self.cart_body.position = (0.0, track_y_phys + CART_H / 2)

        cart_shape = pymunk.Poly.create_box(self.cart_body, (CART_W, CART_H))
        cart_shape.friction = 0.0
        cart_shape.elasticity = 0.0
        cart_shape.filter = pymunk.ShapeFilter(group=1)
        self.space.add(self.cart_body, cart_shape)

        # Constrain cart to horizontal track (groove joint)
        groove = pymunk.GrooveJoint(
            static_body,
            self.cart_body,
            (-TRACK_HALF, self.cart_body.position.y),
            (TRACK_HALF,  self.cart_body.position.y),
            (0, 0),
        )
        self.space.add(groove)

        # --- Pole 1 ---
        pole1_moment = _rod_moment(POLE1_MASS, POLE1_LEN)
        self.pole1_body = pymunk.Body(POLE1_MASS, pole1_moment)
        # Start nearly upright with a tiny perturbation for stability
        self.pole1_body.position = (
            self.cart_body.position.x,
            self.cart_body.position.y + CART_H / 2 + POLE1_LEN / 2,
        )
        self.pole1_body.angle = 0.0

        pole1_shape = pymunk.Segment(
            self.pole1_body,
            (0, -POLE1_LEN / 2),
            (0,  POLE1_LEN / 2),
            POLE1_THICK / 2,
        )
        pole1_shape.filter = pymunk.ShapeFilter(group=1)
        self.space.add(self.pole1_body, pole1_shape)

        # Pivot joint: cart top <-> pole1 bottom
        cart_top = self.cart_body.position + (0, CART_H / 2)
        pivot1 = pymunk.PivotJoint(
            self.cart_body,
            self.pole1_body,
            cart_top,
        )
        pivot1.error_bias = 0.0
        self.space.add(pivot1)

        # --- Pole 2 ---
        pole2_moment = _rod_moment(POLE2_MASS, POLE2_LEN)
        self.pole2_body = pymunk.Body(POLE2_MASS, pole2_moment)
        self.pole2_body.position = (
            self.pole1_body.position.x,
            self.pole1_body.position.y + POLE1_LEN / 2 + POLE2_LEN / 2,
        )
        self.pole2_body.angle = 0.0

        pole2_shape = pymunk.Segment(
            self.pole2_body,
            (0, -POLE2_LEN / 2),
            (0,  POLE2_LEN / 2),
            POLE2_THICK / 2,
        )
        pole2_shape.filter = pymunk.ShapeFilter(group=1)
        self.space.add(self.pole2_body, pole2_shape)

        # Pivot joint: pole1 top <-> pole2 bottom
        pole1_top_world = self.pole1_body.position + (0, POLE1_LEN / 2)
        pivot2 = pymunk.PivotJoint(
            self.pole1_body,
            self.pole2_body,
            pole1_top_world,
        )
        pivot2.error_bias = 0.0
        self.space.add(pivot2)

    def _get_obs(self) -> np.ndarray:
        """Return the 6-element observation vector."""
        cart_x  = float(self.cart_body.position.x)
        cart_vx = float(self.cart_body.velocity.x)

        # pymunk angle: CCW positive; we want 0 = upright
        # Pole1 angle relative to vertical
        theta1 = float(self.pole1_body.angle)
        omega1 = float(self.pole1_body.angular_velocity)

        # Pole2 angle relative to vertical (absolute world angle)
        theta2 = float(self.pole2_body.angle)
        omega2 = float(self.pole2_body.angular_velocity)

        # Normalise angles to [-π, π]
        theta1 = (theta1 + math.pi) % (2 * math.pi) - math.pi
        theta2 = (theta2 + math.pi) % (2 * math.pi) - math.pi

        return np.array(
            [cart_x, cart_vx, theta1, omega1, theta2, omega2],
            dtype=np.float32,
        )

    def _compute_reward(self, obs: np.ndarray, action: float) -> float:
        cart_x, _, theta1, omega1, theta2, omega2 = obs

        upright = math.cos(theta1) + math.cos(theta2)   # in [−2, 2], max at 0

        if self.reward_type == "baseline":
            return float(upright)

        # --- Shaped reward ---
        # 1. Upright bonus (core goal)
        r_upright = upright

        # 2. Centre penalty — discourage the cart from drifting to track edges
        r_center = -abs(cart_x) / TRACK_HALF * 0.3

        # 3. Angular velocity penalty — encourage smooth, stable control
        r_vel = -(abs(omega1) + abs(omega2)) * 0.01

        # 4. Action (energy) penalty — discourage excessive force
        r_action = -(action ** 2) * 0.001

        return float(r_upright + r_center + r_vel + r_action)

    def _is_done(self, obs: np.ndarray) -> bool:
        cart_x, _, theta1, _, theta2, _ = obs
        max_angle = math.radians(MAX_ANGLE_DEGREES)
        if abs(cart_x) >= TRACK_HALF:
            return True
        if abs(theta1) > max_angle or abs(theta2) > max_angle:
            return True
        return False

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        # Clear old space safely
        if self.space is not None:
            del self.space

        self._build_space()
        self._step_count = 0
        self._last_action = 0.0

        # Small random perturbation so we don't always start from exact upright
        if seed is not None:
            rng = np.random.default_rng(seed)
        else:
            rng = np.random.default_rng()

        self.pole1_body.angle = rng.uniform(-0.05, 0.05)
        self.pole2_body.angle = rng.uniform(-0.05, 0.05)

        # Warm-up: advance 1 step to let joints settle
        self.space.step(DT)

        obs = self._get_obs()
        info: dict = {}
        return obs, info

    def step(self, action: np.ndarray):
        action_val = float(np.clip(action[0], -1.0, 1.0))
        self._last_action = action_val

        # Apply force to cart
        force = action_val * MAX_FORCE
        self.cart_body.apply_force_at_local_point((force, 0), (0, 0))

        # Advance physics
        self.space.step(DT)

        obs = self._get_obs()
        reward = self._compute_reward(obs, action_val)
        terminated = self._is_done(obs)
        truncated = self._step_count >= self._max_steps
        self._step_count += 1

        info = {
            "cart_x": obs[0],
            "theta1_deg": math.degrees(obs[2]),
            "theta2_deg": math.degrees(obs[4]),
            "step": self._step_count,
        }

        return obs, reward, terminated, truncated, info

    def render(self):
        self._init_pygame()

        # Handle pygame quit event
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return None

        self._screen.fill(BG_COLOR)

        # --- Draw track ---
        cx, cy = SCREEN_W // 2, CART_Y
        pygame.draw.line(
            self._screen, TRACK_COLOR,
            (cx - TRACK_HALF, cy),
            (cx + TRACK_HALF, cy),
            3,
        )
        # Track end stops
        for sx in (cx - TRACK_HALF, cx + TRACK_HALF):
            pygame.draw.line(self._screen, TRACK_COLOR, (sx, cy - 15), (sx, cy + 15), 3)

        # --- Pymunk → screen coordinate transform ---
        # pymunk: x right, y up; pygame: x right, y down
        def to_screen(px, py):
            return int(cx + px), int(cy - py)

        # --- Draw cart ---
        cart_px, cart_py = self.cart_body.position
        cart_rect = pygame.Rect(
            int(cx + cart_px - CART_W // 2),
            int(cy - cart_py - CART_H // 2),
            CART_W,
            CART_H,
        )
        pygame.draw.rect(self._screen, CART_COLOR, cart_rect, border_radius=6)

        # --- Draw pole 1 ---
        p1x, p1y = self.pole1_body.position
        angle1 = self.pole1_body.angle
        p1_bot = to_screen(
            p1x - math.sin(angle1) * POLE1_LEN / 2,
            p1y - math.cos(angle1) * POLE1_LEN / 2,
        )
        p1_top = to_screen(
            p1x + math.sin(angle1) * POLE1_LEN / 2,
            p1y + math.cos(angle1) * POLE1_LEN / 2,
        )
        pygame.draw.line(self._screen, POLE1_COLOR, p1_bot, p1_top, POLE1_THICK)

        # --- Draw pole 2 ---
        p2x, p2y = self.pole2_body.position
        angle2 = self.pole2_body.angle
        p2_bot = to_screen(
            p2x - math.sin(angle2) * POLE2_LEN / 2,
            p2y - math.cos(angle2) * POLE2_LEN / 2,
        )
        p2_top = to_screen(
            p2x + math.sin(angle2) * POLE2_LEN / 2,
            p2y + math.cos(angle2) * POLE2_LEN / 2,
        )
        pygame.draw.line(self._screen, POLE2_COLOR, p2_bot, p2_top, POLE2_THICK)

        # --- Draw joints ---
        pygame.draw.circle(self._screen, JOINT_COLOR, p1_bot, 6)
        pygame.draw.circle(self._screen, JOINT_COLOR, p1_top, 5)
        pygame.draw.circle(self._screen, JOINT_COLOR, p2_bot, 5)

        # --- HUD ---
        obs = self._get_obs()
        hud_lines = [
            f"Reward type : {self.reward_type}",
            f"Step        : {self._step_count}",
            f"Cart x      : {obs[0]:.1f} px",
            f"Pole1 angle : {math.degrees(obs[2]):+.1f}°",
            f"Pole2 angle : {math.degrees(obs[4]):+.1f}°",
            f"Action      : {self._last_action:+.2f}",
        ]
        for i, line in enumerate(hud_lines):
            surf = self._font.render(line, True, TEXT_COLOR)
            self._screen.blit(surf, (10, 10 + i * 20))

        if self.render_mode == "human":
            pygame.display.flip()
            self._clock.tick(self.metadata["render_fps"])
            return None
        else:  # rgb_array
            return np.transpose(
                np.array(pygame.surfarray.pixels3d(self._screen)), axes=(1, 0, 2)
            )

    def close(self):
        if self._pygame_init:
            pygame.quit()
            self._pygame_init = False
