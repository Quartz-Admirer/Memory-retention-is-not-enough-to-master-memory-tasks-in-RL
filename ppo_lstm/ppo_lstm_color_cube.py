"""Train RecurrentPPO (PPO-LSTM) on a ColorCube environment.

Model and env hyper-parameters are in this script. The environment class is
imported dynamically from the local file `color-cube-env.py`.

Run:
    python ppo_lstm_color_cube.py
"""
from __future__ import annotations

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv
import gymnasium as gym
from gymnasium import spaces
import importlib.util
import os
from pathlib import Path

## --- Dynamic import of ColorCubeEnv from local file with hyphenated name ---
_SCRIPT_DIR = Path(__file__).resolve().parent
_ENV_FILE = _SCRIPT_DIR / "color-cube-env.py"
_SPEC = importlib.util.spec_from_file_location("color_cube_env", str(_ENV_FILE))
if _SPEC is None or _SPEC.loader is None:
    raise ImportError(f"Cannot load ColorCubeEnv from {_ENV_FILE}")
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)  # type: ignore[attr-defined]
ColorCubeEnv = _MODULE.ColorCubeEnv

# Human-readable names for discrete actions used by ColorCubeEnv
ACTION_NAMES = ["up", "down", "left", "right", "interact"]


# ==================== Training Config (in-script) ====================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Env config
NUM_CUBES = 3
GRID_SIZE = 5
NUM_SUBEPISODES = 3
TELEPORT_CHANCE = 0.5
SEED = 12
DISTANCE_PENALTY = -0.02
NOT_PICK_PENALTY = -0.1

# PPO-LSTM config
N_ENVS = 8
N_STEPS = 128
TOTAL_TIMESTEPS = 500_000  # Increased for more thorough learning
BATCH_SIZE = 256
N_EPOCHS = 10
LEARNING_RATE = 3e-4
ENT_COEF = 0.02  # Slightly increased to encourage exploration
GAMMA = 0.99
GAE_LAMBDA = 0.95
LSTM_HIDDEN_SIZE = 1024

def make_env(seed_offset: int = 0):
    """Factory returning a ColorCubeEnv wrapped for SB3 and seeded."""

    def _thunk():
        env = ColorCubeEnv(
            num_cubes=NUM_CUBES,
            grid_size=GRID_SIZE,
            num_subepisodes=NUM_SUBEPISODES,
            teleport_chance=TELEPORT_CHANCE,
            distance_penalty=DISTANCE_PENALTY,
            not_pick_penalty=NOT_PICK_PENALTY,
            max_steps=150,
        )
        # Flatten dict observations to a single Box and cast to float32
        env = gym.wrappers.FlattenObservation(env)
        box = env.observation_space
        float_box = spaces.Box(low=-np.inf, high=np.inf, shape=box.shape, dtype=np.float32)
        env = gym.wrappers.TransformObservation(
            env,
            lambda obs: obs.astype(np.float32, copy=False),
            observation_space=float_box,
        )

        # Seed the env deterministically per worker
        env.reset(seed=SEED + seed_offset)
        return env

    return _thunk


def build_vec_env() -> DummyVecEnv | SubprocVecEnv:
    if N_ENVS == 1:
        return DummyVecEnv([make_env(0)])
    return SubprocVecEnv([make_env(i) for i in range(N_ENVS)])


def train() -> RecurrentPPO:
    vec_env = build_vec_env()

    model = RecurrentPPO(
        policy="MlpLstmPolicy",
        env=vec_env,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        learning_rate=LEARNING_RATE,
        ent_coef=ENT_COEF,
        gamma=GAMMA,
        gae_lambda=GAE_LAMBDA,
        device=str(DEVICE),
        verbose=1,
        policy_kwargs={
            "lstm_hidden_size": LSTM_HIDDEN_SIZE,
            # SB3 v1.8.0+ requires net_arch to be a dict, not a list of dicts
            "net_arch": dict(pi=[128, 128], vf=[128, 128]),
        },
    )

    print("--- Training starts ---")
    model.learn(total_timesteps=TOTAL_TIMESTEPS)
    print("--- Training finished ---")

    print("\nClosing vectorized environments...")
    vec_env.close()
    print("Environments closed.")
    return model


def evaluate(model: RecurrentPPO, episodes: int = 10) -> tuple[float, float]:
    """Run deterministic evaluation; returns (avg_reward, success_rate_percent).

    Success is counted if the final step reward of an episode is strictly
    positive (i.e., the agent successfully interacted with the target cube
    for the configured number of subepisodes).
    """
    # single non-vectorized eval env
    eval_env = gym.wrappers.FlattenObservation(
        ColorCubeEnv(
            num_cubes=NUM_CUBES,
            grid_size=GRID_SIZE,
            num_subepisodes=NUM_SUBEPISODES,
            teleport_chance=TELEPORT_CHANCE,
            distance_penalty=DISTANCE_PENALTY,
            not_pick_penalty=NOT_PICK_PENALTY,
            max_steps=500,
        )
    )
    ebox = eval_env.observation_space
    efloat = spaces.Box(low=-np.inf, high=np.inf, shape=ebox.shape, dtype=np.float32)
    eval_env = gym.wrappers.TransformObservation(
        eval_env,
        lambda obs: obs.astype(np.float32, copy=False),
        observation_space=efloat,
    )
    eval_env.reset(seed=SEED + 123)

    # Prepare logging directory for the first few episodes
    log_dir = _SCRIPT_DIR / "eval_logs"
    os.makedirs(log_dir, exist_ok=True)

    total_rewards = []
    successes = 0

    for i in range(episodes):
        obs, _ = eval_env.reset()
        done = False
        state = None
        episode_starts = np.ones((1,), dtype=bool)
        ep_reward = 0.0
        last_reward = 0.0

        # Logging setup for the first three episodes
        do_log = i < 3
        log_file = None
        if do_log:
            log_path = log_dir / f"episode_{i+1}.txt"
            log_file = open(log_path, "w", encoding="utf-8")

            def to_serializable(x):
                if isinstance(x, np.ndarray):
                    return x.tolist()
                if isinstance(x, dict):
                    return {k: to_serializable(v) for k, v in x.items()}
                return x

            # Initial observation logs (both flattened and raw env dict)
            try:
                raw_obs = eval_env.unwrapped._get_obs(full_update=True)  # type: ignore[attr-defined]
            except Exception:
                raw_obs = None
            log_file.write(f"Episode {i+1} start\n")
            log_file.write(f"initial_observation_flat: {to_serializable(obs)}\n")
            if raw_obs is not None:
                log_file.write(f"initial_observation_raw: {to_serializable(raw_obs)}\n")
            log_file.write("\n")
        
        while not done:
            action, state = model.predict(
                obs, state=state, episode_start=episode_starts, deterministic=True
            )
            # Ensure the env receives a scalar integer action
            action_int = action.item() if isinstance(action, np.ndarray) else int(action)
            if do_log and log_file is not None:
                action_name = ACTION_NAMES[action_int] if 0 <= action_int < len(ACTION_NAMES) else str(action_int)
                log_file.write(f"action: {action_name}\n")
            obs, reward, terminated, truncated, _ = eval_env.step(action_int)
            done = bool(terminated or truncated)
            episode_starts[0] = done
            ep_reward += float(reward)
            last_reward = float(reward)
            if do_log and log_file is not None:
                try:
                    raw_obs_step = eval_env.unwrapped._get_obs(full_update=True)  # type: ignore[attr-defined]
                except Exception:
                    raw_obs_step = None
                log_file.write(f"observation_flat: {to_serializable(obs)}\n")
                if raw_obs_step is not None:
                    log_file.write(f"observation_raw: {to_serializable(raw_obs_step)}\n")
                log_file.write(f"reward: {float(reward)} | terminated: {bool(terminated)} | truncated: {bool(truncated)}\n\n")
        
        total_rewards.append(ep_reward)
        is_success = last_reward > 0.0
        if is_success:
            successes += 1
        print(f"Episode {i+1}/{episodes} finished with reward: {ep_reward:.2f} | success={is_success}")
        if do_log and log_file is not None:
            log_file.write(f"episode_end | total_reward: {ep_reward:.2f} | success: {is_success}\n")
            log_file.close()

    avg_reward = float(np.mean(total_rewards)) if total_rewards else 0.0
    success_rate = (successes / episodes) * 100.0 if episodes > 0 else 0.0
    print(f"\nAverage eval reward over {episodes} episodes: {avg_reward:.2f}")
    print(f"Success rate over {episodes} episodes: {success_rate:.1f}%")
    return avg_reward, success_rate


if __name__ == "__main__":
    print("\n=== Training PPO-LSTM on ColorCube ===")
    print(
        f"Env: cubes={NUM_CUBES}, grid={GRID_SIZE}x{GRID_SIZE}, subepisodes={NUM_SUBEPISODES}, teleport_chance={TELEPORT_CHANCE}"
    )
    print(
        f"Algo: RecurrentPPO, n_envs={N_ENVS}, n_steps={N_STEPS}, batch_size={BATCH_SIZE}, total_timesteps={TOTAL_TIMESTEPS}, device={DEVICE}"
    )

    trained_model = train()

    print("\n--- Starting evaluation ---")
    evaluate(trained_model, episodes=100)


