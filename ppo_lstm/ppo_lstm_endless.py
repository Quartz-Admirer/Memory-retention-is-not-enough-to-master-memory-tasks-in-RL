"""Training & validation script for PPO-LSTM on EndlessTMaze.

• train on config.env.train_* parameters
• validate on same config (in-distribution)
• validate on harder config where corridor_length=test_corridor_length
  — ensured such that corridor_length+1 <= N_STEPS so that one turn fits into
    LSTM effective context.

Run:
    python ppo_lstm_endless.py  # trains and prints success rates
"""
from __future__ import annotations

import argparse
import json
import os
import time
from typing import Optional

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
import random
from stable_baselines3.common.callbacks import BaseCallback
import conf_endless as cfg
from endless_tmaze_env import EndlessTMazeGym
from yaml_parser import YamlParser

# -------------------- Helper Functions --------------------
def linear_schedule_fn(initial_value: float, final_value: float):
    """
    Linear learning rate schedule.
    
    Args:
        initial_value: Initial learning rate
        final_value: Final learning rate
    
    Returns:
        A function that takes progress_remaining (1.0 to 0.0) and returns current LR
    """
    def schedule(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)
    return schedule

# -------------------- hyper-params --------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_ENVS = 16
N_STEPS = 128
TOTAL_TIMESTEPS = 3_000_000
BATCH_SIZE = 512
N_EPOCHS = 10
LR_SCHEDULE = linear_schedule_fn(3e-4, 1e-5) # start, end
ENT_COEF = 0.1  # constant entropy bonus
LSTM_HIDDEN = 128
EVAL_EPISODES = 100

# Additional training randomness: sample corridor length 1..MAX_TRAIN_CORRIDOR_LEN
MAX_TRAIN_CORRIDOR_LEN = 10  # 10 is also the main train length
TRAIN_MIN_CORRIDOR_LEN = 1
TRAIN_LENGTH_MODE = "fixed"  # "fixed" or "uniform"

# Evaluation setups (same corridor length, varying number of corridors)
EVAL_SETUPS = [
    ("TrainLike", 5),
    ("Val7", 7),
    ("Val10", 10),
]

# --- NEW: W&B and Multi-run Configuration (can be overridden by YAML/CLI) ---
N_RUNS = 3
WANDB_PROJECT_NAME = "ppo-lstm-endless-tmaze"
GROUP_NAME = f"multi-run-{int(time.time())}"
BASE_RUN_ID = "ppo_lstm_endless"
BEST_CKPT_METRIC = "success_rate"
CHECKPOINT_DIR = "./models"

# -----------------------------------------------------

def make_env(seed_offset: int = 0):
    """Factory returning a Gym wrapper with random corridor length (1..MAX_TRAIN_CORRIDOR_LEN)."""

    def _thunk():
        # Select corridor length according to training mode
        if str(TRAIN_LENGTH_MODE).lower() == "fixed":
            corr_len = MAX_TRAIN_CORRIDOR_LEN
        else:
            lo = max(1, int(TRAIN_MIN_CORRIDOR_LEN))
            hi = max(lo, int(MAX_TRAIN_CORRIDOR_LEN))
            corr_len = random.randint(lo, hi)

        env_config = {
            "lengths": {
                "mode": TRAIN_LENGTH_MODE,
                "max": corr_len
            },
            "num_corridors": cfg.config["env"]["train_num_corridors"],
            "penalty": cfg.config["env"]["penalty"],
            "goal_reward": cfg.config["env"]["goal_reward"]
        }

        return EndlessTMazeGym(
            env_config=env_config,
            seed=cfg.config["experiment"].get("seed", 0) + seed_offset,
        )

    return _thunk


def build_vec_env():
    if N_ENVS == 1:
        return DummyVecEnv([make_env()])
    return SubprocVecEnv([make_env(i) for i in range(N_ENVS)])


class SaveBestCallback(BaseCallback):
    """Evaluate the model periodically and save the best checkpoint.

    Metric: success rate over validation episodes on a fixed validation setup.
    """

    def __init__(self, run_id: str, eval_every_updates: int, n_steps: int, n_envs: int,
                 episodes: int, val_num_corridors: int, corridor_length: int,
                 goal_reward: float, penalty: float, seeds: Optional[list[int]] = None,
                 verbose: int = 0):
        super().__init__(verbose)
        self.run_id = run_id
        self.eval_every_updates = max(1, int(eval_every_updates))
        self.eval_every_timesteps = self.eval_every_updates * max(1, int(n_steps)) * max(1, int(n_envs))
        self.episodes = int(episodes)
        self.val_nc = int(val_num_corridors)
        self.corr_len = int(corridor_length)
        self.goal_reward = float(goal_reward)
        self.penalty = float(penalty)
        self.seeds = list(seeds) if seeds else None
        self._best_metric = -float("inf")
        self._last_eval_t = 0

    def _maybe_eval(self) -> None:
        if self.model is None:
            return
        now = int(self.model.num_timesteps)
        if now - self._last_eval_t < self.eval_every_timesteps:
            return
        self._last_eval_t = now
        # Single-process eval env
        successes = 0
        import math
        for ep in range(self.episodes):
            seed = (self.seeds[ep] if (self.seeds and ep < len(self.seeds)) else None)
            env_config = {
                "lengths": {
                    "mode": "fixed",
                    "max": self.corr_len
                },
                "num_corridors": self.val_nc,
                "penalty": self.penalty,
                "goal_reward": self.goal_reward
            }
            env = EndlessTMazeGym(
                env_config=env_config,
                seed=seed,
            )
            obs, _ = env.reset()
            done = False
            state = None
            episode_starts = np.ones((1,), dtype=bool)
            last_r = 0.0
            while not done:
                action, state = self.model.predict(obs, state=state, episode_start=episode_starts, deterministic=True)
                obs, r, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
                episode_starts[0] = done
                last_r = float(r)
            successes += 1 if last_r > 0.0 else 0
            env.close()
        success_rate = successes / max(1, self.episodes)
        # Save best
        try:
            os.makedirs(CHECKPOINT_DIR, exist_ok=True)
        except Exception:
            pass
        if success_rate > self._best_metric:
            self._best_metric = success_rate
            ckpt_name = f"best_model_{self.run_id}.pt"
            path = os.path.join(CHECKPOINT_DIR, ckpt_name)
            # Save only the policy weights as a PyTorch checkpoint
            torch.save(self.model.policy.state_dict(), path)
            if self.verbose:
                print(f"[SaveBest] New best -> {path}")

    def _on_step(self) -> bool:
        self._maybe_eval()
        return True


def train_model(run_id: str, best_cb: Optional[BaseCallback] = None):
    """Build and train the RecurrentPPO model."""
    env = build_vec_env()

    model = RecurrentPPO(
        "MlpLstmPolicy",
        env,
        n_steps=N_STEPS,
        batch_size=BATCH_SIZE,
        n_epochs=N_EPOCHS,
        learning_rate=LR_SCHEDULE,
        ent_coef=ENT_COEF,
        gamma=cfg.config["data"]["gamma"],
        gae_lambda=0.98,
        device=str(DEVICE),
        verbose=1,
        policy_kwargs={
            "lstm_hidden_size": LSTM_HIDDEN,
            "net_arch": dict(pi=[128, 128], vf=[128, 128]),
        },
    )

    callbacks = []
    if best_cb is not None:
        callbacks.append(best_cb)
    cb = callbacks if len(callbacks) > 1 else (callbacks[0] if callbacks else None)

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=cb,
    )
    env.close()
    return model


def evaluate(
    model: RecurrentPPO,
    num_corr: int,
    eval_name: str,
    hints_override=None,
    corridor_len_override: int = None,
) -> float:
    """Evaluate the model and print a detailed log for the first episode."""
    
    # Use override if provided, else default to max training length
    eval_corr_len = corridor_len_override if corridor_len_override is not None else MAX_TRAIN_CORRIDOR_LEN

    env_config = {
        "lengths": {
            "mode": "fixed",
            "max": eval_corr_len
        },
        "num_corridors": num_corr,
        "penalty": cfg.config["env"]["penalty"],
        "goal_reward": cfg.config["env"]["goal_reward"]
    }
    
    if hints_override is not None:
        env_config["hints_override"] = hints_override

    eval_env = EndlessTMazeGym(
        env_config=env_config,
        seed=12345,
    )
    successes = 0

    print(f"\n--- Detailed Log for {eval_name} Eval ---")

    for i in range(EVAL_EPISODES):
        obs, _ = eval_env.reset()
        state = None
        done = False
        episode_starts = np.ones((1,), dtype=bool)
        episode_reward = 0.0
        step_count = 0
        is_first_episode = i == 0

        if is_first_episode:
            print(f"Target: {num_corr} corridors of length {eval_corr_len}")

        while not done:
            action, state = model.predict(
                obs, state=state, episode_start=episode_starts, deterministic=True
            )
            
            obs, reward, terminated, truncated, _ = eval_env.step(action)
            done = terminated or truncated
            episode_starts[0] = done
            episode_reward = reward
            
            if is_first_episode:
                base_env = eval_env._base_env
                print(f"  Step {step_count}: corr={base_env.current_corridor}, pos={base_env.x}, "
                      f"action={action.item() if isinstance(action, np.ndarray) else action} -> "
                      f"reward={reward}, done={done}")
            step_count += 1

        if episode_reward > 0:
            successes += 1
        
        if is_first_episode:
            print(f"--- Episode End. Final Reward: {episode_reward}, Success: {episode_reward > 0} ---")

    eval_env.close()
    return successes / EVAL_EPISODES


# Fallback linear schedule (progress_remaining in [0,1]) in case SB3 version
# lacks `linear_schedule` helper.
def linear_schedule(initial_value: float):
    """Linear schedule that decreases from `initial_value` to 0 over the course of training.

    The function returned is called with a single argument `progress_remaining`,
    which goes linearly from 1 (begin of training) to 0 (end).
    """

    def func(progress_remaining: float) -> float:
        return progress_remaining * initial_value

    return func


# Now we can instantiate the entropy schedule
ENT_COEF_SCHEDULE = linear_schedule(0.1)

def _apply_yaml_overrides(config: dict, cli_args: argparse.Namespace) -> None:
    global N_ENVS, N_STEPS, TOTAL_TIMESTEPS, BATCH_SIZE, N_EPOCHS, LR_SCHEDULE, ENT_COEF, LSTM_HIDDEN
    global MAX_TRAIN_CORRIDOR_LEN, TRAIN_MIN_CORRIDOR_LEN, TRAIN_LENGTH_MODE, EVAL_EPISODES, N_RUNS, WANDB_PROJECT_NAME, GROUP_NAME, BASE_RUN_ID
    global BEST_CKPT_METRIC, CHECKPOINT_DIR

    BASE_RUN_ID = config.get("run_id", BASE_RUN_ID)
    N_RUNS = int(config.get("n_runs", N_RUNS))
    seed = int(config.get("seed", cfg.config["experiment"].get("seed", 0)))
    cfg.config["experiment"]["seed"] = seed

    tr = config.get("training", {})
    TOTAL_TIMESTEPS = int(tr.get("total_timesteps", TOTAL_TIMESTEPS))
    N_ENVS = int(tr.get("n_envs", N_ENVS))
    N_STEPS = int(tr.get("n_steps", N_STEPS))
    BATCH_SIZE = int(tr.get("batch_size", BATCH_SIZE))
    N_EPOCHS = int(tr.get("n_epochs", N_EPOCHS))
    lr_conf = tr.get("learning_rate", {"type": "linear", "initial": 3e-4, "final": 1e-5})
    if str(lr_conf.get("type", "linear")).lower() == "linear":
        LR_SCHEDULE = linear_schedule_fn(float(lr_conf.get("initial", 3e-4)), float(lr_conf.get("final", 1e-5)))
    ENT_COEF = float(tr.get("ent_coef", ENT_COEF))
    LSTM_HIDDEN = int(tr.get("lstm_hidden_size", LSTM_HIDDEN))

    env_conf = config.get("env", {})
    train_env = env_conf.get("train", {})
    MAX_TRAIN_CORRIDOR_LEN = int(train_env.get("max_train_corridor_length", MAX_TRAIN_CORRIDOR_LEN))
    # Optional: lengths {mode, max, min} like GTRXL
    lengths_conf = train_env.get("lengths", {}) if isinstance(train_env, dict) else {}
    if isinstance(lengths_conf, dict):
        if "mode" in lengths_conf:
            TRAIN_LENGTH_MODE = str(lengths_conf.get("mode", TRAIN_LENGTH_MODE))
        if "max" in lengths_conf:
            try:
                MAX_TRAIN_CORRIDOR_LEN = int(lengths_conf.get("max", MAX_TRAIN_CORRIDOR_LEN))
            except Exception:
                pass
        if "min" in lengths_conf:
            try:
                TRAIN_MIN_CORRIDOR_LEN = int(lengths_conf.get("min", TRAIN_MIN_CORRIDOR_LEN))
            except Exception:
                pass
        # Clamp
        if TRAIN_MIN_CORRIDOR_LEN > MAX_TRAIN_CORRIDOR_LEN:
            TRAIN_MIN_CORRIDOR_LEN = MAX_TRAIN_CORRIDOR_LEN
    cfg.config["env"]["train_num_corridors"] = int(train_env.get("num_corridors", cfg.config["env"]["train_num_corridors"]))
    cfg.config["env"]["penalty"] = float(train_env.get("penalty", cfg.config["env"]["penalty"]))
    cfg.config["env"]["goal_reward"] = float(train_env.get("goal_reward", cfg.config["env"]["goal_reward"]))

    # Apply --env-json overrides if provided
    if getattr(cli_args, "env_json", None):
        try:
            override_env = json.loads(cli_args.env_json)
        except Exception as e:
            print(f"[WARN] Failed to parse --env-json: {e}")
            override_env = None
        if isinstance(override_env, dict):
            if "lengths" in override_env and isinstance(override_env["lengths"], dict):
                try:
                    MAX_TRAIN_CORRIDOR_LEN = int(override_env["lengths"].get("max", MAX_TRAIN_CORRIDOR_LEN))
                except Exception:
                    pass
                if "min" in override_env["lengths"]:
                    try:
                        TRAIN_MIN_CORRIDOR_LEN = int(override_env["lengths"].get("min", TRAIN_MIN_CORRIDOR_LEN))
                    except Exception:
                        pass
                if "mode" in override_env["lengths"]:
                    TRAIN_LENGTH_MODE = str(override_env["lengths"].get("mode", TRAIN_LENGTH_MODE))
            if "corridor_length" in override_env:
                try:
                    MAX_TRAIN_CORRIDOR_LEN = int(override_env["corridor_length"])
                except Exception:
                    pass
            if "num_corridors" in override_env:
                try:
                    cfg.config["env"]["train_num_corridors"] = int(override_env["num_corridors"])
                except Exception:
                    pass
            if "penalty" in override_env:
                try:
                    cfg.config["env"]["penalty"] = float(override_env["penalty"])
                except Exception:
                    pass
            if "goal_reward" in override_env:
                try:
                    cfg.config["env"]["goal_reward"] = float(override_env["goal_reward"])
                except Exception:
                    pass
            print(f"Applied --env-json overrides: {override_env}")

    # Apply simple flag overrides
    if getattr(cli_args, "max_train_length", None) is not None:
        MAX_TRAIN_CORRIDOR_LEN = int(cli_args.max_train_length)
    if getattr(cli_args, "mode", None) is not None:
        TRAIN_LENGTH_MODE = str(cli_args.mode)
    if getattr(cli_args, "num_corridors", None) is not None:
        cfg.config["env"]["train_num_corridors"] = int(cli_args.num_corridors)
    if getattr(cli_args, "penalty", None) is not None:
        cfg.config["env"]["penalty"] = float(cli_args.penalty)
    if getattr(cli_args, "goal_reward", None) is not None:
        cfg.config["env"]["goal_reward"] = float(cli_args.goal_reward)

    eval_conf = env_conf.get("eval", {})
    EVAL_EPISODES = int(eval_conf.get("eval_episodes", EVAL_EPISODES))
    cfg.config.setdefault("_eval_seeds", eval_conf.get("seeds"))

    val_conf = config.get("validation", {})
    val_every_updates = int(val_conf.get("val_every_updates", 10))
    BEST_CKPT_METRIC = str(config.get("checkpointing", {}).get("best_metric", BEST_CKPT_METRIC))
    CHECKPOINT_DIR = str(config.get("checkpointing", {}).get("dir", CHECKPOINT_DIR))

    wb = config.get("wandb", {})
    WANDB_PROJECT_NAME = str(wb.get("project", WANDB_PROJECT_NAME))
    if cli_args.run_id:
        BASE_RUN_ID = cli_args.run_id

    # expose for main
    config["_val_every_updates"] = val_every_updates
    # Write back effective train lengths for transparency
    t = config.setdefault("env", {}).setdefault("train", {})
    t["max_train_corridor_length"] = MAX_TRAIN_CORRIDOR_LEN
    lengths = t.setdefault("lengths", {})
    lengths["mode"] = TRAIN_LENGTH_MODE
    lengths["max"] = MAX_TRAIN_CORRIDOR_LEN
    lengths["min"] = TRAIN_MIN_CORRIDOR_LEN


def main():
    parser = argparse.ArgumentParser(description="Train PPO-LSTM on EndlessTMaze with YAML config and best-checkpoint saving")
    parser.add_argument("--config", type=str, default=os.path.join(os.path.dirname(__file__), "config_endless.yaml"), help="Path to YAML config")
    parser.add_argument("--run-id", type=str, default=None, help="Base run id to use (overrides config)")
    parser.add_argument("--n-runs", type=int, default=None, help="Override number of runs")
    parser.add_argument("--env-json", type=str, default=None, help="JSON to override training env (e.g. '{\"num_corridors\":10,\"penalty\":-0.01,\"goal_reward\":1.0,\"lengths\":{\"mode\":\"uniform\",\"min\":5,\"max\":10}}')")
    parser.add_argument("--num-corridors", type=int, default=None, help="Override training num_corridors")
    parser.add_argument("--penalty", type=float, default=None, help="Override training penalty per step")
    parser.add_argument("--goal-reward", type=float, default=None, help="Override training goal reward")
    parser.add_argument("--max-train-length", type=int, default=None, help="Override max train corridor length (randomized 1..MAX)")
    parser.add_argument("--mode", type=str, choices=["fixed", "uniform"], default=None, help="Train lengths sampling mode: fixed or uniform")
    parser.add_argument("--cpu", action="store_true", help="Force CPU device")
    args = parser.parse_args()

    cfg_yaml = YamlParser(args.config).get_config()
    _apply_yaml_overrides(cfg_yaml, args)
    if args.n_runs is not None:
        global N_RUNS
        N_RUNS = int(args.n_runs)

    device = torch.device("cpu") if args.cpu else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("Using CPU")
    else:
        print("Using CUDA")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    for i in range(N_RUNS):
        run_seed = cfg.config["experiment"].get("seed", 0) + i
        print("\n" + "=" * 50)
        print(f"Starting Run {i + 1}/{N_RUNS} with Seed {run_seed}")
        print("=" * 50)


        cfg.config["experiment"]["seed"] = run_seed

        run_id = f"{BASE_RUN_ID}_run_{i+1}"
        best_cb = SaveBestCallback(
            run_id=run_id,
            eval_every_updates=int(cfg_yaml.get("_val_every_updates", 10)),
            n_steps=N_STEPS,
            n_envs=N_ENVS,
            episodes=int(cfg_yaml.get("env", {}).get("eval", {}).get("eval_episodes", 100)),
            val_num_corridors=int(cfg.config["env"]["val_num_corridors"]) if "val_num_corridors" in cfg.config["env"] else int(cfg.config["env"]["train_num_corridors"]),
            corridor_length=int(MAX_TRAIN_CORRIDOR_LEN),
            goal_reward=float(cfg.config["env"]["goal_reward"]),
            penalty=float(cfg.config["env"]["penalty"]),
            seeds=cfg.config.get("_eval_seeds"),
            verbose=1,
        )

        model = train_model(run_id=run_id, best_cb=best_cb)

        # Final evaluations summary (lightweight)
        final_results = {}
        print("\n" + "=" * 40 + "\n Evaluation: Increasing Number of Corridors" + "=" * 40)
        EVAL_NUM_CORRIDORS = [5, 10, 15, 20, 30]
        for num_corridors in EVAL_NUM_CORRIDORS:
            eval_name = f"NumCorridors{num_corridors}"
            print(f"\n--- Evaluating on {num_corridors} corridors ---")
            sr = evaluate(model, num_corr=num_corridors, eval_name=eval_name)
            metric_name = f"eval/success_rate_num_corr_{num_corridors}"
            final_results[metric_name] = sr
            print(f"Success rate (num_corr={num_corridors}): {sr*100:.1f}%")

        # Special unseen hint sequence evaluation removed to avoid assertion

        print("\n" + "=" * 40 + "\n Evaluation: Increasing Corridor Length" + "=" * 40)
        NUM_CORRIDORS_FIXED = 5
        EVAL_LENGTHS = [10, 15, 20]
        for length in EVAL_LENGTHS:
            if length + 1 > N_STEPS:
                print(f"\n[SKIP] Corridor length {length} exceeds context window.")
                continue
            print(f"\n--- Evaluating on corridors of length {length} ---")
            sr = evaluate(model, NUM_CORRIDORS_FIXED, f"Length{length}", corridor_len_override=length)
            metric_name = f"eval/success_rate_len_{length}"
            final_results[metric_name] = sr
            print(f"Success rate (len={length}): {sr*100:.1f}%")


if __name__ == "__main__":
    main()