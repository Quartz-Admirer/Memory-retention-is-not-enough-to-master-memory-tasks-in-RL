import ray
import numpy as np
from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env
import os
import sys
import glob
import csv
import argparse
import json
import warnings
import importlib.util

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'environments'))

# Suppress noisy deprecation warnings in logs
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Default checkpoint path (can be overridden via --single_ckpt)
# Example: CHECKPOINT_PATH = "./results/color_cube/ffm/PPO_training/cc_cubes_4_grid_5_subs_10_run_0/checkpoint_000050"
CHECKPOINT_PATH = None

# Validation scenarios for color cube environment
# Each scenario defines a different configuration to test generalization
VALIDATION_ENV_CONFIGS = [
    {"id": 1, "num_cubes": 1, "grid_size": 3, "num_subepisodes": 1, "teleport_chance": 0.0},
    {"id": 2, "num_cubes": 2, "grid_size": 3, "num_subepisodes": 5, "teleport_chance": 0.0},
    {"id": 3, "num_cubes": 4, "grid_size": 5, "num_subepisodes": 10, "teleport_chance": 0.0},
    {"id": 4, "num_cubes": 1, "grid_size": 5, "num_subepisodes": 1, "teleport_chance": 0.0},
    {"id": 5, "num_cubes": 2, "grid_size": 5, "num_subepisodes": 5, "teleport_chance": 0.0},
    {"id": 6, "num_cubes": 4, "grid_size": 7, "num_subepisodes": 10, "teleport_chance": 0.0},

    {"id": 7, "num_cubes": 1, "grid_size": 3, "num_subepisodes": 1, "teleport_chance": 0.3},
    {"id": 8, "num_cubes": 2, "grid_size": 3, "num_subepisodes": 5, "teleport_chance": 0.3},
    {"id": 9, "num_cubes": 4, "grid_size": 5, "num_subepisodes": 10, "teleport_chance": 0.3},
    {"id": 10, "num_cubes": 1, "grid_size": 5, "num_subepisodes": 1, "teleport_chance": 0.3},
    {"id": 11, "num_cubes": 2, "grid_size": 5, "num_subepisodes": 5, "teleport_chance": 0.3},
    {"id": 12, "num_cubes": 4, "grid_size": 7, "num_subepisodes": 10, "teleport_chance": 0.3},
]


def _register_env_once() -> None:
    """Register color-cube environment if not already registered."""
    try:
        # Dynamic import to support filename with hyphen
        module_path = os.path.join(os.path.dirname(__file__), "..", "environments", "color-cube-env.py")
        spec = importlib.util.spec_from_file_location("color_cube_env_mod", module_path)
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)
        ColorCubeFlatEnv = getattr(mod, "ColorCubeFlatEnv")
        
        def _make_env(env_config_):
            seed = env_config_.get("seed")
            return ColorCubeFlatEnv(env_config=env_config_, seed=seed)
        
        register_env("color-cube-flat-v0", _make_env)
    except Exception:
        # Already registered
        pass


def _extract_metrics(results: dict) -> tuple[float | None, float | None, list | None]:
    """
    Extract (success_rate, mean_reward, success_list) from RLlib results.
    Supports different result structures across RLlib versions.
    """
    # Normalize structure: evaluation → env_runners → { custom_metrics, episode_reward_mean }
    eval_results = results.get("evaluation", results)
    env_runners_results = eval_results.get("env_runners", eval_results)

    # Extract mean_reward
    mean_reward = env_runners_results.get("episode_reward_mean")
    if mean_reward is None:
        # Try old keys
        mean_reward = eval_results.get("episode_reward_mean")
        if mean_reward is None:
            mean_reward = results.get("episode_reward_mean")

    # Extract success
    custom_metrics = env_runners_results.get("custom_metrics", {})
    success_list = custom_metrics.get("success") if isinstance(custom_metrics, dict) else None

    success_rate = None
    if isinstance(success_list, list) and len(success_list) > 0:
        success_rate = float(np.mean(success_list))
    else:
        # Fallback: success_mean if available
        success_mean = custom_metrics.get("success_mean") if isinstance(custom_metrics, dict) else None
        if success_mean is None and isinstance(custom_metrics, dict):
            # Sometimes stored as {"success": {"mean": x}}
            maybe = custom_metrics.get("success")
            if isinstance(maybe, dict):
                success_mean = maybe.get("mean")
        if success_mean is not None:
            try:
                success_rate = float(success_mean)
            except Exception:
                success_rate = None

    try:
        mean_reward = float(mean_reward) if mean_reward is not None else None
    except Exception:
        mean_reward = None

    return success_rate, mean_reward, success_list if isinstance(success_list, list) else None


def _scenario_to_env_config(s: dict) -> dict:
    """Convert scenario definition to environment config."""
    return {
        "num_cubes": int(s["num_cubes"]),
        "grid_size": int(s["grid_size"]),
        "num_subepisodes": int(s["num_subepisodes"]),
        "teleport_chance": float(s.get("teleport_chance", 0.3)),
        "distance_penalty": -0.01,
        "not_pick_penalty": -0.1,
        "max_steps": 500,
    }


def _evaluate_checkpoint_for_env(
    checkpoint_dir: str,
    env_config: dict,
    episodes: int = 100,
    seeds: list[int] | None = None,
    log_trajectories_dir: str | None = None,
) -> tuple[float | None, float | None]:
    """Evaluate a single checkpoint on a single environment.
    
    Returns (success_rate, mean_reward).
    
    Uses manual rollout to support trajectory logging.
    """
    import importlib.util
    
    # Load the environment module
    module_path = os.path.join(os.path.dirname(__file__), "..", "environments", "color-cube-env.py")
    spec = importlib.util.spec_from_file_location("color_cube_env_mod", module_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mod)
    ColorCubeFlatEnv = getattr(mod, "ColorCubeFlatEnv")
    
    # Load agent and extract policy for manual rollout
    agent = Algorithm.from_checkpoint(checkpoint_dir)
    
    try:
        print(f"[DEBUG] Manual eval with env_config={env_config}", flush=True)
        episode_rewards: list[float] = []
        episode_success: list[float] = []
        episode_timesteps: list[int] = []
        
        if log_trajectories_dir:
            try:
                os.makedirs(log_trajectories_dir, exist_ok=True)
            except Exception:
                pass
        
        # Generate seeds if not provided
        if seeds is None:
            seeds = list(range(1, int(episodes) + 1))
        effective_seeds = seeds[: int(episodes)]
        
        for ep_idx in range(int(episodes)):
            ep_seed = effective_seeds[ep_idx] if ep_idx < len(effective_seeds) else None
            env = ColorCubeFlatEnv(env_config=env_config, seed=ep_seed)
            obs, _ = env.reset()
            
            done = False
            truncated = False
            ep_rew = 0.0
            last_info = {}
            
            # Initialize recurrent state if model uses it
            try:
                state = agent.get_policy().get_initial_state()
            except Exception:
                state = []
            
            t = 0
            
            ep_traj_file = None
            if log_trajectories_dir:
                try:
                    ep_traj_file = open(os.path.join(log_trajectories_dir, f"episode-{ep_idx+1:03d}.txt"), "w")
                    ep_traj_file.write(f"seed={ep_seed}\n")
                    ep_traj_file.write(f"env_config={json.dumps(env_config)}\n")
                    # Write header with observation indices
                    obs_len = len(obs)
                    obs_header = ",".join([f"obs{i}" for i in range(obs_len)])
                    ep_traj_file.write(f"timestep,{obs_header},action,reward\n")
                except Exception:
                    ep_traj_file = None
            
            while not (done or truncated):
                t += 1
                # Compute action without exploration
                try:
                    action_dict = agent.compute_single_action(obs, state=state, explore=False)
                    if isinstance(action_dict, tuple):
                        action = action_dict[0]
                        if len(action_dict) > 1:
                            state = action_dict[1]
                    else:
                        action = action_dict
                except Exception:
                    action = agent.compute_single_action(obs, explore=False)
                
                prev_obs = obs
                obs, r, done, truncated, info = env.step(action)
                ep_rew += float(r)
                last_info = info
                
                if ep_traj_file is not None:
                    try:
                        obs_str = ",".join([f"{float(prev_obs[i]):.6f}" for i in range(len(prev_obs))])
                        ep_traj_file.write(f"{t},{obs_str},{int(action)},{float(r):.6f}\n")
                    except Exception:
                        pass
            
            if ep_traj_file is not None:
                try:
                    ep_traj_file.close()
                except Exception:
                    pass
            
            episode_rewards.append(ep_rew)
            # success flag only present at the end
            succ = float(last_info.get("success", 0.0)) if isinstance(last_info, dict) else 0.0
            episode_success.append(succ)
            timesteps = t
            episode_timesteps.append(timesteps)
            
            try:
                print(f"[EVAL SUMMARY] episode={ep_idx+1}/{episodes}, reward={ep_rew:.3f}, success={succ}, timesteps={timesteps}", flush=True)
            except Exception:
                pass
        
        # Cleanup
        try:
            agent.stop()
        except Exception:
            pass
        del agent
        
        mean_reward = float(np.mean(episode_rewards)) if episode_rewards else None
        success_rate = float(np.mean(episode_success)) if episode_success else None
        mean_timesteps = float(np.mean(episode_timesteps)) if episode_timesteps else None
        
        try:
            if episode_timesteps:
                print(f"\n[TIMESTEPS STATS] mean={mean_timesteps:.2f}, min={min(episode_timesteps)}, max={max(episode_timesteps)}, total_episodes={len(episode_timesteps)}", flush=True)
        except Exception:
            pass
        
        return success_rate, mean_reward
    
    except Exception as e:
        print(f"[DEBUG] Manual eval failed: {e}", flush=True)
        try:
            agent.stop()
        except Exception:
            pass
        del agent
        return None, None


def run_evaluation():
    """
    Evaluate a single checkpoint (CHECKPOINT_PATH) on a single environment.
    """
    # Initialize Ray
    ray.init(ignore_reinit_error=True, logging_level=40)

    _register_env_once()

    # Restore agent from checkpoint directory (quick path check)
    try:
        _ = Algorithm.from_checkpoint(CHECKPOINT_PATH)
    except Exception as e:
        print(f"Error loading checkpoint from {CHECKPOINT_PATH}")
        print(f"Make sure the path points to a CHECKPOINT DIRECTORY (e.g., checkpoint_000019), not a file.")
        print(f"Error: {e}")
        ray.shutdown()
        return

    # Example configuration for evaluation
    evaluation_env_config = {
        "num_cubes": 1,
        "grid_size": 3,
        "num_subepisodes": 1,
        "teleport_chance": 0.3,
        "distance_penalty": -0.01,
        "not_pick_penalty": -0.1,
        "max_steps": 500,
    }

    print("Running single evaluation...", flush=True)
    success_rate, mean_reward = _evaluate_checkpoint_for_env(
        CHECKPOINT_PATH,
        evaluation_env_config,
        episodes=100,
        seeds=None,
        log_trajectories_dir=None,
    )

    print("\n" + "=" * 30)
    print("Evaluation complete.")
    if success_rate is not None:
        print(f"Success rate: {success_rate:.3f}")
    else:
        print("Success rate: N/A")
    if mean_reward is not None:
        print(f"Mean reward: {mean_reward:.3f}")
    else:
        print("Mean reward: N/A")
    print("=" * 30)

    ray.shutdown()


def run_batch_validation(base_dir: str, log_trajectories: bool = False) -> None:
    """
    Perform validation for multiple runs in base_dir. Each run contains multiple checkpoints.
    For each scenario in VALIDATION_ENV_CONFIGS, the best checkpoint is selected by success_rate
    (tie-breaker: mean_reward). Results across runs are saved to two CSVs:
      - dataframes/success_rate/<base_dir_name>_success_rate.csv
      - dataframes/mean_reward/<base_dir_name>_mean_reward.csv
    
    If log_trajectories=True, also logs trajectories for the best checkpoint.
    """
    ray.init(ignore_reinit_error=True, logging_level=40)
    _register_env_once()

    # Prepare output directories
    root_sr = os.path.join("dataframes", "success_rate")
    root_mr = os.path.join("dataframes", "mean_reward")
    os.makedirs(root_sr, exist_ok=True)
    os.makedirs(root_mr, exist_ok=True)

    base_dir = os.path.abspath(base_dir)
    base_name = os.path.basename(base_dir.rstrip("/"))
    print(f"[Batch] Base dir: {base_dir}", flush=True)

    # Find runs (subdirectories)
    run_dirs = [
        os.path.join(base_dir, d)
        for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    ]
    run_dirs.sort()
    print(f"[Batch] Found {len(run_dirs)} run(s): {[os.path.basename(d) for d in run_dirs]}", flush=True)

    # Column headers — scenario IDs in order
    scenario_ids = [cfg["id"] for cfg in VALIDATION_ENV_CONFIGS]

    # Results: {run_name: {scenario_id: value}}
    table_sr: dict[str, dict[int, float]] = {}
    table_mr: dict[str, dict[int, float]] = {}

    for run_dir in run_dirs:
        run_name = os.path.basename(run_dir)
        # Find all checkpoints inside the run
        ckpts = sorted(glob.glob(os.path.join(run_dir, "checkpoint_*")))
        ckpts = [p for p in ckpts if os.path.isdir(p)]
        if not ckpts:
            print(f"[Batch][{run_name}] Skip: no checkpoints found", flush=True)
            continue
        print(f"[Batch][{run_name}] {len(ckpts)} checkpoint(s) found: {[os.path.basename(c) for c in ckpts]}", flush=True)

        table_sr[run_name] = {}
        table_mr[run_name] = {}

        for scenario in VALIDATION_ENV_CONFIGS:
            env_conf = _scenario_to_env_config(scenario)
            tc = scenario.get("teleport_chance", 0.3)
            print(f"[Batch][{run_name}] Scenario id={scenario['id']} (cubes={scenario['num_cubes']}, grid={scenario['grid_size']}, subs={scenario['num_subepisodes']}, tp={tc})", flush=True)

            best_sr = None
            best_mr = None
            best_ck_name = None
            best_ck_path = None

            for ck in ckpts:
                ck_name = os.path.basename(ck)
                print(f"  -> Evaluating checkpoint {ck_name} ...", flush=True)
                try:
                    sr, mr = _evaluate_checkpoint_for_env(
                        ck,
                        env_conf,
                        episodes=100,
                        seeds=None,
                        log_trajectories_dir=None,
                    )
                except Exception as e:
                    print(f"  !! Error: run={run_name}, ckpt={os.path.basename(ck)}, scenario_id={scenario['id']}: {e}", flush=True)
                    sr, mr = None, None
                print(f"     result: success_rate={('%.6f' % sr) if sr is not None else 'NA'}, mean_reward={('%.6f' % mr) if mr is not None else 'NA'}", flush=True)

                # Select best by rules: max success_rate, tie-breaker max mean_reward
                if sr is None and mr is None:
                    continue
                if best_sr is None:
                    best_sr, best_mr, best_ck_name, best_ck_path = sr, mr, ck_name, ck
                else:
                    # If current sr is better
                    if sr is not None and (best_sr is None or sr > best_sr):
                        best_sr, best_mr, best_ck_name, best_ck_path = sr, mr, ck_name, ck
                    elif sr is not None and best_sr is not None and abs(sr - best_sr) < 1e-12:
                        # Tie on sr → compare mean_reward
                        if mr is not None and (best_mr is None or mr > best_mr):
                            best_sr, best_mr, best_ck_name, best_ck_path = sr, mr, ck_name, ck

            # Record best result for this scenario
            table_sr[run_name][scenario["id"]] = float(best_sr) if best_sr is not None else float("nan")
            table_mr[run_name][scenario["id"]] = float(best_mr) if best_mr is not None else float("nan")
            print(f"[Batch][{run_name}] Best for scenario {scenario['id']}: ckpt={best_ck_name}, SR={(('%.6f' % best_sr) if best_sr is not None else 'NA')}, MR={(('%.6f' % best_mr) if best_mr is not None else 'NA')}", flush=True)
            
            # Log trajectories for the best checkpoint if requested
            if log_trajectories and best_ck_path is not None:
                try:
                    tc_str = f"{tc:.1f}".replace(".", "_")
                    scenario_name = f"sc{scenario['id']}_cubes{scenario['num_cubes']}_grid{scenario['grid_size']}_subs{scenario['num_subepisodes']}_tp{tc_str}"
                    traj_dir = os.path.join(
                        "trajectories",
                        base_name,
                        scenario_name,
                        run_name,
                        str(best_ck_name),
                    )
                    print(f"  -> Logging trajectories to {traj_dir} ...", flush=True)
                    _ = _evaluate_checkpoint_for_env(
                        best_ck_path,
                        env_conf,
                        episodes=100,
                        seeds=None,
                        log_trajectories_dir=traj_dir,
                    )
                    print(f"[Batch][{run_name}] Logged trajectories for scenario {scenario['id']}", flush=True)
                except Exception as e:
                    print(f"  !! Trajectory logging failed for run={run_name}, scenario_id={scenario['id']}: {e}", flush=True)

    # Write CSV files
    sr_path = os.path.join(root_sr, f"{base_name}_success_rate.csv")
    mr_path = os.path.join(root_mr, f"{base_name}_mean_reward.csv")

    # success_rate CSV
    with open(sr_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_name"] + scenario_ids)
        for run_name in sorted(table_sr.keys()):
            row = [run_name] + [
                ("" if np.isnan(table_sr[run_name].get(sid, float("nan"))) else f"{table_sr[run_name].get(sid):.6f}")
                for sid in scenario_ids
            ]
            writer.writerow(row)

    # mean_reward CSV
    with open(mr_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_name"] + scenario_ids)
        for run_name in sorted(table_mr.keys()):
            row = [run_name] + [
                ("" if np.isnan(table_mr[run_name].get(sid, float("nan"))) else f"{table_mr[run_name].get(sid):.6f}")
                for sid in scenario_ids
            ]
            writer.writerow(row)

    print(f"Saved: {sr_path}", flush=True)
    print(f"Saved: {mr_path}", flush=True)

    ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Evaluate RLlib checkpoints on Color Cube environment (single/batch)")
    parser.add_argument("--base_dir", type=str, default=None, help="Folder with multiple runs (each containing checkpoints)")
    parser.add_argument("--single_ckpt", type=str, default=None, help="Path to a single checkpoint (for one-off evaluation)")
    parser.add_argument("--teleport_chance", type=float, default=None, help="Override teleport_chance for all scenarios (0.0-1.0)")
    parser.add_argument("--log_trajectories", action="store_true", help="Log episode trajectories to txt files")
    args = parser.parse_args()

    # Override teleport_chance in all scenarios if specified
    if args.teleport_chance is not None:
        tc = float(max(0.0, min(1.0, args.teleport_chance)))
        for scenario in VALIDATION_ENV_CONFIGS:
            scenario["teleport_chance"] = tc
        print(f"Overriding teleport_chance to {tc} for all scenarios")

    if args.base_dir:
        run_batch_validation(args.base_dir, log_trajectories=args.log_trajectories)
    else:
        # Use either explicitly specified checkpoint or default
        global CHECKPOINT_PATH
        if args.single_ckpt:
            CHECKPOINT_PATH = args.single_ckpt
        run_evaluation()


if __name__ == "__main__":
    main()

