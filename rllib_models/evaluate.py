import numpy as np
import importlib
import sys
from typing import List, Tuple, Dict, Optional, Any

# NumPy 1.x compatibility shim for code expecting NumPy 2.x's private module path `numpy._core`
# If `numpy._core` is missing (NumPy 1.x), alias it to `numpy.core` and map common submodules.
try:
    importlib.import_module("numpy._core.numeric")
except ModuleNotFoundError:
    try:
        import numpy.core as _np_core  # type: ignore
        sys.modules.setdefault("numpy._core", _np_core)
        for _name in (
            "numeric",
            "fromnumeric",
            "numerictypes",
            "multiarray",
            "overrides",
            "umath",
            "_multiarray_umath",
            "records",
            "strings",
        ):
            try:
                sys.modules[f"numpy._core.{_name}"] = importlib.import_module(f"numpy.core.{_name}")
            except Exception:
                pass
    except Exception:
        pass

import ray
from ray.rllib.algorithms.algorithm import Algorithm
from ray.tune.registry import register_env
import os
import glob
import csv
import argparse
import json
import warnings

# --- RLlib/Ray checkpoint compatibility shim pack (Ray 2.5.0 -> checkpoints from 2.48.0/Anyscale) ---
import types
import re
from enum import Enum


def _ensure_module(modname: str):
    """Ensure a module path exists in sys.modules and return it."""
    if modname in sys.modules:
        return sys.modules[modname]
    pkg_parts = modname.split(".")
    path: List[str] = []
    parent = None
    for part in pkg_parts:
        path.append(part)
        full = ".".join(path)
        if full not in sys.modules:
            m = types.ModuleType(full)
            sys.modules[full] = m
            if parent is not None:
                setattr(parent, part, m)
        parent = sys.modules[full]
    return sys.modules[modname]


def _noop_decorator(*dargs, **dkwargs):
    def _wrap(obj):
        return obj
    return _wrap


# AnnotationType shim: make it tolerant to unknown values
# Some checkpoints try to construct AnnotationType('Unknown')
# We'll define a string-valued Enum with _missing_ fallback.
class _CompatAnnotationType(str, Enum):
    PUBLIC_API = "PublicAPI"
    DEVELOPER_API = "DeveloperAPI"
    EXPERIMENTAL_API = "ExperimentalAPI"
    UNKNOWN = "Unknown"

    @classmethod
    def _missing_(cls, value):  # type: ignore[override]
        # Any unexpected value maps to UNKNOWN to keep deserialization running
        return cls.UNKNOWN


def _install_annotation_shims():
    targets = [
        "ray.util.annotations",
        "ray.rllib.utils.annotations",  # sometimes referenced in other builds
    ]
    for modname in targets:
        mod = _ensure_module(modname)
        # Install tolerant AnnotationType
        if not hasattr(mod, "AnnotationType") or not isinstance(getattr(mod, "AnnotationType"), type):
            mod.AnnotationType = _CompatAnnotationType  # type: ignore
        # No-op decorators
        for name in ("PublicAPI", "DeveloperAPI", "ExperimentalAPI", "Deprecated", "InternalAPI"):
            if not hasattr(mod, name):
                setattr(mod, name, _noop_decorator)


# Cloudpickle helpers sometimes referenced by checkpoints saved with newer Ray builds
try:
    import ray.cloudpickle.cloudpickle as _rcp
except Exception:  # pragma: no cover
    _rcp = None


def _install_cloudpickle_shims():
    if _rcp is None:
        return
    if not hasattr(_rcp, "_class_setstate"):
        def _class_setstate(obj, state):
            try:
                setstate = getattr(obj, "__setstate__", None)
                if callable(setstate):
                    setstate(state)
                    return
            except Exception:
                pass
            try:
                if isinstance(state, dict) and hasattr(obj, "__dict__"):
                    obj.__dict__.update(state)
            except Exception:
                pass
        _rcp._class_setstate = _class_setstate  # type: ignore

    if not hasattr(_rcp, "_make_skel_class"):
        def _make_skel_class(name, bases, dct):
            return type(name, bases, dct)
        _rcp._make_skel_class = _make_skel_class  # type: ignore

    if not hasattr(_rcp, "_fill_function"):
        def _fill_function(func, globals_, defaults, closure_values, dct):
            try:
                if globals_:
                    func.__globals__.update(globals_)
            except Exception:
                pass
            if defaults is not None:
                func.__defaults__ = defaults
            # closure_values touching omitted
            for k, v in (dct or {}).items():
                try:
                    setattr(func, k, v)
                except Exception:
                    pass
            return func
        _rcp._fill_function = _fill_function  # type: ignore


_install_annotation_shims()
_install_cloudpickle_shims()


def load_algorithm_from_checkpoint_with_shims(ckpt_path: str, overrides: Optional[Dict[str, Any]] = None):
    """Attempt to load RLlib Algorithm from checkpoint, auto-installing shims for missing symbols."""
    max_attempts = 6
    last_err: Optional[BaseException] = None
    for _ in range(max_attempts):
        try:
            if overrides is None:
                return Algorithm.from_checkpoint(ckpt_path)
            else:
                return Algorithm.from_checkpoint(ckpt_path, overrides=overrides)
        except Exception as e:
            last_err = e
            msg = str(e)
            # Pattern A: Can't get attribute 'XYZ' on <module 'MOD'>
            m = re.search(r"Can't get attribute '([^']+)' on <module '([^']+)'", msg)
            if m:
                attr, modname = m.group(1), m.group(2)
            else:
                # Pattern B: module 'MOD' has no attribute 'XYZ'
                m2 = re.search(r"module '([^']+)' has no attribute '([^']+)'", msg)
                if m2:
                    modname, attr = m2.group(1), m2.group(2)
                else:
                    # Pattern C: '<value>' is not a valid AnnotationType
                    m3 = re.search(r"'([^']+)' is not a valid AnnotationType", msg)
                    if m3:
                        # Ensure our tolerant enum is installed (already is), nothing else to add
                        _install_annotation_shims()
                        continue
                    break  # Nothing to shim
            mod = _ensure_module(modname)
            if hasattr(mod, attr):
                # Already present; try once more just in case
                _install_annotation_shims()
                _install_cloudpickle_shims()
                continue
            # Heuristic: Capitalized name -> class, else noop decorator/function
            if attr[:1].isupper() and not attr.startswith("_"):
                Dummy = type(attr, (), {})
                setattr(mod, attr, Dummy)
            else:
                setattr(mod, attr, _noop_decorator)
            _install_annotation_shims()
            _install_cloudpickle_shims()
            continue
    if last_err is not None:
        raise last_err
    raise RuntimeError("Unknown error while loading checkpoint with shims.")

# Suppress noisy deprecation warnings in logs
warnings.filterwarnings("ignore", category=DeprecationWarning)

# Example: CHECKPOINT_PATH = "./results/endless_tmaze/shm/cor_10_len_10_uniform_run_0/checkpoint_000155"

VALIDATION_ENV_CONFIGS = [
    {"id": 1, "mode": "fixed", "max_length": 5, "num_corridors": 1},
    {"id": 2, "mode": "fixed", "max_length": 5, "num_corridors": 3},
    {"id": 3, "mode": "fixed", "max_length": 5, "num_corridors": 5},
    {"id": 4, "mode": "fixed", "max_length": 5, "num_corridors": 10},
    {"id": 5, "mode": "fixed", "max_length": 10, "num_corridors": 1},
    {"id": 6, "mode": "fixed", "max_length": 10, "num_corridors": 3},
    {"id": 7, "mode": "fixed", "max_length": 10, "num_corridors": 5},
    {"id": 8, "mode": "fixed", "max_length": 10, "num_corridors": 10},
    {"id": 9, "mode": "uniform", "max_length": 5, "num_corridors": 1},
    {"id": 10, "mode": "uniform", "max_length": 5, "num_corridors": 3},
    {"id": 11, "mode": "uniform", "max_length": 5, "num_corridors": 5},
    {"id": 12, "mode": "uniform", "max_length": 5, "num_corridors": 10},
    {"id": 13, "mode": "uniform", "max_length": 10, "num_corridors": 1},
    {"id": 14, "mode": "uniform", "max_length": 10, "num_corridors": 3},
    {"id": 15, "mode": "uniform", "max_length": 10, "num_corridors": 5},
    {"id": 16, "mode": "uniform", "max_length": 10, "num_corridors": 10},
]

VALIDATION_EPISODE_SEEDS: List[int] = [
    2, 3, 4, 6, 10, 12, 14, 16, 17, 18, 20, 21, 22, 23, 25, 29, 31, 32, 33, 35, 36, 40, 43, 44, 45, 47, 48, 52, 53,
    54, 55, 56, 63, 64, 67, 70, 72, 73, 78, 80, 81, 82, 89, 90, 91, 92, 94, 98, 101, 104,
    1, 5, 7, 8, 9, 11, 13, 15, 19, 24, 26, 27, 28, 30, 34, 37, 38, 39, 41, 42, 46, 49, 50, 51, 57, 58, 59, 60, 61, 62,
    65, 66, 68, 69, 71, 74, 75, 76, 77, 79, 83, 84, 85, 86, 87, 88, 93, 95, 96, 97
]


def _scenario_name(s: Dict[str, Any]) -> str:
    return f"cor_{int(s['num_corridors'])}_len_{int(s['max_length'])}_{s['mode']}"


def _infer_model_name_from_path(path: str) -> str:
    try:
        abs_path = os.path.abspath(path)
        base = os.path.basename(abs_path.rstrip("/"))
        if base.startswith("checkpoint_"):
            abs_path = os.path.dirname(abs_path)
            base = os.path.basename(abs_path.rstrip("/"))
        candidate = base.split("_", 1)[0] if "_" in base else base
        if not candidate:
            candidate = os.path.basename(os.path.dirname(abs_path)) or "unknown"
        return candidate
    except Exception:
        return "unknown"


def _register_env_once() -> None:
    try:
        register_env("endless-tmaze-v0", lambda config: EndlessTMazeGym(config, seed=None))
    except Exception:
        pass


def _extract_metrics(results: Dict[str, Any]) -> Tuple[Optional[float], Optional[float], Optional[List[float]]]:
    eval_results = results.get("evaluation", results)
    env_runners_results = eval_results.get("env_runners", eval_results)

    mean_reward = env_runners_results.get("episode_reward_mean")
    if mean_reward is None:
        mean_reward = eval_results.get("episode_reward_mean")
        if mean_reward is None:
            mean_reward = results.get("episode_reward_mean")

    custom_metrics = env_runners_results.get("custom_metrics", {})
    success_list = custom_metrics.get("success") if isinstance(custom_metrics, dict) else None

    success_rate: Optional[float] = None
    if isinstance(success_list, list) and len(success_list) > 0:
        success_rate = float(np.mean(success_list))
    else:
        success_mean = custom_metrics.get("success_mean") if isinstance(custom_metrics, dict) else None
        if success_mean is None and isinstance(custom_metrics, dict):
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


def _scenario_to_env_config(s: Dict[str, Any]) -> Dict[str, Any]:
    mode = s["mode"]
    max_len = int(s["max_length"])
    min_len = 1 if mode == "fixed" else max_len // 2
    return {
        "lengths": {"mode": mode, "min": min_len, "max": max_len},
        "num_corridors": int(s["num_corridors"]),
        "penalty": -0.01,
        "goal_reward": 1.0,
    }


def _evaluate_checkpoint_for_env(
    checkpoint_dir: str,
    env_config: Dict[str, Any],
    episodes: int = 100,
    seeds: Optional[List[int]] = None,
    return_curve: bool = False,
    log_trajectories_dir: Optional[str] = None,
) -> Tuple[Optional[float], Optional[float], Optional[List[float]]]:
    try:
        agent = load_algorithm_from_checkpoint_with_shims(
            checkpoint_dir,
            overrides={
                "num_env_runners": 0,
                "num_workers": 0,
                "evaluation_num_env_runners": 0,
                "evaluation_num_workers": 0,
                "create_env_on_local_worker": True,
            },
        )
    except Exception:
        agent = load_algorithm_from_checkpoint_with_shims(checkpoint_dir, overrides=None)

    if hasattr(agent.config, "_is_frozen"):
        agent.config._is_frozen = False

    try:
        agent.config.env = "endless-tmaze-v0"
    except Exception:
        pass
    try:
        agent.config.env_config = env_config
    except Exception:
        pass

    for key in (
        "num_env_runners",
        "num_workers",
        "evaluation_num_env_runners",
        "evaluation_num_workers",
    ):
        try:
            setattr(agent.config, key, 0)
        except Exception:
            pass
    try:
        agent.config.create_env_on_local_worker = True
    except Exception:
        pass

    try:
        workerset = getattr(agent, "workers", None)
        if workerset is not None and hasattr(workerset, "remote_workers"):
            for rw in workerset.remote_workers():
                try:
                    rw.__ray_terminate__.remote()
                except Exception:
                    pass
            try:
                workerset._remote_workers = []  # type: ignore[attr-defined]
            except Exception:
                pass
    except Exception:
        pass

    try:
        print(f"[DEBUG] Manual eval with env_config={env_config}", flush=True)
        episode_rewards: List[float] = []
        episode_success: List[float] = []

        policy = agent.get_policy()
        episode_timesteps: List[int] = []

        total_up_turns = 0
        total_down_turns = 0
        total_turns = 0

        want_curve = bool(return_curve or log_trajectories_dir)
        per_episode_series: List[List[float]] = []
        max_series_len = 0

        if log_trajectories_dir:
            try:
                os.makedirs(log_trajectories_dir, exist_ok=True)
            except Exception:
                pass

        effective_seeds = (seeds or VALIDATION_EPISODE_SEEDS)[: int(episodes)]

        from environments.endless_tmaze_env import EndlessTMazeGym
        for ep_idx in range(int(episodes)):
            ep_seed = effective_seeds[ep_idx] if ep_idx < len(effective_seeds) else None
            env = EndlessTMazeGym(env_config=env_config, seed=ep_seed)
            obs, _ = env.reset()

            try:
                hints = env._base_env.hints
                up_count = sum(1 for h in hints if h == -1)
                down_count = sum(1 for h in hints if h == 1)
                total_up_turns += up_count
                total_down_turns += down_count
                total_turns += len(hints)
            except Exception:
                pass

            done = False
            truncated = False
            ep_rew = 0.0
            last_info: Dict[str, Any] = {}
            try:
                state = policy.get_initial_state()
            except Exception:
                state = []

            ep_series: List[float] = []
            cumulative_success = 0.0
            t = 0

            ep_traj_file = None
            if log_trajectories_dir:
                try:
                    ep_traj_file = open(os.path.join(log_trajectories_dir, f"episode-{ep_idx+1:03d}.txt"), "w")
                    ep_traj_file.write(f"seed={ep_seed}\n")
                    ep_traj_file.write(f"env_config={json.dumps(env_config)}\n")
                    ep_traj_file.write("timestep,obs0,obs1,obs2,action,reward\n")
                except Exception:
                    ep_traj_file = None

            while not (done or truncated):
                t += 1
                action, state, _ = policy.compute_single_action(
                    obs, state=state, explore=False
                )
                prev_obs = obs
                obs, r, done, truncated, info = env.step(action)
                ep_rew += float(r)
                last_info = info

                if ep_traj_file is not None:
                    try:
                        ep_traj_file.write(
                            f"{t},{float(prev_obs[0]):.6f},{float(prev_obs[1]):.6f},{float(prev_obs[2]):.6f},{int(action)},{float(r):.6f}\n"
                        )
                    except Exception:
                        pass

                if want_curve:
                    try:
                        goal_reward = float(env._base_env.goal_reward)
                    except Exception:
                        goal_reward = 1.0
                    if float(r) >= goal_reward - 1e-9:
                        cumulative_success += 1.0
                    ep_series.append(cumulative_success)

            if ep_traj_file is not None:
                try:
                    ep_traj_file.close()
                except Exception:
                    pass

            episode_rewards.append(ep_rew)
            succ = float(last_info.get("success", 0.0)) if isinstance(last_info, dict) else 0.0
            episode_success.append(succ)
            timesteps = t
            episode_timesteps.append(timesteps)

            if want_curve:
                per_episode_series.append(ep_series)
                if len(ep_series) > max_series_len:
                    max_series_len = len(ep_series)

            try:
                print(f"[EVAL SUMMARY] episode={ep_idx+1}/{episodes}, reward={ep_rew:.3f}, success={succ}, timesteps={timesteps}", flush=True)
            except Exception:
                pass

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

        try:
            if total_turns > 0:
                up_ratio = total_up_turns / total_turns
                down_ratio = total_down_turns / total_turns
                print(
                    f"[TURNS STATS] total_episodes={episodes}, total_turns={total_turns}, up_turns={total_up_turns} ({up_ratio:.2%}), down_turns={total_down_turns} ({down_ratio:.2%})",
                    flush=True,
                )
        except Exception:
            pass

        avg_curve: Optional[List[float]] = None
        if want_curve and max_series_len > 0:
            num_eps = max(1, int(episodes))
            avg_curve = []
            for idx in range(max_series_len):
                acc = 0.0
                for series in per_episode_series:
                    if idx < len(series):
                        acc += series[idx]
                    else:
                        acc += series[-1] if series else 0.0
                avg_curve.append(acc / num_eps)

        return success_rate, mean_reward, (avg_curve if (return_curve or log_trajectories_dir) else None)
    except Exception as e_manual:
        print(f"[DEBUG] Eval failed: {e_manual}", flush=True)

    try:
        agent.stop()
    except Exception:
        pass
    try:
        del agent
    except Exception:
        pass
    return None, None, None


def _compute_corridor_scores_for_checkpoint(
    checkpoint_dir: str,
    env_config: Dict[str, Any],
    episodes: int = 100,
    seeds: Optional[List[int]] = None,
    num_corridors: Optional[int] = None,
) -> List[float]:
    try:
        agent = load_algorithm_from_checkpoint_with_shims(
            checkpoint_dir,
            overrides={
                "num_env_runners": 0,
                "num_workers": 0,
                "evaluation_num_env_runners": 0,
                "evaluation_num_workers": 0,
                "create_env_on_local_worker": True,
            },
        )
    except Exception:
        return []

    if hasattr(agent.config, "_is_frozen"):
        agent.config._is_frozen = False

    try:
        agent.config.env = "endless-tmaze-v0"
    except Exception:
        pass
    try:
        agent.config.env_config = env_config
    except Exception:
        pass

    for key in (
        "num_env_runners",
        "num_workers",
        "evaluation_num_env_runners",
        "evaluation_num_workers",
    ):
        try:
            setattr(agent.config, key, 0)
        except Exception:
            pass
    try:
        agent.config.create_env_on_local_worker = True
    except Exception:
        pass

    try:
        workerset = getattr(agent, "workers", None)
        if workerset is not None and hasattr(workerset, "remote_workers"):
            for rw in workerset.remote_workers():
                try:
                    rw.__ray_terminate__.remote()
                except Exception:
                    pass
            try:
                workerset._remote_workers = []  # type: ignore[attr-defined]
            except Exception:
                pass
    except Exception:
        pass

    try:
        policy = agent.get_policy()
        final_counts: List[int] = []
        effective_seeds = (seeds or VALIDATION_EPISODE_SEEDS)[: int(episodes)]

        from environments.endless_tmaze_env import EndlessTMazeGym
        for ep_idx in range(int(episodes)):
            ep_seed = effective_seeds[ep_idx] if ep_idx < len(effective_seeds) else None
            env = EndlessTMazeGym(env_config=env_config, seed=ep_seed)
            obs, _ = env.reset()
            done = False
            truncated = False
            try:
                state = policy.get_initial_state()
            except Exception:
                state = []
            cumulative_success = 0.0
            while not (done or truncated):
                action, state, _ = policy.compute_single_action(obs, state=state, explore=False)
                obs, r, done, truncated, _info = env.step(action)
                try:
                    goal_reward = float(env._base_env.goal_reward)
                except Exception:
                    goal_reward = 1.0
                if float(r) >= goal_reward - 1e-9:
                    cumulative_success += 1.0
            try:
                final_counts.append(int(cumulative_success))
            except Exception:
                try:
                    final_counts.append(int(round(cumulative_success)))
                except Exception:
                    final_counts.append(0)

        try:
            agent.stop()
        except Exception:
            pass
        del agent

        if num_corridors is None:
            num_corridors = max(final_counts) if final_counts else 0

        scores: List[float] = []
        if num_corridors and num_corridors > 0:
            total_eps = max(1, int(episodes))
            for k in range(1, int(num_corridors) + 1):
                cnt = sum(1 for c in final_counts if c >= k)
                scores.append(float(cnt) / float(total_eps))
        return scores
    except Exception:
        try:
            agent.stop()
        except Exception:
            pass
        try:
            del agent
        except Exception:
            pass
        return []


# -- CLI routines --

def run_evaluation():
    ray.init(ignore_reinit_error=True, logging_level=40)

    _register_env_once()

    try:
        _ = load_algorithm_from_checkpoint_with_shims(CHECKPOINT_PATH, overrides=None)
    except Exception as e:
        print(f"[ERROR] Preload failed for checkpoint {CHECKPOINT_PATH}: {e}", flush=True)
        ray.shutdown()
        return

    evaluation_env_config = {
        "lengths": {"mode": "uniform", "min": 1, "max": 10},
        "num_corridors": 10,
        "penalty": -0.01,
        "goal_reward": 1.0,
    }

    success_rate, mean_reward, _ = _evaluate_checkpoint_for_env(
        CHECKPOINT_PATH,
        evaluation_env_config,
        episodes=100,
        seeds=VALIDATION_EPISODE_SEEDS,
        return_curve=False,
        log_trajectories_dir=None,
    )

    print("\n" + "=" * 30)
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


def run_batch_validation(base_dir: str, corridor_csv_id: Optional[int] = None, only_scenario_id: Optional[int] = None) -> None:
    """
    Perform validation for multiple runs in base_dir. Each run contains multiple checkpoints.
    For each scenario in VALIDATION_ENV_CONFIGS, the best checkpoint is selected by success_rate
    (tie-breaker: mean_reward). Results across runs are saved to two CSVs:
      - dataframes/success_rate/<base_dir_name>_success_rate.csv
      - dataframes/mean_reward/<base_dir_name>_mean_reward.csv
    """
    ray.init(ignore_reinit_error=True, logging_level=40)
    _register_env_once()

    base_dir = os.path.abspath(base_dir)
    base_name = os.path.basename(base_dir.rstrip("/"))
    model_name = os.path.basename(os.path.dirname(base_dir.rstrip("/"))) or "unknown"
    root_sr = os.path.join("dataframes", model_name, "success_rate")
    root_mr = os.path.join("dataframes", model_name, "mean_reward")
    os.makedirs(root_sr, exist_ok=True)
    os.makedirs(root_mr, exist_ok=True)
    print(f"[Batch] Base dir: {base_dir}", flush=True)
    print(f"[Batch] Model name: {model_name}", flush=True)

    run_dirs = [
        os.path.join(base_dir, d)
        for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    ]
    run_dirs.sort()
    print(f"[Batch] Found {len(run_dirs)} run(s): {[os.path.basename(d) for d in run_dirs]}", flush=True)

    scenarios_to_process = [
        cfg for cfg in VALIDATION_ENV_CONFIGS
        if (only_scenario_id is None or int(cfg["id"]) == int(only_scenario_id))
    ]
    scenario_ids = [cfg["id"] for cfg in scenarios_to_process]

    table_sr: Dict[str, Dict[int, float]] = {}
    table_mr: Dict[str, Dict[int, float]] = {}
    scenario_to_run_curves: Dict[int, Dict[str, List[float]]] = {}
    corridor_scores_by_scenario: Dict[int, Dict[str, List[float]]] = {}

    for run_dir in run_dirs:
        run_name = os.path.basename(run_dir)
        ckpts = sorted(glob.glob(os.path.join(run_dir, "checkpoint_*")))
        ckpts = [p for p in ckpts if os.path.isdir(p)]
        if not ckpts:
            print(f"[Batch][{run_name}] Skip: no checkpoints found", flush=True)
            continue
        print(f"[Batch][{run_name}] {len(ckpts)} checkpoint(s) found: {[os.path.basename(c) for c in ckpts]}", flush=True)

        table_sr[run_name] = {}
        table_mr[run_name] = {}

        for scenario in scenarios_to_process:
            env_conf = _scenario_to_env_config(scenario)
            print(f"[Batch][{run_name}] Scenario id={scenario['id']} (mode={scenario['mode']}, max_len={scenario['max_length']}, num_corr={scenario['num_corridors']})", flush=True)

            best_sr: Optional[float] = None
            best_mr: Optional[float] = None
            best_ck_name: Optional[str] = None
            best_ck_path: Optional[str] = None

            for ck in ckpts:
                ck_name = os.path.basename(ck)
                print(f"  -> Evaluating checkpoint {ck_name} ...", flush=True)
                try:
                    sr, mr, _ = _evaluate_checkpoint_for_env(
                        ck,
                        env_conf,
                        episodes=100,
                        seeds=VALIDATION_EPISODE_SEEDS,
                        return_curve=False,
                        log_trajectories_dir=None,
                    )
                except Exception as e:
                    print(f"  !! Error: run={run_name}, ckpt={os.path.basename(ck)}, scenario_id={scenario['id']}: {e}", flush=True)
                    sr, mr = None, None
                print(f"     result: success_rate={(('%.6f' % sr) if sr is not None else 'NA')}, mean_reward={(('%.6f' % mr) if mr is not None else 'NA')}", flush=True)

                if sr is None and mr is None:
                    continue
                if best_sr is None:
                    best_sr, best_mr, best_ck_name, best_ck_path = sr, mr, ck_name, ck
                else:
                    if sr is not None and (best_sr is None or sr > best_sr):
                        best_sr, best_mr, best_ck_name, best_ck_path = sr, mr, ck_name, ck
                    elif sr is not None and best_sr is not None and abs(sr - best_sr) < 1e-12:
                        if mr is not None and (best_mr is None or mr > best_mr):
                            best_sr, best_mr, best_ck_name, best_ck_path = sr, mr, ck_name, ck

            table_sr[run_name][scenario["id"]] = float(best_sr) if best_sr is not None else float("nan")
            table_mr[run_name][scenario["id"]] = float(best_mr) if best_mr is not None else float("nan")
            print(f"[Batch][{run_name}] Best for scenario {scenario['id']}: ckpt={best_ck_name}, SR={(('%.6f' % best_sr) if best_sr is not None else 'NA')}, MR={(('%.6f' % best_mr) if best_mr is not None else 'NA')}", flush=True)

            # compute averaged cumulative corridors vs timestep for the best checkpoint; log trajectories
            try:
                scenario_to_run_curves.setdefault(scenario["id"], {})
                scenario_dir_name = _scenario_name(scenario)
                traj_dir = os.path.join(
                    "dataframes-cumulative",
                    "trajectories",
                    model_name,
                    scenario_dir_name,
                    run_name,
                    str(best_ck_name) if best_ck_name is not None else "",
                )
                _, _, curve = _evaluate_checkpoint_for_env(
                    best_ck_path if best_ck_path is not None else ckpts[0],
                    env_conf,
                    episodes=100,
                    seeds=VALIDATION_EPISODE_SEEDS,
                    return_curve=True,
                    log_trajectories_dir=traj_dir,
                )
                if curve is None:
                    curve = []
                scenario_to_run_curves[scenario["id"]][run_name] = curve
                print(f"[Batch][{run_name}] Stored curve for scenario {scenario['id']} (len={len(curve)})", flush=True)
            except Exception as e:
                print(f"  !! Curve/trajectory logging failed for run={run_name}, scenario_id={scenario['id']}: {e}", flush=True)

            # If requested, compute corridor score distribution for this scenario using the best checkpoint per run
            try:
                if corridor_csv_id is not None and int(scenario["id"]) == int(corridor_csv_id):
                    if best_ck_path is None and ckpts:
                        best_ck_path = ckpts[0]
                    if best_ck_path is not None:
                        scores = _compute_corridor_scores_for_checkpoint(
                            best_ck_path,
                            env_conf,
                            episodes=100,
                            seeds=VALIDATION_EPISODE_SEEDS,
                            num_corridors=int(scenario["num_corridors"]),
                        )
                        corridor_scores_by_scenario.setdefault(int(scenario["id"]), {})[run_name] = scores
                        print(f"[Batch][{run_name}] Stored corridor scores for scenario {scenario['id']} (len={len(scores)})", flush=True)
            except Exception as e:
                print(f"  !! Corridor scores failed for run={run_name}, scenario_id={scenario['id']}: {e}", flush=True)

    sr_path = os.path.join(root_sr, f"{base_name}_success_rate.csv")
    mr_path = os.path.join(root_mr, f"{base_name}_mean_reward.csv")

    with open(sr_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_name"] + scenario_ids)
        for run_name in sorted(table_sr.keys()):
            row = [run_name] + [
                ("" if np.isnan(table_sr[run_name].get(sid, float("nan"))) else f"{table_sr[run_name].get(sid):.6f}")
                for sid in scenario_ids
            ]
            writer.writerow(row)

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

    curves_root = os.path.join("dataframes-cumulative", "corridors", model_name)
    os.makedirs(curves_root, exist_ok=True)

    for scenario in scenarios_to_process:
        sid = scenario["id"]
        run_to_curve = scenario_to_run_curves.get(sid, {})
        if not run_to_curve:
            continue

        scenario_dir_name = _scenario_name(scenario)
        out_path = os.path.join(curves_root, f"{scenario_dir_name}_best_ckpt_corridors_vs_timestep.csv")

        run_names = sorted(run_to_curve.keys())
        max_len = 0
        for c in run_to_curve.values():
            if len(c) > max_len:
                max_len = len(c)

        with open(out_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["timestep"] + run_names)
            for t in range(1, max_len + 1):
                row = [t]
                for rn in run_names:
                    curve = run_to_curve.get(rn, [])
                    val = curve[t - 1] if (t - 1) < len(curve) else (curve[-1] if curve else 0.0)
                    row.append(f"{float(val):.6f}")
                writer.writerow(row)
        print(f"Saved: {out_path}", flush=True)

    if corridor_csv_id is not None:
        sid = int(corridor_csv_id)
        scenario = next((s for s in VALIDATION_ENV_CONFIGS if int(s["id"]) == sid), None)
        if scenario is not None:
            scenario_dir_name = _scenario_name(scenario)
            run_to_scores = corridor_scores_by_scenario.get(sid, {})
            run_names = sorted(run_to_scores.keys())
            out_path = os.path.join(curves_root, f"{scenario_dir_name}_corridor_scores.csv")
            with open(out_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["corridor"] + run_names)
                num_corr = int(scenario["num_corridors"])
                for k in range(1, num_corr + 1):
                    row = [k]
                    for rn in run_names:
                        scores = run_to_scores.get(rn, [])
                        val = scores[k - 1] if (k - 1) < len(scores) else 0.0
                        row.append(f"{float(val):.6f}")
                    writer.writerow(row)
            print(f"Saved: {out_path}", flush=True)

    ray.shutdown()


def main():
    parser = argparse.ArgumentParser(description="Evaluate RLlib checkpoints (single/batch)")
    parser.add_argument("--base_dir", type=str, default=None, help="Folder with multiple runs (each containing checkpoints)")
    parser.add_argument("--single_ckpt", type=str, default=None, help="Path to a single checkpoint (for one-off evaluation)")
    parser.add_argument("--corridor_csv_id", type=int, default=None, help="Scenario id to export per-corridor scores CSV for best checkpoint per run")
    parser.add_argument("--only_scenario_id", type=int, default=None, help="Run batch validation only for this scenario id")
    args = parser.parse_args()

    if args.base_dir:
        run_batch_validation(
            args.base_dir,
            corridor_csv_id=args.corridor_csv_id,
            only_scenario_id=args.only_scenario_id,
        )
    else:
        global CHECKPOINT_PATH
        if args.single_ckpt:
            CHECKPOINT_PATH = args.single_ckpt
        run_evaluation()


if __name__ == "__main__":
    # Keep env import lazy to avoid top-level issues in some Ray versions
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'environments'))
    from environments.endless_tmaze_env import EndlessTMazeGym  # noqa: F401
    main()
