import popgym
import ray
from ray.tune.registry import register_env
from torch import nn
import argparse
import os
import sys
from rllib_callbacks import NaNGuardCallback
import torch
import numpy as np
import random
import importlib.util
from ray.rllib.algorithms.algorithm import Algorithm

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'environments')))


def _get_env_spec():
    """Return env id/name, optional env_config, and obs dimension.

    - popgym: uses the existing id and obs_dim=128
    - endless_tmaze: registers local env with obs_dim=3
    - color_cube: registers local flattened env with computed obs_dim
    """
    if args.env_backend == "endless_tmaze":
        env_id = "endless-tmaze-v0"
        env_config = {
            "lengths": {
                "mode": args.lengths_mode,
                "min": args.lengths_min,
                "max": args.lengths_max,
            },
            "num_corridors": args.num_corridors,
            "penalty": args.penalty,
            "goal_reward": args.goal_reward,
        }
        obs_dim = 3

        # Register the environment if not already registered
        def _make_env(env_config_):
            # Dynamic import to support Ray worker processes
            environments_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "environments"))

            # Add the environments path to sys.path for this import
            import sys
            if environments_path not in sys.path:
                sys.path.insert(0, environments_path)

            try:
                from environments.endless_tmaze_env import EndlessTMazeGym

                # Preserve provided env_config keys; forward seed if present
                seed = env_config_.get("seed")
                return EndlessTMazeGym(env_config=env_config_, seed=seed)
            finally:
                # Clean up sys.path
                if environments_path in sys.path:
                    sys.path.remove(environments_path)

        try:
            # If already registered, this will raise; ignore and proceed
            register_env(env_id, _make_env)
        except Exception:
            pass

        return env_id, env_config, obs_dim

    if args.env_backend == "color_cube":
        env_id = "color-cube-flat-v0"
        env_config = {
            "num_cubes": args.cc_num_cubes,
            "grid_size": args.cc_grid_size,
            "num_subepisodes": args.cc_num_subepisodes,
            "teleport_chance": args.cc_teleport_chance,
            "distance_penalty": args.cc_distance_penalty,
            "not_pick_penalty": args.cc_not_pick_penalty,
            "max_steps": args.cc_max_steps,
        }
        # Vector layout length = 2 + num_colors + 3 * num_cubes; num_colors == num_cubes
        obs_dim = int(2 + 4 * env_config["num_cubes"])  # 2 + K + 3K = 2 + 4K

        def _make_env(env_config_):
            # Dynamic import to support filename with hyphen
            module_path = os.path.join(os.path.dirname(__file__), "..", "environments", "color-cube-env.py")
            spec = importlib.util.spec_from_file_location("color_cube_env_mod", module_path)
            mod = importlib.util.module_from_spec(spec)
            assert spec is not None and spec.loader is not None
            spec.loader.exec_module(mod)
            ColorCubeFlatEnv = getattr(mod, "ColorCubeFlatEnv")
            seed = env_config_.get("seed")
            return ColorCubeFlatEnv(env_config=env_config_, seed=seed)

        try:
            register_env(env_id, _make_env)
        except Exception:
            pass

        return env_id, env_config, obs_dim

    # Default: popgym
    return f"popgym-{args.env}-v0", None, 128


def config_gru():
    from popgym.baselines.ray_models.ray_gru import GRU

    # Optional model config printouts
    if bool(getattr(args, "debug_model", False)):
        print(GRU.MODEL_CONFIG)
        print(GRU.BASE_CONFIG)
    # How long the temporal window for backprop is
    # This doesn't need to be longer than 1024
    bptt_size = args.bptt
    env_id, env_config, obs_dim = _get_env_spec()
    config = {
        "model": {
            "max_seq_len": bptt_size,
            "custom_model": GRU,
            "custom_model_config": {
                # Override the hidden_size from BASE_CONFIG
                # The input and output sizes of the MLP feeding the memory model
                "preprocessor_input_size": obs_dim,
                "preprocessor_output_size": 64,
                "preprocessor": nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU()),
                # this is the size of the recurrent state in most cases
                "hidden_size": 256,
                # We should also change other parts of the architecture to use
                # this new hidden size
                # For the GRU, the output is of size hidden_size
                "postprocessor": nn.Sequential(nn.Linear(256, 64), nn.ReLU()),
                "postprocessor_output_size": 64,
                # Actor and critic networks
                "actor": nn.Linear(64, 64),
                "critic": nn.Linear(64, 64),
                # We can also override GRU-specific hyperparams
                "num_recurrent_layers": 1,
                "debug_mode": bool(getattr(args, "debug_model", False)),
                "debug_blowup_threshold": float(getattr(args, "debug_blowup_threshold", 1e6)),
            },
        },
        "num_gpus": args.fgpu,
        "num_workers": args.num_workers if args.num_workers is not None else 2,
        **({"num_envs_per_worker": args.num_envs_per_worker} if args.num_envs_per_worker is not None else {}),
        "grad_clip": 0.5,
        # The environment we are training on
        "env": env_id,
        **({"env_config": env_config} if env_config is not None else {}),
        # You probably don't want to change these values
        "rollout_fragment_length": bptt_size,
        "framework": "torch",
        "enable_rl_module_and_learner": False,
        "callbacks": NaNGuardCallback,
        "horizon": bptt_size,
        "batch_mode": "truncate_episodes",
        "num_sgd_iter": int(args.num_sgd_iters),
        "kl_coeff": 0.0,
        "kl_target": 0.01,
        "vf_loss_coeff": 0.5,
        "entropy_coeff": 0.001,
        # Evaluation: 100-episode validation with same env config, no exploration
        "evaluation_interval": int(args.eval_interval),
        "evaluation_duration": int(args.eval_duration),
        "evaluation_duration_unit": "episodes",
        "evaluation_num_env_runners": 1,
        "evaluation_parallel_to_training": bool(getattr(args, "eval_parallel", True)),
        # Use built-in evaluation; callbacks compute success_rate via episode infos
        "always_attach_evaluation_results": True,
        "keep_per_episode_custom_metrics": True,
        "evaluation_config": {
            **({"env_config": env_config} if env_config is not None else {}),
            "explore": False,
        },
        # Diagnostics/mitigations surfaced to callbacks
        "callbacks_config": {
            "mem_debug": bool(getattr(args, "mem_debug", False)),
            "empty_cache_interval": int(getattr(args, "empty_cache_interval", 0)),
        },
    }

    # Ensure PPO constraints:
    # - sgd_minibatch_size must be STRICTLY larger than max_seq_len for RNNs
    # - train_batch_size must be divisible by the per-round sample size
    # Derive sizes and enforce constraints
    batch_mult = args.batch_multiplier
    sgd = int(max(bptt_size * 8 * batch_mult, 64))
    max_len = int(config["model"]["max_seq_len"]) 
    if sgd <= max_len:
        sgd = max_len + 1
    tb = int(max(bptt_size * 64 * batch_mult, 512))
    if tb < sgd:
        tb = sgd
    # round up to nearest multiple of sgd
    if tb % sgd != 0:
        tb = ((tb + sgd - 1) // sgd) * sgd
    # also align with per-round sample size (num_workers * num_envs_per_worker * rollout_fragment_length)
    runners = int(config.get("num_env_runners", config.get("num_workers", 1)))
    envs_per = int(config.get("num_envs_per_env_runner", config.get("num_envs_per_worker", 1)))
    rfl = config.get("rollout_fragment_length", max_len)
    rfl = int(max_len if rfl == "auto" else rfl)
    per_round = max(1, runners * envs_per * rfl)
    if tb % per_round != 0:
        tb = ((tb + per_round - 1) // per_round) * per_round
    config["sgd_minibatch_size"] = int(sgd)
    config["minibatch_size"] = int(sgd)
    config["train_batch_size"] = int(tb)

    # Avoid multi-GPU sharding path that can yield empty device-batches on short episodes
    if args.env_backend == "endless_tmaze" or bool(getattr(args, "simple_optimizer", False)):
        config["simple_optimizer"] = True
        config["experimental"] = {"_validate_config": False}

    # Final sanity printout for critical sizes
    if bool(getattr(args, "debug_model", False)):
        print(
            f"[PPO cfg/gru] max_seq_len={config['model']['max_seq_len']} "
            f"sgd_minibatch_size={config['sgd_minibatch_size']} "
            f"train_batch_size={config['train_batch_size']} "
            f"rollout_fragment_length={config.get('rollout_fragment_length')} "
            f"batch_mode={config.get('batch_mode')} "
            f"num_workers={config.get('num_workers')}"
        )

    return config


def config_ffm():
    from popgym.baselines.ray_models.ray_ffm import RayFFM

    # Optional model config printouts
    if bool(getattr(args, "debug_model", False)):
        print(RayFFM.MODEL_CONFIG)
        print(RayFFM.BASE_CONFIG)
    # How long the temporal window for backprop is
    # This doesn't need to be longer than 1024
    bptt_size = args.bptt
    env_id, env_config, obs_dim = _get_env_spec()
    config = {
        "model": {
            "max_seq_len": bptt_size,
            "custom_model": RayFFM,
            "custom_model_config": {
                # Override the hidden_size from BASE_CONFIG
                # The input and output sizes of the MLP feeding the memory model
                "preprocessor_input_size": obs_dim,
                "preprocessor_output_size": 64,
                "preprocessor": nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU()),
                # this is the size of the recurrent state in most cases
                "hidden_size": 128,
                # We should also change other parts of the architecture to use
                # this new hidden size
                # For the FFM, the output is of size hidden_size
                "mem_size": args.m,
                "post_size": args.post_size,
                "postprocessor": nn.Sequential(nn.Linear(args.post_size, 64), nn.ReLU()),
                "postprocessor_output_size": 64,
                # Actor and critic networks
                "actor": nn.Linear(64, 64),
                "critic": nn.Linear(64, 64),
                # We can also override FFM-specific hyperparams
                "num_recurrent_layers": 1,
                "debug_mode": bool(getattr(args, "debug_model", False)),
                "debug_blowup_threshold": float(getattr(args, "debug_blowup_threshold", 1e6)),
            },
        },
        "num_gpus": args.fgpu,
        "num_workers": args.num_workers if args.num_workers is not None else 8,
        **({"num_envs_per_worker": args.num_envs_per_worker} if args.num_envs_per_worker is not None else {}),
        #"grad_clip": 0.5,
        # The environment we are training on
        "env": env_id,
        **({"env_config": env_config} if env_config is not None else {}),
        # You probably don't want to change these values
        "rollout_fragment_length": bptt_size,
        "framework": "torch",
        "enable_rl_module_and_learner": False,
        "callbacks": NaNGuardCallback,
        "horizon": bptt_size,
        "batch_mode": "truncate_episodes",
        "num_sgd_iter": int(args.num_sgd_iters),
        "kl_coeff": 0.0,
        "kl_target": 0.01,
        "vf_loss_coeff": 0.5,
        "entropy_coeff": 0.001,
        # Evaluation: 100-episode validation with same env config, no exploration
        "evaluation_interval": int(args.eval_interval),
        "evaluation_duration": int(args.eval_duration),
        "evaluation_duration_unit": "episodes",
        "evaluation_num_env_runners": 1,
        "evaluation_parallel_to_training": bool(getattr(args, "eval_parallel", True)),
        # Use built-in evaluation; callbacks compute success_rate via episode infos
        "always_attach_evaluation_results": True,
        "keep_per_episode_custom_metrics": True,
        "evaluation_config": {
            **({"env_config": env_config} if env_config is not None else {}),
            "explore": False,
        },
        # Diagnostics/mitigations surfaced to callbacks
        "callbacks_config": {
            "mem_debug": bool(getattr(args, "mem_debug", False)),
            "empty_cache_interval": int(getattr(args, "empty_cache_interval", 0)),
        },
    }

    # Ensure PPO constraints:
    # - sgd_minibatch_size must be STRICTLY larger than max_seq_len for RNNs
    # - train_batch_size must be divisible by the per-round sample size
    # Derive sizes and enforce constraints
    batch_mult = args.batch_multiplier
    sgd = int(max(bptt_size * 8 * batch_mult, 64))
    max_len = int(config["model"]["max_seq_len"]) 
    if sgd <= max_len:
        sgd = max_len + 1
    tb = int(max(bptt_size * 64 * batch_mult, 512))
    if tb < sgd:
        tb = sgd
    if tb % sgd != 0:
        tb = ((tb + sgd - 1) // sgd) * sgd
    # also align with per-round sample size (num_workers * num_envs_per_worker * rollout_fragment_length)
    runners = int(config.get("num_env_runners", config.get("num_workers", 1)))
    envs_per = int(config.get("num_envs_per_env_runner", config.get("num_envs_per_worker", 1)))
    rfl = config.get("rollout_fragment_length", max_len)
    rfl = int(max_len if rfl == "auto" else rfl)
    per_round = max(1, runners * envs_per * rfl)
    if tb % per_round != 0:
        tb = ((tb + per_round - 1) // per_round) * per_round
    config["sgd_minibatch_size"] = int(sgd)
    config["minibatch_size"] = int(sgd)
    config["train_batch_size"] = int(tb)

    # Avoid multi-GPU sharding path that can yield empty device-batches on short episodes
    if args.env_backend == "endless_tmaze" or bool(getattr(args, "simple_optimizer", False)):
        config["simple_optimizer"] = True
        config["experimental"] = {"_validate_config": False}

    if bool(getattr(args, "debug_model", False)):
        print(
            f"[PPO cfg/ffm] max_seq_len={config['model']['max_seq_len']} "
            f"sgd_minibatch_size={config['sgd_minibatch_size']} "
            f"train_batch_size={config['train_batch_size']} "
            f"rollout_fragment_length={config.get('rollout_fragment_length')} "
            f"batch_mode={config.get('batch_mode')} "
            f"num_workers={config.get('num_workers')}"
        )

    return config

	
def config_shm():
    from popgym.baselines.ray_models.ray_shm import SHMAgent

    # Optional model config printouts
    if bool(getattr(args, "debug_model", False)):
        print(SHMAgent.MODEL_CONFIG)
        print(SHMAgent.BASE_CONFIG)
    # How long the temporal window for backprop is
    # This doesn't need to be longer than 1024

    bptt_size = args.bptt
    env_id, env_config, obs_dim = _get_env_spec()
    config = {
        "model": {
            "max_seq_len": bptt_size,
            "custom_model": SHMAgent,
            "custom_model_config": {
                # Override the hidden_size from BASE_CONFIG
                # The input and output sizes of the MLP feeding the memory model
                "preprocessor_input_size": obs_dim,
                "preprocessor_output_size": 64,
                "preprocessor": nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU()),
                "preprocessor2": nn.Sequential(nn.Linear(obs_dim, 64), nn.ReLU()),
                # this is the size of the recurrent state in most cases
                "hidden_size": args.h,
                # We should also change other parts of the architecture to use
                # this new hidden size
                "embedding_size": obs_dim,
                "mem_size": args.m,
                "post_size": args.post_size,
                "postprocessor": nn.Sequential(nn.Linear(args.post_size, 64), nn.ReLU()),
                "postprocessor_output_size": 64,
                # Actor and critic networks
                "actor": nn.Linear(64, 64),
                "critic": nn.Linear(64, 64),
                "debug_mode": bool(getattr(args, "debug_model", False)),
                "debug_blowup_threshold": float(getattr(args, "debug_blowup_threshold", 1e6)),
            },
        },
        "num_gpus": args.fgpu,
        "num_workers": args.num_workers if args.num_workers is not None else 12,
        **({"num_envs_per_worker": args.num_envs_per_worker} if args.num_envs_per_worker is not None else {}),
        #"grad_clip": 0.5,
        # The environment we are training on
        "env": env_id,
        **({"env_config": env_config} if env_config is not None else {}),
        # You probably don't want to change these values
        "rollout_fragment_length": bptt_size,
        "framework": "torch",
        "enable_rl_module_and_learner": False,
        "callbacks": NaNGuardCallback,
        "horizon": bptt_size,
        "batch_mode": "truncate_episodes",
        "num_sgd_iter": int(args.num_sgd_iters),
        "kl_coeff": 0.0,
        "kl_target": 0.01,
        "vf_loss_coeff": 0.5,
        "entropy_coeff": 0.001,
        # Evaluation: 100-episode validation with same env config, no exploration
        "evaluation_interval": int(args.eval_interval),
        "evaluation_duration": int(args.eval_duration),
        "evaluation_duration_unit": "episodes",
        "evaluation_num_env_runners": 1,
        "evaluation_parallel_to_training": bool(getattr(args, "eval_parallel", True)),
        # Use built-in evaluation; callbacks compute success_rate via episode infos
        "always_attach_evaluation_results": True,
        "keep_per_episode_custom_metrics": True,
        "evaluation_config": {
            **({"env_config": env_config} if env_config is not None else {}),
            "explore": False,
        },
        # Diagnostics/mitigations surfaced to callbacks
        "callbacks_config": {
            "mem_debug": bool(getattr(args, "mem_debug", False)),
            "empty_cache_interval": int(getattr(args, "empty_cache_interval", 0)),
        },
    }

    # Ensure PPO constraints:
    # - sgd_minibatch_size must be STRICTLY larger than max_seq_len for RNNs
    # - train_batch_size must be divisible by the per-round sample size
    # Derive sizes and enforce constraints
    batch_mult = args.batch_multiplier
    sgd = int(max(bptt_size * 8 * batch_mult, 64))
    max_len = int(config["model"]["max_seq_len"]) 
    if sgd <= max_len:
        sgd = max_len + 1
    tb = int(max(bptt_size * 64 * batch_mult, 512))
    if tb < sgd:
        tb = sgd
    if tb % sgd != 0:
        tb = ((tb + sgd - 1) // sgd) * sgd
    # also align with per-round sample size (num_workers * num_envs_per_worker * rollout_fragment_length)
    runners = int(config.get("num_env_runners", config.get("num_workers", 1)))
    envs_per = int(config.get("num_envs_per_env_runner", config.get("num_envs_per_worker", 1)))
    rfl = config.get("rollout_fragment_length", max_len)
    rfl = int(max_len if rfl == "auto" else rfl)
    per_round = max(1, runners * envs_per * rfl)
    if tb % per_round != 0:
        tb = ((tb + per_round - 1) // per_round) * per_round
    config["sgd_minibatch_size"] = int(sgd)
    config["minibatch_size"] = int(sgd)
    config["train_batch_size"] = int(tb)

    # Avoid multi-GPU sharding path that can yield empty device-batches on short episodes
    if args.env_backend == "endless_tmaze" or bool(getattr(args, "simple_optimizer", False)):
        config["simple_optimizer"] = True
        config["experimental"] = {"_validate_config": False}

    if bool(getattr(args, "debug_model", False)):
        print(
            f"[PPO cfg/shm] max_seq_len={config['model']['max_seq_len']} "
            f"sgd_minibatch_size={config['sgd_minibatch_size']} "
            f"train_batch_size={config['train_batch_size']} "
            f"rollout_fragment_length={config.get('rollout_fragment_length')} "
            f"batch_mode={config.get('batch_mode')} "
            f"num_workers={config.get('num_workers')}"
        )

    return config


def config_mlp():
    from popgym.baselines.ray_models.ray_mlp import MLP

    # Optional model config printouts
    if bool(getattr(args, "debug_model", False)):
        print(MLP.MODEL_CONFIG)
    # Backprop window (kept for consistency with other configs)
    bptt_size = args.bptt
    env_id, env_config, obs_dim = _get_env_spec()
    config = {
        "model": {
            # No memory, but we still set max_seq_len for embedding windowing
            "max_seq_len": bptt_size,
            "custom_model": MLP,
            "custom_model_config": {
                # Pre/post nets around the core MLP as with other models
                "preprocessor_input_size": int(obs_dim),
                "preprocessor_output_size": 64,
                "preprocessor": nn.Sequential(nn.Linear(int(obs_dim), 64), nn.ReLU()),
                # Ensure embedding dims match feature_map output to allow additive pos enc
                "embedding_size": int(obs_dim),
                "hidden_size": 256,
                "postprocessor": nn.Sequential(nn.Linear(256, 64), nn.ReLU()),
                "postprocessor_output_size": 64,
                "actor": nn.Linear(64, 64),
                "critic": nn.Linear(64, 64),
                "debug_mode": bool(getattr(args, "debug_model", False)),
                "debug_blowup_threshold": float(getattr(args, "debug_blowup_threshold", 1e6)),
            },
        },
        "num_gpus": args.fgpu,
        "num_workers": args.num_workers if args.num_workers is not None else 2,
        **({"num_envs_per_worker": args.num_envs_per_worker} if args.num_envs_per_worker is not None else {}),
        #"grad_clip": 0.5,
        # The environment we are training on
        "env": env_id,
        **({"env_config": env_config} if env_config is not None else {}),
        # Rollouts/batching
        "rollout_fragment_length": bptt_size,
        "framework": "torch",
        "enable_rl_module_and_learner": False,
        "callbacks": NaNGuardCallback,
        "horizon": bptt_size,
        "batch_mode": "truncate_episodes",
        "num_sgd_iter": int(args.num_sgd_iters),
        "kl_coeff": 0.0,
        "kl_target": 0.01,
        "vf_loss_coeff": 0.5,
        "entropy_coeff": 0.001,
        # Evaluation: 100-episode validation with same env config, no exploration
        "evaluation_interval": int(args.eval_interval),
        "evaluation_duration": int(args.eval_duration),
        "evaluation_duration_unit": "episodes",
        "evaluation_num_env_runners": 1,
        "evaluation_parallel_to_training": bool(getattr(args, "eval_parallel", True)),
        # Use built-in evaluation; callbacks compute success_rate via episode infos
        "always_attach_evaluation_results": True,
        "keep_per_episode_custom_metrics": True,
        "evaluation_config": {
            **({"env_config": env_config} if env_config is not None else {}),
            "explore": False,
        },
        # Diagnostics/mitigations surfaced to callbacks
        "callbacks_config": {
            "mem_debug": bool(getattr(args, "mem_debug", False)),
            "empty_cache_interval": int(getattr(args, "empty_cache_interval", 0)),
        },
    }

    # Derive batch sizes and enforce divisibility (no RNN constraint needed)
    batch_mult = args.batch_multiplier
    sgd = int(max(bptt_size * 8 * batch_mult, 64))
    tb = int(max(bptt_size * 64 * batch_mult, 512))
    if tb < sgd:
        tb = sgd
    if tb % sgd != 0:
        tb = ((tb + sgd - 1) // sgd) * sgd
    # also align with per-round sample size (num_workers * num_envs_per_worker * rollout_fragment_length)
    runners = int(config.get("num_env_runners", config.get("num_workers", 1)))
    envs_per = int(config.get("num_envs_per_env_runner", config.get("num_envs_per_worker", 1)))
    rfl = config.get("rollout_fragment_length", bptt_size)
    rfl = int(bptt_size if rfl == "auto" else rfl)
    per_round = max(1, runners * envs_per * rfl)
    if tb % per_round != 0:
        tb = ((tb + per_round - 1) // per_round) * per_round
    config["sgd_minibatch_size"] = int(sgd)
    config["minibatch_size"] = int(sgd)
    config["train_batch_size"] = int(tb)

    # Avoid multi-GPU sharding path that can yield empty device-batches on short episodes
    if args.env_backend == "endless_tmaze" or bool(getattr(args, "simple_optimizer", False)):
        config["simple_optimizer"] = True
        config["experimental"] = {"_validate_config": False}

    if bool(getattr(args, "debug_model", False)):
        print(
            f"[PPO cfg/mlp] sgd_minibatch_size={config['sgd_minibatch_size']} "
            f"train_batch_size={config['train_batch_size']} "
            f"rollout_fragment_length={config.get('rollout_fragment_length')} "
            f"batch_mode={config.get('batch_mode')} "
            f"num_workers={config.get('num_workers')}"
        )

    return config

def config_lstm():
    from popgym.baselines.ray_models.ray_lstm import LSTM

    if bool(getattr(args, "debug_model", False)):
        print(LSTM.MODEL_CONFIG)
    # Backprop window (kept for consistency with other configs)
    bptt_size = args.bptt
    env_id, env_config, obs_dim = _get_env_spec()
    config = {
        "model": {
            "max_seq_len": bptt_size,
            "custom_model": LSTM,
            "custom_model_config": {
                "preprocessor_input_size": int(obs_dim),
                "preprocessor_output_size": 64,
                "preprocessor": nn.Sequential(nn.Linear(int(obs_dim), 64), nn.ReLU()),
                # LSTM outputs hidden_size; post maps hidden_size -> 64
                "embedding_size": int(obs_dim),
                "hidden_size": int(args.h),
                "num_recurrent_layers": int(args.layers),
                "postprocessor": nn.Sequential(nn.Linear(int(args.h), 64), nn.ReLU()),
                "postprocessor_output_size": 64,
                "actor": nn.Linear(64, 64),
                "critic": nn.Linear(64, 64),
                "debug_mode": bool(getattr(args, "debug_model", False)),
                "debug_blowup_threshold": float(getattr(args, "debug_blowup_threshold", 1e6)),
            },
        },
        "num_gpus": args.fgpu,
        "num_workers": args.num_workers if args.num_workers is not None else 2,
        **({"num_envs_per_worker": args.num_envs_per_worker} if args.num_envs_per_worker is not None else {}),
        #"grad_clip": 0.5,
        # The environment we are training on
        "env": env_id,
        **({"env_config": env_config} if env_config is not None else {}),
        # Rollouts/batching
        "rollout_fragment_length": bptt_size,
        "framework": "torch",
        "enable_rl_module_and_learner": False,
        "callbacks": NaNGuardCallback,
        "horizon": bptt_size,
        "batch_mode": "truncate_episodes",
        "num_sgd_iter": int(args.num_sgd_iters),
        "kl_coeff": 0.0,
        "kl_target": 0.01,
        "vf_loss_coeff": 0.5,
        "entropy_coeff": 0.001,
        # Evaluation: 100-episode validation with same env config, no exploration
        "evaluation_interval": int(args.eval_interval),
        "evaluation_duration": int(args.eval_duration),
        "evaluation_duration_unit": "episodes",
        "evaluation_num_env_runners": 1,
        "evaluation_parallel_to_training": bool(getattr(args, "eval_parallel", True)),
        # Use built-in evaluation; callbacks compute success_rate via episode infos
        "always_attach_evaluation_results": True,
        "keep_per_episode_custom_metrics": True,
        "evaluation_config": {
            **({"env_config": env_config} if env_config is not None else {}),
            "explore": False,
        },
        # Diagnostics/mitigations surfaced to callbacks
        "callbacks_config": {
            "mem_debug": bool(getattr(args, "mem_debug", False)),
            "empty_cache_interval": int(getattr(args, "empty_cache_interval", 0)),
        },
    }
    # Ensure PPO constraints consistent with GRU/FFM
    batch_mult = args.batch_multiplier
    sgd = int(max(bptt_size * 8 * batch_mult, 64))
    max_len = int(config["model"]["max_seq_len"])
    if sgd <= max_len:
        sgd = max_len + 1
    tb = int(max(bptt_size * 64 * batch_mult, 512))
    if tb < sgd:
        tb = sgd
    if tb % sgd != 0:
        tb = ((tb + sgd - 1) // sgd) * sgd
    runners = int(config.get("num_env_runners", config.get("num_workers", 1)))
    envs_per = int(config.get("num_envs_per_env_runner", config.get("num_envs_per_worker", 1)))
    rfl = config.get("rollout_fragment_length", max_len)
    rfl = int(max_len if rfl == "auto" else rfl)
    per_round = max(1, runners * envs_per * rfl)
    if tb % per_round != 0:
        tb = ((tb + per_round - 1) // per_round) * per_round
    config["sgd_minibatch_size"] = int(sgd)
    config["minibatch_size"] = int(sgd)
    config["train_batch_size"] = int(tb)

    if args.env_backend == "endless_tmaze" or bool(getattr(args, "simple_optimizer", False)):
        config["simple_optimizer"] = True
        config["experimental"] = {"_validate_config": False}
    return config


def config_rnn():
    from popgym.baselines.ray_models.ray_rnn import RNN

    if bool(getattr(args, "debug_model", False)):
        print(RNN.MODEL_CONFIG)
    # Backprop window (kept for consistency with other configs)
    bptt_size = args.bptt
    env_id, env_config, obs_dim = _get_env_spec()
    config = {
        "model": {
            "max_seq_len": bptt_size,
            "custom_model": RNN,
            "custom_model_config": {
                "preprocessor_input_size": int(obs_dim),
                "preprocessor_output_size": 64,
                "preprocessor": nn.Sequential(nn.Linear(int(obs_dim), 64), nn.ReLU()),
                # RNN outputs hidden_size; post maps hidden_size -> 64
                "embedding_size": int(obs_dim),
                "hidden_size": int(args.h),
                "num_recurrent_layers": int(args.layers),
                "postprocessor": nn.Sequential(nn.Linear(int(args.h), 64), nn.ReLU()),
                "postprocessor_output_size": 64,
                "actor": nn.Linear(64, 64),
                "critic": nn.Linear(64, 64),
                "debug_mode": bool(getattr(args, "debug_model", False)),
                "debug_blowup_threshold": float(getattr(args, "debug_blowup_threshold", 1e6)),
            },
        },
        "num_gpus": args.fgpu,
        "num_workers": args.num_workers if args.num_workers is not None else 2,
        **({"num_envs_per_worker": args.num_envs_per_worker} if args.num_envs_per_worker is not None else {}),
        #"grad_clip": 0.5,
        # The environment we are training on
        "env": env_id,
        **({"env_config": env_config} if env_config is not None else {}),
        # Rollouts/batching
        "rollout_fragment_length": bptt_size,
        "framework": "torch",
        "enable_rl_module_and_learner": False,
        "callbacks": NaNGuardCallback,
        "horizon": bptt_size,
        "batch_mode": "truncate_episodes",
        "num_sgd_iter": int(args.num_sgd_iters),
        "kl_coeff": 0.0,
        "kl_target": 0.01,
        "vf_loss_coeff": 0.5,
        "entropy_coeff": 0.001,
        # Evaluation: 100-episode validation with same env config, no exploration
        "evaluation_interval": int(args.eval_interval),
        "evaluation_duration": int(args.eval_duration),
        "evaluation_duration_unit": "episodes",
        "evaluation_num_env_runners": 1,
        "evaluation_parallel_to_training": bool(getattr(args, "eval_parallel", True)),
        # Use built-in evaluation; callbacks compute success_rate via episode infos
        "always_attach_evaluation_results": True,
        "keep_per_episode_custom_metrics": True,
        "evaluation_config": {
            **({"env_config": env_config} if env_config is not None else {}),
            "explore": False,
        },
        # Diagnostics/mitigations surfaced to callbacks
        "callbacks_config": {
            "mem_debug": bool(getattr(args, "mem_debug", False)),
            "empty_cache_interval": int(getattr(args, "empty_cache_interval", 0)),
        },
    }
    # Ensure PPO constraints consistent with GRU/FFM/LSTM
    batch_mult = args.batch_multiplier
    sgd = int(max(bptt_size * 8 * batch_mult, 64))
    max_len = int(config["model"]["max_seq_len"])
    if sgd <= max_len:
        sgd = max_len + 1
    tb = int(max(bptt_size * 64 * batch_mult, 512))
    if tb < sgd:
        tb = sgd
    if tb % sgd != 0:
        tb = ((tb + sgd - 1) // sgd) * sgd
    runners = int(config.get("num_env_runners", config.get("num_workers", 1)))
    envs_per = int(config.get("num_envs_per_env_runner", config.get("num_envs_per_worker", 1)))
    rfl = config.get("rollout_fragment_length", max_len)
    rfl = int(max_len if rfl == "auto" else rfl)
    per_round = max(1, runners * envs_per * rfl)
    if tb % per_round != 0:
        tb = ((tb + per_round - 1) // per_round) * per_round
    config["sgd_minibatch_size"] = int(sgd)
    config["minibatch_size"] = int(sgd)
    config["train_batch_size"] = int(tb)

    if args.env_backend == "endless_tmaze" or bool(getattr(args, "simple_optimizer", False)):
        config["simple_optimizer"] = True
        config["experimental"] = {"_validate_config": False}
    return config
def trial_dirname_creator(trial):
    """Creates a descriptive directory name for each trial."""
    if trial.config.get("env") == "endless-tmaze-v0":
        env_config = trial.config["env_config"]
        name = (
            f"cor_{env_config['num_corridors']}_"
            f"len_{env_config['lengths']['max']}_"
            f"{env_config['lengths']['mode']}"
        )
    elif trial.config.get("env") == "color-cube-flat-v0":
        env_config = trial.config["env_config"]
        name = (
            f"cc_cubes_{env_config['num_cubes']}_"
            f"grid_{env_config['grid_size']}_"
            f"subs_{env_config['num_subepisodes']}"
        )
    else:
        # For popgym, env is a string like 'popgym-AutoencodeEasy-v0'
        env_name = trial.config.get("env", "unknown_env")
        name = env_name.replace("popgym-", "").replace("-v0", "")
    
    # trial.trial_index is deprecated; parse the index from trial_id
    run_index = int(trial.trial_id.split('_')[-1])
    return f"{name}_run_{run_index}"


    # No custom_eval_function; callbacks will log success metrics


if __name__ == '__main__':
    
    parser = argparse.ArgumentParser(description='Unified Popgym Benchmark')

    # basic config
    parser.add_argument('--env', type=str,  default='AutoencodeEasy')
    parser.add_argument('--model', type=str,  default='shm', choices=['gru', 'ffm', 'shm', 'mlp', 'lstm', 'rnn'])
    parser.add_argument('--nrun', type=int,  default=3)
    parser.add_argument('--bscale', type=float,  default=0.125)
    parser.add_argument('--h', type=int,  default=512)  # hidden size
    parser.add_argument('--layers', type=int,  default=1)  # recurrent layers
    parser.add_argument('--m', type=int,  default=128)  # H in the paper
    parser.add_argument('--gpu', type=int,  default=1)
    parser.add_argument('--post_size', type=int,  default=1024)
    parser.add_argument('--bptt', type=int, default=1024, help='max_seq_len / backprop-through-time window')
    
    # Memory optimization parameters
    parser.add_argument('--batch-multiplier', dest='batch_multiplier', type=float, default=1.0,
                        help='Multiplier for batch sizes (reduce to <1.0 to save memory)')
    parser.add_argument('--num-workers', dest='num_workers', type=int, default=None,
                        help='Override number of workers (default: model-specific)')
    parser.add_argument('--max-concurrent-trials', dest='max_concurrent_trials', type=int, default=None,
                        help='Limit concurrent trials to avoid OOM (default: all run in parallel)')

    # env backend switch: "popgym" (default), "endless_tmaze", or "color_cube"
    parser.add_argument('--env-backend', dest='env_backend', type=str, default='popgym', 
                        choices=['popgym', 'endless_tmaze', 'color_cube'])

    # endless_tmaze specific kwargs (ignored for other backends)
    parser.add_argument('--lengths-mode', dest='lengths_mode', type=str, default='fixed', 
                        choices=['fixed', 'uniform'])
    parser.add_argument('--lengths-min', dest='lengths_min', type=int, default=1)
    parser.add_argument('--lengths-max', dest='lengths_max', type=int, default=10)
    parser.add_argument('--num-corridors', dest='num_corridors', type=int, default=1)
    parser.add_argument('--penalty', dest='penalty', type=float, default=0.0)
    parser.add_argument('--goal-reward', dest='goal_reward', type=float, default=1.0)

    # color_cube specific kwargs (ignored for other backends)
    parser.add_argument('--cc-num-cubes', dest='cc_num_cubes', type=int, default=4)
    parser.add_argument('--cc-grid-size', dest='cc_grid_size', type=int, default=5)
    parser.add_argument('--cc-num-subepisodes', dest='cc_num_subepisodes', type=int, default=10)
    parser.add_argument('--cc-teleport-chance', dest='cc_teleport_chance', type=float, default=0.3)
    parser.add_argument('--cc-distance-penalty', dest='cc_distance_penalty', type=float, default=-0.01)
    parser.add_argument('--cc-not-pick-penalty', dest='cc_not_pick_penalty', type=float, default=-0.1)
    parser.add_argument('--cc-max-steps', dest='cc_max_steps', type=int, default=150)

    # Debug options
    parser.add_argument('--debug-nan', dest='debug_nan', action='store_true', 
                        help='Enable autograd anomaly detection for NaN backtraces')
    parser.add_argument('--debug-model', dest='debug_model', action='store_true', 
                        help='Enable model internal blowup checks')
    parser.add_argument('--debug-blowup-threshold', dest='debug_blowup_threshold', type=float, default=1e6, 
                        help='Threshold for max |tensor| to trigger blowup')

    # Evaluation controls
    parser.add_argument('--eval-interval', dest='eval_interval', type=int, default=5,
                        help='Run evaluation every N training iterations')
    parser.add_argument('--eval-duration', dest='eval_duration', type=int, default=10,
                        help='Number of evaluation episodes when evaluation runs')
    try:
        # Python 3.9+: provides --eval-parallel / --no-eval-parallel toggles
        parser.add_argument('--eval-parallel', dest='eval_parallel', default=True,
                            action=argparse.BooleanOptionalAction,
                            help='Run evaluation in parallel to training')
    except Exception:
        parser.add_argument('--eval-parallel', dest='eval_parallel', action='store_true',
                            help='Run evaluation in parallel to training (default True)')
        # If flag not provided, assume True for backward compat
        setattr(argparse.Namespace, 'eval_parallel', True)

    # Optimizer/runtime knobs
    parser.add_argument('--num-envs-per-worker', dest='num_envs_per_worker', type=int, default=None,
                        help='Vectorized envs per worker to trade workers for envs')
    parser.add_argument('--num-sgd-iters', dest='num_sgd_iters', type=int, default=6,
                        help='Number of PPO SGD passes per iteration')
    try:
        parser.add_argument('--simple-optimizer', dest='simple_optimizer', default=True,
                            action=argparse.BooleanOptionalAction,
                            help='Use simple (non-tower) optimizer to lower GPU memory use')
    except Exception:
        parser.add_argument('--simple-optimizer', dest='simple_optimizer', action='store_true',
                            help='Use simple (non-tower) optimizer to lower GPU memory use (default True)')

    # Memory diagnostics/mitigation
    parser.add_argument('--mem-debug', dest='mem_debug', action='store_true',
                        help='Log GPU memory on each training iteration')
    parser.add_argument('--empty-cache-interval', dest='empty_cache_interval', type=int, default=0,
                        help='If >0, call torch.cuda.empty_cache() every N iterations (driver)')

    # Fractional GPU override per trial
    parser.add_argument('--fgpu-frac', dest='fgpu_frac', type=float, default=None,
                        help='Override computed fractional GPU per trial (0..1)')

    args = parser.parse_args()

    # Decide GPU usage BEFORE building config so it propagates into RLlib settings
    if args.fgpu_frac is not None:
        args.fgpu = float(max(0.0, min(1.0, args.fgpu_frac)))
    else:
        args.fgpu = (1.0 - 0.001) / max(1, args.nrun)
    ngpu = 1
    if args.gpu == 0 or not torch.cuda.is_available():
        args.fgpu = 0
        ngpu = 0

    # Concise args printout
    print(
        f"Args(env={args.env}, model={args.model}, nrun={args.nrun}, bptt={args.bptt}, fgpu={args.fgpu:.3f}, backend={args.env_backend})"
    )
    if args.debug_nan:
        torch.autograd.set_detect_anomaly(True)

    # Inject custom evaluation function into all model configs
    # Select config based on model
    if args.model == "gru":
        config = config_gru()
    elif args.model == "ffm":
        config = config_ffm()
    elif args.model == "shm":
        config = config_shm()
    elif args.model == "mlp":
        config = config_mlp()
    elif args.model == "lstm":
        config = config_lstm()
    elif args.model == "rnn":
        config = config_rnn()
    else:
        raise ValueError(f"Unknown model: {args.model}")

    # Ensure built-in evaluation runs 100 episodes when scheduled
    config["evaluation_duration"] = 100

    ray.init(
        ignore_reinit_error=True,
        num_cpus=16,
        num_gpus=ngpu,
        dashboard_host="0.0.0.0",
        dashboard_port=9999,
        runtime_env={
            "env_vars": {
                # Mitigate fragmentation for large, long-lived graphs
                "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            }
        },
    )

    # Determine correct environment name for storage path
    if args.env_backend == "endless_tmaze":
        env_name = "endless_tmaze"
    elif args.env_backend == "color_cube":
        env_name = "color_cube"
    else:
        env_name = args.env

    # Use relative path from project root
    storage_path = f"file://{os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'results', env_name, args.model))}"
    print(f"Results dir: {storage_path}")

    # Configure max concurrent trials to avoid OOM
    tune_config = {}
    if args.max_concurrent_trials is not None:
        tune_config["max_concurrent_trials"] = args.max_concurrent_trials
        print(f"Limiting concurrent trials to: {args.max_concurrent_trials}")

    # Use a safe default checkpoint key; success_mean appears only on eval iterations
    # We keep success_rate selection for FINAL stage where it's available
    analysis = ray.tune.run(
        "PPO",
        config=config,
        num_samples=args.nrun,
        stop={"timesteps_total": 2_000_000},
        storage_path=storage_path,
        checkpoint_freq=1,
        keep_checkpoints_num=2,
        checkpoint_score_attr="env_runners/episode_return_mean",
        trial_dirname_creator=trial_dirname_creator,
        **tune_config
    )

    # Final evaluation: load best checkpoint and run 100 evaluation episodes
    print("\n=== Starting final evaluation ===")
    try:
        # Prefer success_rate metric when present; fallback to reward
        try:
            best_trial = analysis.get_best_trial("evaluation/custom_metrics/success_mean", mode="max", scope="all")
            best_checkpoint = analysis.get_best_checkpoint(best_trial, metric="evaluation/custom_metrics/success_mean", mode="max")
        except Exception:
            try:
                best_trial = analysis.get_best_trial("evaluation/env_runners/custom_metrics/success_mean", mode="max", scope="all")
                best_checkpoint = analysis.get_best_checkpoint(best_trial, metric="evaluation/env_runners/custom_metrics/success_mean", mode="max")
            except Exception:
                best_trial = analysis.get_best_trial("env_runners/episode_return_mean", mode="max", scope="all")
                best_checkpoint = analysis.get_best_checkpoint(best_trial, metric="env_runners/episode_return_mean", mode="max")
        print(f"Best checkpoint: {best_checkpoint}")
        algo = Algorithm.from_checkpoint(best_checkpoint)
        
        # Manual rollout: 100 episodes
        trial_cfg = getattr(best_trial, "config", {})
        env_id = trial_cfg.get("env")
        env_cfg = trial_cfg.get("env_config", {}) or {}
        print(f"Running 100 evaluation episodes on env={env_id}")
        
        if env_id == "color-cube-flat-v0":
            # Dynamic import for color cube env
            module_path = os.path.join(os.path.dirname(__file__), "..", "environments", "color-cube-env.py")
            spec = importlib.util.spec_from_file_location("color_cube_env_eval", module_path)
            module = importlib.util.module_from_spec(spec)
            assert spec is not None and spec.loader is not None
            spec.loader.exec_module(module)
            env = module.ColorCubeFlatEnv(env_config=env_cfg)
        elif env_id == "endless-tmaze-v0":
            # Import endless tmaze env
            from environments.endless_tmaze_env import EndlessTMazeGym
            env = EndlessTMazeGym(env_config=env_cfg)
        else:
            # For popgym envs, try standard gym.make
            import gymnasium as gym
            env = gym.make(env_id, **env_cfg)
        
        rewards = []
        successes = []
        policy = algo.get_policy()
        for ep_idx in range(100):
            obs, info = env.reset()
            ep_r = 0.0
            terminated = False
            truncated = False
            state = policy.get_initial_state()
            last_info = {}
            while not (terminated or truncated):
                action, state, _ = policy.compute_single_action(
                    obs, 
                    state=state, 
                    explore=False,
                    timestep=None,
                )
                obs, reward, terminated, truncated, info = env.step(action)
                ep_r += float(reward)
                if isinstance(info, dict):
                    last_info = info
            rewards.append(ep_r)
            if (ep_idx + 1) % 20 == 0:
                print(f"  Completed {ep_idx+1}/100 episodes, current mean: {np.mean(rewards):.4f}")

            # Determine success for final report
            if env_id == "color-cube-flat-v0":
                successes.append(1.0 if terminated and not truncated else 0.0)
            elif env_id == "endless-tmaze-v0":
                successes.append(float(last_info.get("success", 0.0)) if isinstance(last_info, dict) else 0.0)
            else:
                successes.append(float(last_info.get("success", last_info.get("is_success", 0.0))) if isinstance(last_info, dict) else 0.0)

        mean_reward = float(np.mean(rewards))
        std_reward = float(np.std(rewards))
        success_rate = float(np.mean(successes)) if successes else 0.0
        print(f"\n=== FINAL EVALUATION RESULTS ===")
        print(f"Success rate over 100 episodes: {success_rate:.4f}")
        print(f"(For reference) Mean reward: {mean_reward:.4f} | Std: {std_reward:.4f} | Min/Max: {min(rewards):.4f} / {max(rewards):.4f}")
    except Exception as e:
        import traceback
        print(f"FINAL_EVAL failed with error: {e}")
        traceback.print_exc()

