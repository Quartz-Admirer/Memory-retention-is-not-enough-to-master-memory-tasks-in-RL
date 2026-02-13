from __future__ import annotations
from typing import Any, Dict
import os
import shutil
import math

import numpy as np
import torch
from ray.rllib.algorithms.callbacks import DefaultCallbacks


class NaNGuardCallback(DefaultCallbacks):
    """Guardrail to detect NaN/Inf in RLlib data flow and crash with details."""

    def __init__(self):
        super().__init__()
        self._best_eval_success: float = -math.inf
        self._last_best_checkpoint_path: str | None = None

    @staticmethod
    def _check_container(name: str, data: Any) -> None:
        # Handle dict-like (SampleBatch implements .items())
        if hasattr(data, "items"):
            for key, value in data.items():
                NaNGuardCallback._check_container(f"{name}.{key}", value)
            return

        # Handle sequences
        if isinstance(data, (list, tuple)):
            for idx, value in enumerate(data):
                NaNGuardCallback._check_container(f"{name}[{idx}]", value)
            return

        # Convert supported tensor/array/scalar to numpy
        arr = None
        if isinstance(data, torch.Tensor):
            arr = data.detach().to("cpu").numpy()
        elif isinstance(data, np.ndarray):
            arr = data
        elif isinstance(data, (float, int, np.floating, np.integer)):
            arr = np.asarray(data)
        else:
            # Unsupported type (e.g., strings, objects) -> skip
            return

        if arr.size == 0:
            return
        # Only check numeric dtypes
        if not np.issubdtype(arr.dtype, np.number):
            return
        try:
            if not np.isfinite(arr).all():
                numel = int(arr.size)
                num_nan = int(np.isnan(arr).sum())
                num_inf = int(np.isinf(arr).sum())
                finite = arr[np.isfinite(arr)]
                stats = {
                    "shape": arr.shape,
                    "dtype": str(arr.dtype),
                    "numel": numel,
                    "num_nan": num_nan,
                    "num_inf": num_inf,
                    "min": float(finite.min()) if finite.size > 0 else None,
                    "max": float(finite.max()) if finite.size > 0 else None,
                    "mean": float(finite.mean()) if finite.size > 0 else None,
                }
                raise RuntimeError(f"NaN/Inf detected in {name}: {stats}")
        except TypeError as exc:
            # Defensive: skip unsupported dtypes
            return

    def on_learn_on_batch(self, *, policy, train_batch, result: Dict[str, Any], **kwargs) -> None:
        # Validate learning batch (advantages, value targets, etc.)
        self._check_container("learn_batch", train_batch)

    def on_postprocess_trajectory(self, *, worker, episode, agent_id, policy_id, policies, postprocessed_batch, original_batches, **kwargs) -> None:
        # Validate postprocessed trajectory (after GAE, value targets)
        try:
            self._check_container("postproc_batch", postprocessed_batch)
        except Exception as exc:
            # Attach more context and re-raise
            raise RuntimeError(f"NaN/Inf in postprocess for policy '{policy_id}', agent '{agent_id}': {exc}")

    def on_train_result(self, *, algorithm, result: Dict[str, Any], **kwargs) -> None:
        # Basic sanity on high-level metrics if present
        info = result.get("info") or {}
        if isinstance(info, dict):
            self._check_container("result.info", info)

        # Extract and surface evaluation metrics when present
        # RLlib stores custom_metrics as lists of values across episodes
        eval_results = result.get("evaluation", {})
        if not isinstance(eval_results, dict):
            return
        
        env_runners_results = eval_results.get("env_runners", {})
        if not isinstance(env_runners_results, dict):
            return
        
        custom_metrics = env_runners_results.get("custom_metrics", {})
        if not isinstance(custom_metrics, dict):
            return
        
        # Success metric is stored as a list of per-episode values
        success_list = custom_metrics.get("success")
        if isinstance(success_list, list) and len(success_list) > 0:
            try:
                success_rate = float(np.mean(success_list))
                result["eval_success_rate"] = success_rate
                ir = result.get("training_iteration")
                print(f"[Eval] it={ir} success_rate={success_rate:.4f} (n={len(success_list)})")
            except Exception:
                pass

        # Save best checkpoint by evaluation success locally inside the trial logdir
        # try:
        # 	if eval_success is not None:
        # 		current = float(eval_success)
        # 		if current > self._best_eval_success:
        # 			self._best_eval_success = current
        # 			# Save to a temp path and mirror into a stable 'best_ckpt' dir
        # 			trial_logdir = getattr(algorithm, "logdir", None)
        # 			if trial_logdir and os.path.isdir(trial_logdir):
        # 				tmp_dir = os.path.join(trial_logdir, "_best_tmp")
        # 				os.makedirs(tmp_dir, exist_ok=True)
        # 				saved_path = algorithm.save(checkpoint_dir=tmp_dir)
        # 				# Move/copy into stable dir
        # 				best_dir = os.path.join(trial_logdir, "best_ckpt")
        # 				if os.path.isdir(best_dir):
        # 					shutil.rmtree(best_dir)
        # 				shutil.copytree(saved_path, best_dir)
        # 				# Rename best dir to friendly name once we know run meta
        # 				try:
        # 					meta = getattr(algorithm, "config", {}).get("run_meta", {})
        # 					env_backend = meta.get("env_backend")
        # 					env_name = meta.get("env")
        # 					model_name = meta.get("model")
        # 					lengths_mode = meta.get("lengths_mode")
        # 					lengths_min = meta.get("lengths_min")
        # 					lengths_max = meta.get("lengths_max")
        # 					num_corridors = meta.get("num_corridors")
        # 					# Build readable name
        # 					if env_backend == "endless_tmaze":
        # 						if lengths_mode == "fixed":
        # 							friendly = f"{num_corridors}_coridors_len_{lengths_max}_{lengths_mode}"
        # 						else:
        # 							friendly = f"{num_corridors}_coridors_len_{lengths_min}_{lengths_max}_{lengths_mode}"
        # 					else:
        # 						friendly = f"env_{env_name}"
        # 					# Place under global best_checkpoints
				# 					root = os.path.join("best_checkpoints", str(env_backend), str(env_name), str(model_name))
        # 					os.makedirs(root, exist_ok=True)
        # 					dst = os.path.join(root, f"{friendly}_latest")
        # 					if os.path.isdir(dst):
        # 						shutil.rmtree(dst)
        # 					shutil.copytree(best_dir, dst)
        # 					self._last_best_checkpoint_path = dst
        # 					print(f"[Best] Updated {dst} (success_rate={current})")
        # 				except Exception:
        # 					self._last_best_checkpoint_path = best_dir
        # 					print(f"[Best] Updated best_ckpt (success_rate={current}) at {best_dir}")
        # except Exception as exc:
        # 	# Do not crash training due to best-save issues
        # 	print(f"[Best] Failed to save best checkpoint: {exc}")

    def on_episode_end(self, *, worker, base_env, policies, episode, env_index, **kwargs) -> None:
        # Extract success flag from final step info if provided by the env
        success_value = 0.0
        try:
            # RLlib API: prefer public accessor when available
            # Single-agent common ids
            candidate_agent_ids = []
            try:
                # Newer RLlib stores last infos per agent here
                if hasattr(episode, "_agent_to_last_info") and episode._agent_to_last_info:
                    candidate_agent_ids = list(episode._agent_to_last_info.keys())
            except Exception:
                pass

            if not candidate_agent_ids:
                # Fallback guesses for single-agent
                candidate_agent_ids = [0, "agent0", "default_policy"]

            last_info = None
            if hasattr(episode, "last_info_for"):
                for aid in candidate_agent_ids:
                    try:
                        last_info = episode.last_info_for(aid)
                    except Exception:
                        last_info = None
                    if isinstance(last_info, dict):
                        break
            # As a fallback, try private storage directly
            if not isinstance(last_info, dict):
                try:
                    if hasattr(episode, "_agent_to_last_info") and episode._agent_to_last_info:
                        last_info = next(iter(episode._agent_to_last_info.values()))
                except Exception:
                    last_info = None

            if isinstance(last_info, dict):
                val = last_info.get("success")
                if val is not None:
                    success_value = float(val)
        except Exception:
            # Be robust across RLlib versions; default to 0.0 if anything goes wrong
            success_value = 0.0

        # Record as a custom metric; RLlib will aggregate mean over episodes
        episode.custom_metrics["success"] = success_value

