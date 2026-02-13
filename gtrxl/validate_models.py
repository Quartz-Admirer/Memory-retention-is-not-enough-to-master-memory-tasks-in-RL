import os
import glob
import argparse
import pickle
import csv
import json
import numpy as np
import pandas as pd
from tqdm import tqdm
import torch
import matplotlib.pyplot as plt

from model import ActorCriticModel
from utils import create_env, batched_index_select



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

# RLlib-style helpers
def _scenario_name(s: dict) -> str:
    """Generate scenario name from config, handling both standard and custom configs."""
    # For custom configs (rune environments), create a descriptive name
    if s.get("id") == "custom" or "name" in s:
        env_name = s.get("name", "custom")
        # For rune_multi_corridor
        if env_name == "rune_multi_corridor":
            n_dims = s.get("n_dims", "?")
            num_runes = s.get("num_invert_runes", "?")
            min_len = s.get("min_len", "?")
            max_len = s.get("max_len", "?")
            mode = s.get("length_mode", "?")
            return f"rune_multi_corridor_dims_{n_dims}_runes_{num_runes}_len_{min_len}_{max_len}_{mode}"
        # For rune_tmaze
        elif env_name == "rune_tmaze":
            rune_counts = s.get("rune_counts", [])
            rune_str = "_".join(map(str, rune_counts))
            min_len = s.get("min_length", s.get("min_len", "?"))
            max_len = s.get("max_length", s.get("max_len", "?"))
            mode = s.get("mode", "?")
            return f"rune_tmaze_{rune_str}_len_{min_len}_{max_len}_{mode}"
        else:
            return f"custom_{env_name}"
    # For standard configs
    return f"cor_{int(s['num_corridors'])}_len_{int(s['max_length'])}_{s['mode']}"

def _get_scenario_id(cfg: dict):
    """Safely get scenario ID, handling both int and string IDs (e.g., 'custom')."""
    sid = cfg.get("id")
    if isinstance(sid, int):
        return sid
    elif isinstance(sid, str) and sid == "custom":
        return "custom"
    else:
        try:
            return int(sid)
        except (ValueError, TypeError):
            return str(sid)

# Fixed validation seeds to mirror rllib_models/evaluate.py
VALIDATION_EPISODE_SEEDS = [
    2, 3, 4, 6, 10, 12, 14, 16, 17, 18, 20, 21, 22, 23, 25, 29, 31, 32, 33, 35,
    36, 40, 43, 44, 45, 47, 48, 52, 53, 54, 55, 56, 63, 64, 67, 70, 72, 73, 78,
    80, 81, 82, 89, 90, 91, 92, 94, 98, 101, 104,
    1, 5, 7, 8, 9, 11, 13, 15, 19, 24, 26, 27, 28, 30, 34, 37, 38, 39, 41, 42,
    46, 49, 50, 51, 57, 58, 59, 60, 61, 62, 65, 66, 68, 69, 71, 74, 75, 76, 77,
    79, 83, 84, 85, 86, 87, 88, 93, 95, 96, 97
]

def _scenario_to_env_config(s: dict) -> dict:
    """Convert scenario dict to environment config, handling both standard and custom (rune) configs."""
    # Check if this is a custom rune environment config
    if s.get("id") == "custom" or "name" in s:
        env_name = s.get("name")
        # For rune_multi_corridor
        if env_name == "rune_multi_corridor":
            return {
                "name": "rune_multi_corridor",
                "n_dims": s.get("n_dims", 8),
                "min_len": s.get("min_len", 3),
                "max_len": s.get("max_len", 10),
                "length_mode": s.get("length_mode", "uniform"),
                "num_invert_runes": s.get("num_invert_runes", 0),
                "step_penalty": s.get("step_penalty", -0.01),
            }
        # For rune_tmaze
        elif env_name == "rune_tmaze":
            return {
                "name": "rune_tmaze",
                "max_length": s.get("max_length", s.get("max_len", 50.0)),
                "min_length": s.get("min_length", s.get("min_len", 20.0)),
                "rune_counts": s.get("rune_counts", [1, 0, 0, 0, 0, 0]),
                "min_rune_interval": s.get("min_rune_interval", 0.1),
                "mode": s.get("mode", "uniform"),
                "step_limit": s.get("step_limit", 200),
            }
        else:
            # Fallback: return as-is (might be other custom env)
            return dict(s)
    
    # Обрабатываем пользовательский конфиг или стандартный сценарий (для multi-corridor)
    if "lengths" in s:
        # Пользовательский конфиг
        lengths_config = s["lengths"]
        mode = lengths_config.get("mode", "fixed")
        max_len = lengths_config.get("max", 5)
        min_len = lengths_config.get("min", 1 if mode == "fixed" else max_len // 2)
        lengths = {"mode": mode, "max": max_len, "min": min_len}
        num_corridors = s.get("num_corridors", 3)
    else:
        # Стандартный сценарий
        mode = s["mode"]
        max_len = int(s["max_length"])
        min_len = 1 if mode == "fixed" else max_len // 2
        lengths = {"mode": mode, "max": max_len, "min": min_len}
        num_corridors = int(s["num_corridors"])

    return {
        "num_corridors": num_corridors,
        "penalty": -0.01,
        "goal_reward": 1.0,
        "lengths": lengths,
    }


def evaluate_model(model: ActorCriticModel, model_config: dict, env_config: dict, device: torch.device, gamma: float, episodes: int = 100, log_corridors: bool = False):
    """"""
    model.eval()
    val_env = create_env(env_config)

    
    transformer_conf = model_config["transformer"]
    memory_length = transformer_conf["memory_length"]
    num_blocks = transformer_conf["num_blocks"]
    embed_dim = transformer_conf["embed_dim"]
    max_episode_length = val_env.max_episode_steps
    pos_enc_mode = str(transformer_conf.get("positional_encoding", "")).lower()

    
    memory_mask = torch.tril(torch.ones((memory_length, memory_length)), diagonal=0).to(device)
    mem_indices_full = torch.arange(0, max_episode_length).long().to(device)

    rewards, successes = [], []
    n_eval_episodes = int(episodes)

    
    per_step_return_sums = np.zeros((max_episode_length,), dtype=np.float64)
    per_step_return_counts = np.zeros((max_episode_length,), dtype=np.int64)
    episode_rewards = []
    per_episode_series_list = []  

    for _ in range(n_eval_episodes):
        obs, _ = val_env.reset()
        memory = torch.zeros((1, max_episode_length, num_blocks, embed_dim), device=device)
        terminated, truncated = False, False
        current_step = 0

        ep_rewards = []
        ep_cum_corridors = 0
        ep_series = []

        while not (terminated or truncated):
            with torch.no_grad():
                obs_tensor = torch.tensor(obs).unsqueeze(0).to(device)
                
                
                mem_indices_step = mem_indices_full[max(0, current_step - memory_length + 1) : current_step + 1].unsqueeze(0)
                
                if pos_enc_mode == "learned" and hasattr(model, "transformer") and hasattr(model.transformer, "pos_embedding"):
                    pos_len = int(model.transformer.pos_embedding.shape[0])
                    mem_indices_step = torch.clamp(mem_indices_step, min=0, max=max(0, pos_len - 1))
                ########################################
                current_seq_len = mem_indices_step.shape[1]

                
                full_mask_row = memory_mask[min(current_step, memory_length - 1)]

                
                mem_mask_step = full_mask_row[:current_seq_len].unsqueeze(0)
                ########################################

                sliced_memory = batched_index_select(memory, 1, mem_indices_step)

                policy, _, new_mem_item = model(obs_tensor, sliced_memory, mem_mask_step, mem_indices_step)
                memory[0, current_step] = new_mem_item.squeeze(0)
                action_array = torch.stack([b.sample() for b in policy], dim=1).cpu().numpy()[0]
                
                # Extract scalar from array for Discrete action space
                if isinstance(action_array, np.ndarray):
                    action = int(action_array.item() if action_array.size == 1 else action_array[0])
                else:
                    action = int(action_array)
                
                # Clip action to valid range for the environment
                if hasattr(val_env, 'action_space') and hasattr(val_env.action_space, 'n'):
                    action = int(np.clip(action, 0, val_env.action_space.n - 1))
            
            obs, step_reward, terminated, truncated, info = val_env.step(action)
            ep_rewards.append(float(step_reward))
            if log_corridors:
                try:
                    if float(step_reward) > 0.05:
                        ep_cum_corridors += 1
                except Exception:
                    pass
                ep_series.append(ep_cum_corridors)
            current_step += 1
        
        if info:
            rewards.append(info.get("reward", 0))
            successes.append(info.get("success", 0))

        
        episode_rewards.append(float(np.sum(ep_rewards)))
        if log_corridors:
            per_episode_series_list.append(ep_series)

        
        # R_pref[i] = r_0 * gamma^i + r_1 * gamma^(i-1) + ... + r_i
        if len(ep_rewards) > 0:
            prefix = 0.0
            for i, r in enumerate(ep_rewards):
                prefix = float(gamma) * prefix + float(r)
                per_step_return_sums[i] += prefix
                per_step_return_counts[i] += 1

    val_env.close()
    mean_success = np.mean(successes) if successes else 0.0
    mean_reward = float(np.mean(episode_rewards)) if episode_rewards else 0.0
    
    with np.errstate(invalid='ignore'):
        per_step_return_means = np.where(
            per_step_return_counts > 0,
            per_step_return_sums / np.maximum(per_step_return_counts, 1),
            np.nan,
        )
    
    timeline_avg = None
    if log_corridors:
        timeline_avg = []
        try:
            max_len = max((len(s) for s in per_episode_series_list), default=0)
        except Exception:
            max_len = 0
        try:
            cap_val = float(env_config.get("num_corridors", float("inf")))
        except Exception:
            cap_val = float("inf")
        for t in range(1, max_len + 1):
            vals = [float(series[t - 1]) for series in per_episode_series_list if len(series) >= t]
            if len(vals) == 0:
                continue
            avg_val = float(np.mean(vals))
            if avg_val > cap_val:
                avg_val = cap_val
            timeline_avg.append((t, avg_val))

    # Новая метрика: доля пройденных коридоров
    corridor_completion_rate = calculate_corridor_completion_metric(per_episode_series_list, env_config)

    return mean_success, mean_reward, per_step_return_means, per_step_return_counts, timeline_avg, corridor_completion_rate


def calculate_corridor_completion_metric(per_episode_series_list: list, env_config: dict) -> list:
    """
    Рассчитывает метрику "доля пройденных коридоров за 100 эпизодов относительно числа коридоров"

    Args:
        per_episode_series_list: список серий пройденных коридоров для каждого эпизода
        env_config: конфигурация среды

    Returns:
        список кортежей (num_corridors, completion_rate) для графика
    """
    if not per_episode_series_list:
        return []

    max_corridors = env_config.get("num_corridors", 10)
    total_episodes = len(per_episode_series_list)

    # Для каждого эпизода находим максимальное количество пройденных коридоров
    max_corridors_per_episode = []
    for episode_series in per_episode_series_list:
        if episode_series:
            max_corridors_per_episode.append(max(episode_series))
        else:
            max_corridors_per_episode.append(0)

    # Рассчитываем долю для каждого количества коридоров
    corridor_completion_rate = []
    for k in range(1, max_corridors + 1):
        # Количество эпизодов, в которых пройдено >= k коридоров
        episodes_with_at_least_k = sum(1 for max_c in max_corridors_per_episode if max_c >= k)
        # Доля эпизодов
        completion_rate = episodes_with_at_least_k / total_episodes
        corridor_completion_rate.append((k, completion_rate))

    return corridor_completion_rate


def plot_corridor_completion_graph(corridor_completion: list, model_name: str, scenario: dict):
    """
    Строит график доли пройденных коридоров

    Args:
        corridor_completion: список кортежей (num_corridors, completion_rate)
        model_name: имя модели
        scenario: конфигурация сценария
    """
    if not corridor_completion:
        return

    # Разбираем данные
    x_values = [item[0] for item in corridor_completion]
    y_values = [item[1] for item in corridor_completion]

    # Создаем график
    plt.figure(figsize=(10, 6))
    plt.plot(x_values, y_values, 'bo-', linewidth=2, markersize=6)

    # Настраиваем оси и заголовки
    plt.xlabel('Количество коридоров', fontsize=12)
    plt.ylabel('Доля пройденных эпизодов', fontsize=12)
    plt.title(f'Доля пройденных коридоров\nМодель: {model_name}, Сценарий: {scenario["id"]}', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.ylim(0, 1.05)  # От 0 до 1.05 для лучшей видимости

    # Добавляем значения на точки
    for i, (x, y) in enumerate(zip(x_values, y_values)):
        plt.annotate(f'{y:.3f}', (x, y), textcoords="offset points", xytext=(0,10), ha='center')

    # Сохраняем график
    safe_model_name = model_name.replace('/', '_')
    scenario_id = str(scenario["id"])
    filename = f'corridor_completion_{safe_model_name}_scenario_{scenario_id}.png'

    if not os.path.exists('./plots'):
        os.makedirs('./plots')

    plt.savefig(f'./plots/{filename}', dpi=300, bbox_inches='tight')
    plt.close()  # Закрываем фигуру для экономии памяти

    print(f"График сохранен в: ./plots/{filename}")


def _evaluate_checkpoint_for_env(model_path: str, env_config: dict, episodes: int = 100, seeds: list | None = None, return_curve: bool = False, log_trajectories_dir: str | None = None, log_corridors: bool = False):
    """RLlib-style evaluator for a single saved GTrXL model (.nn) on a single environment.

    Returns: (success_rate, mean_reward, avg_curve_or_None, corridor_completion_or_None)
    """
    try:
        state_dict, model_config = pickle.load(open(model_path, "rb"))
    except Exception as e:
        print(f"  !! Failed to load model: {model_path}: {e}", flush=True)
        return None, None, None, None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_env = create_env(model_config["train_env"]) if "train_env" in model_config else create_env(env_config)
    final_max_steps = int(dummy_env.max_episode_steps)
    model = ActorCriticModel(model_config, dummy_env.observation_space, (dummy_env.action_space.n,), final_max_steps).to(device)
    model.load_state_dict(state_dict)
    dummy_env.close()
    model.eval()

    print(f"[DEBUG] Manual eval with env_config={env_config}", flush=True)

    transformer_conf = model_config["transformer"]
    memory_length = transformer_conf["memory_length"]
    num_blocks = transformer_conf["num_blocks"]
    embed_dim = transformer_conf["embed_dim"]
    pos_enc_mode = str(transformer_conf.get("positional_encoding", "")).lower()

    episode_rewards = []
    episode_success = []
    episode_timesteps = []

    total_up_turns = 0
    total_down_turns = 0
    total_turns = 0

    want_curve = bool(return_curve or log_trajectories_dir)
    per_episode_series = []
    max_series_len = 0
    per_episode_corridor_series = []

    if log_trajectories_dir:
        try:
            os.makedirs(log_trajectories_dir, exist_ok=True)
        except Exception:
            pass

    effective_seeds = (seeds or VALIDATION_EPISODE_SEEDS)[: int(episodes)]

    for ep_idx in range(int(episodes)):
        ep_seed = effective_seeds[ep_idx] if ep_idx < len(effective_seeds) else None
        env = create_env(env_config)
        obs, _ = env.reset(seed=ep_seed)

        try:
            base_env = getattr(env, "_base_env", None)
            if base_env is not None and hasattr(base_env, "hints"):
                hints = base_env.hints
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
        last_info = {}

        memory_mask = torch.tril(torch.ones((memory_length, memory_length)), diagonal=0).to(device)
        max_episode_length = env.max_episode_steps
        mem_indices_full = torch.arange(0, max_episode_length).long().to(device)
        memory = torch.zeros((1, max_episode_length, num_blocks, embed_dim), device=device)
        t = 0
        ep_series = []
        cumulative_success = 0.0
        ep_cum_corridors = 0
        ep_corridor_series = []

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
            with torch.no_grad():
                obs_arr = np.asarray(obs, dtype=np.float32)
                obs_tensor = torch.from_numpy(obs_arr).unsqueeze(0).to(device)
                mem_indices_step = mem_indices_full[max(0, t - 1 - (memory_length - 1)) : t].unsqueeze(0)
                if pos_enc_mode == "learned" and hasattr(model, "transformer") and hasattr(model.transformer, "pos_embedding"):
                    pos_len = int(model.transformer.pos_embedding.shape[0])
                    mem_indices_step = torch.clamp(mem_indices_step, min=0, max=max(0, pos_len - 1))
                current_seq_len = mem_indices_step.shape[1]
                full_mask_row = memory_mask[min(t - 1, memory_length - 1)]
                mem_mask_step = full_mask_row[:current_seq_len].unsqueeze(0)
                sliced_memory = batched_index_select(memory, 1, mem_indices_step)
                policy, _, new_mem_item = model(obs_tensor, sliced_memory, mem_mask_step, mem_indices_step)
                memory[0, t - 1] = new_mem_item.squeeze(0)
                action_array = torch.stack([b.sample() for b in policy], dim=1).cpu().numpy()[0]
                
                # Extract scalar from array for Discrete action space
                if isinstance(action_array, np.ndarray):
                    action = int(action_array.item() if action_array.size == 1 else action_array[0])
                else:
                    action = int(action_array)
                
                # Clip action to valid range for the environment
                if hasattr(env, 'action_space') and hasattr(env.action_space, 'n'):
                    action = int(np.clip(action, 0, env.action_space.n - 1))

            prev_obs = obs
            obs, r, done, truncated, info = env.step(action)
            ep_rew += float(r)
            last_info = info

            if ep_traj_file is not None:
                try:
                    o0 = float(prev_obs[0]) if len(prev_obs) > 0 else 0.0
                    o1 = float(prev_obs[1]) if len(prev_obs) > 1 else 0.0
                    o2 = float(prev_obs[2]) if len(prev_obs) > 2 else 0.0
                    ep_traj_file.write(f"{t},{o0:.6f},{o1:.6f},{o2:.6f},{int(action)},{float(r):.6f}\n")
                except Exception:
                    pass

            if want_curve:
                try:
                    goal_reward = float(getattr(getattr(env, "_base_env", None), "goal_reward", 1.0))
                except Exception:
                    goal_reward = 1.0
                if float(r) >= goal_reward - 1e-9:
                    cumulative_success += 1.0
                ep_series.append(cumulative_success)

            if log_corridors:
                try:
                    if float(r) > 0.05:
                        ep_cum_corridors += 1
                except Exception:
                    pass
                ep_corridor_series.append(ep_cum_corridors)

        if ep_traj_file is not None:
            try:
                ep_traj_file.close()
            except Exception:
                pass

        episode_rewards.append(ep_rew)
        succ = float(last_info.get("success", 0.0)) if isinstance(last_info, dict) else 0.0
        episode_success.append(succ)
        episode_timesteps.append(t)

        if want_curve:
            per_episode_series.append(ep_series)
            if len(ep_series) > max_series_len:
                max_series_len = len(ep_series)

        if log_corridors:
            per_episode_corridor_series.append(ep_corridor_series)

        try:
            print(f"[EVAL SUMMARY] episode={ep_idx+1}/{episodes}, reward={ep_rew:.3f}, success={succ}, timesteps={t}", flush=True)
        except Exception:
            pass

    try:
        mean_timesteps = float(np.mean(episode_timesteps)) if episode_timesteps else None
        if episode_timesteps:
            print(f"\n[TIMESTEPS STATS] mean={mean_timesteps:.2f}, min={min(episode_timesteps)}, max={max(episode_timesteps)}, total_episodes={len(episode_timesteps)}", flush=True)
    except Exception:
        pass

    try:
        if total_turns > 0:
            up_ratio = total_up_turns / total_turns
            down_ratio = total_down_turns / total_turns
            print(
                f"[TURNS STATS] total_episodes={episodes}, "
                f"total_turns={total_turns}, "
                f"up_turns={total_up_turns} ({up_ratio:.2%}), "
                f"down_turns={total_down_turns} ({down_ratio:.2%})",
                flush=True,
            )
    except Exception:
        pass

    mean_reward = float(np.mean(episode_rewards)) if episode_rewards else None
    success_rate = float(np.mean(episode_success)) if episode_success else None

    avg_curve = None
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

    corridor_completion = None
    if log_corridors:
        corridor_completion = calculate_corridor_completion_metric(per_episode_corridor_series, env_config)

    return success_rate, mean_reward, (avg_curve if (return_curve or log_trajectories_dir) else None), corridor_completion

def run_cross_validation():
    """"""
    parser = argparse.ArgumentParser(description="")
    # NOTE: repurposed per user request:
    # - if provided: validate exactly this checkpoint (basename or path)
    # - if omitted: validate all checkpoints matching hardcoded best_model_gtrxl pattern
    parser.add_argument(
        "--name",
        type=str,
        default=None,
        help="Optional checkpoint to validate (basename or path). If omitted, validates all checkpoints matching best_model_gtrxl_cor_*_len_*_*_run_{x}.nn",
    )
    parser.add_argument("--gamma", type=float, default=0.99, help="")
    parser.add_argument("--episodes", type=int, default=100, help="")
    parser.add_argument("--exp_id", type=str, default=None, help="")
    parser.add_argument("--run_filter", type=str, default=None, help="")
    parser.add_argument("--batch", action="store_true", help="")
    parser.add_argument("--log_corridors", action="store_true", help="")
    parser.add_argument("--env_config", type=str, default=None, help="JSON строка с конфигом среды (например: '{\"num_corridors\": 3, \"lengths\": {\"mode\": \"fixed\", \"max\": 5}}')")
    parser.add_argument("--paths", type=str, nargs='*', default=None, help="Список путей/шаблонов к чекпоинтам .nn для проверки")
    parser.add_argument("--model_name", type=str, default="gtrxl", help="Имя модели для папок dataframes/<model_name>")
    args = parser.parse_args()
    checkpoint_name_or_path = args.name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    
    model_dir = "./models"
    # If a checkpoint is provided, validate exactly it; otherwise use a hardcoded pattern.
    if checkpoint_name_or_path:
        ck = str(checkpoint_name_or_path).strip()
        if not ck.endswith(".nn"):
            ck = f"{ck}.nn"
        # Allow basename without path (assume in ./models)
        if ("/" not in ck) and (os.path.sep not in ck):
            ck_path = os.path.join(model_dir, ck)
        else:
            ck_path = ck
        search_pattern = ck_path
        all_model_paths = [ck_path] if os.path.exists(ck_path) else []
        model_base_name = os.path.splitext(os.path.basename(ck_path))[0]
    else:
        # Hardcoded "best checkpoint" pattern (strictly: no suffix after run number before .nn)
        # Covers run numbers up to 999; extend if needed.
        patterns = [
            "best_model_gtrxl_cor_*_len_*_*_run_[0-9].nn",
            "best_model_gtrxl_cor_*_len_*_*_run_[0-9][0-9].nn",
            "best_model_gtrxl_cor_*_len_*_*_run_[0-9][0-9][0-9].nn",
        ]
        search_pattern = ",".join(patterns)
        matched = []
        for p in patterns:
            matched.extend(glob.glob(os.path.join(model_dir, p)))
        all_model_paths = sorted(set(matched))
        model_base_name = "best_model_gtrxl"

    if not all_model_paths and not args.paths:
        print(f"")
        print(f"Search pattern: {search_pattern}")
        print(f"Available models: {glob.glob(os.path.join(model_dir, '*.nn'))}")
        return

    # Если явно переданы пути к конкретным чекпоинтам, используем их в batch-режиме
    model_paths = None
    if args.paths:
        model_paths = []
        raw = []
        for p in args.paths:
            raw.extend([pp for pp in p.split(",") if pp])
        for p in raw:
            if any(ch in p for ch in ["*", "?", "["]):
                model_paths.extend(glob.glob(p))
            else:
                model_paths.append(p)
        model_paths = sorted(set(model_paths))
        
        # Определяем model_base_name на основе путей моделей
        if model_paths:
            # Берем имя первой модели и удаляем суффикс _run_*
            first_model_name = os.path.splitext(os.path.basename(model_paths[0]))[0]
            # Удаляем суффикс _run_N если есть
            import re
            model_base_name = re.sub(r'_run_\d+$', '', first_model_name)
            # Если все модели имеют общий префикс, используем его
            if len(model_paths) > 1:
                common_prefix = os.path.commonprefix([os.path.basename(p) for p in model_paths])
                if common_prefix:
                    # Удаляем расширение и суффикс _run_*
                    common_base = os.path.splitext(common_prefix)[0]
                    model_base_name = re.sub(r'_run_\d*$', '', common_base) or model_base_name

    if args.batch or args.paths:
        
        model_paths = model_paths if model_paths is not None else all_model_paths
        if args.run_filter:
            before = len(model_paths)
            model_paths = [p for p in model_paths if args.run_filter in os.path.basename(p)]
            print(f"")
            if not model_paths:
                print("")
                return

        print(f"[Batch] Found {len(model_paths)} run(s): {[os.path.basename(p) for p in model_paths]}", flush=True)

        
        root_sr = os.path.join("dataframes", args.model_name, "success_rate")
        root_mr = os.path.join("dataframes", args.model_name, "mean_reward")
        root_corr = os.path.join("dataframes-cumulative", "corridors", args.model_name)
        os.makedirs(root_sr, exist_ok=True)
        os.makedirs(root_mr, exist_ok=True)
        os.makedirs(root_corr, exist_ok=True)

        
        # Если указан пользовательский конфиг среды
        env_config_suffix = ""  # Для уникального имени файла
        if args.env_config is not None:
            try:
                custom_env_config = json.loads(args.env_config)
                scenarios_iter = [{"id": "custom", **custom_env_config}]
                print(f"Используется пользовательский конфиг среды: {custom_env_config}")
                # Создаем уникальный суффикс на основе конфига
                scenario_name = _scenario_name(scenarios_iter[0])
                env_config_suffix = f"_{scenario_name}"
            except json.JSONDecodeError as e:
                print(f"Ошибка парсинга JSON конфига среды: {e}")
                return
        elif args.exp_id is not None:
            try:
                exp_id_int = int(str(args.exp_id).strip())
                scenarios_iter = [s for s in VALIDATION_ENV_CONFIGS if int(s.get("id")) == exp_id_int]
                if not scenarios_iter:
                    print(f"")
                    return
                scenario_name = _scenario_name(scenarios_iter[0])
                env_config_suffix = f"_scenario_{exp_id_int}_{scenario_name}"
            except Exception:
                print(f"")
                return
        else:
            scenarios_iter = VALIDATION_ENV_CONFIGS
            env_config_suffix = "_all_scenarios"

        scenario_ids = [_get_scenario_id(cfg) for cfg in scenarios_iter]

        
        table_sr = {}
        table_mr = {}
        table_corridor_completion = {}
        best_timelines_by_run = {}
        scenario_to_run_curves = {}

        for model_path in tqdm(model_paths, desc=""):
            
            state_dict, model_config = pickle.load(open(model_path, "rb"))
            dummy_env = create_env(model_config["train_env"])
            final_max_steps = int(dummy_env.max_episode_steps)
            model = ActorCriticModel(model_config, dummy_env.observation_space, (dummy_env.action_space.n,), final_max_steps).to(device)
            model.load_state_dict(state_dict)
            dummy_env.close()

            run_name = os.path.splitext(os.path.basename(model_path))[0]
            table_sr[run_name] = {}
            table_mr[run_name] = {}
            table_corridor_completion[run_name] = {}

            for scenario in tqdm(scenarios_iter, desc=f"", leave=False):
                env_config = _scenario_to_env_config(scenario)
                ck_name = os.path.basename(model_path)
                print(f"  -> Evaluating checkpoint {ck_name} ...", flush=True)
                try:
                    sr, mr, _, corridor_completion = _evaluate_checkpoint_for_env(
                        model_path,
                        env_config,
                        episodes=int(args.episodes),
                        seeds=VALIDATION_EPISODE_SEEDS,
                        return_curve=False,
                        log_trajectories_dir=None,
                        log_corridors=bool(args.log_corridors),
                    )
                except Exception as e:
                    print(f"  !! Error: run={run_name}, ckpt={ck_name}, scenario_id={scenario['id']}: {e}", flush=True)
                    sr, mr, corridor_completion = None, None, None
                print(f"     result: success_rate={(('%.6f' % sr) if sr is not None else 'NA')}, mean_reward={(('%.6f' % mr) if mr is not None else 'NA')}", flush=True)
                sid = _get_scenario_id(scenario)
                table_sr[run_name][sid] = float(sr) if sr is not None else float("nan")
                table_mr[run_name][sid] = float(mr) if mr is not None else float("nan")
                table_corridor_completion[run_name][sid] = corridor_completion if corridor_completion is not None else []

                if args.log_corridors:
                    try:
                        sid = _get_scenario_id(scenario)
                        scenario_to_run_curves.setdefault(sid, {})
                        scenario_dir_name = _scenario_name(scenario)
                        traj_dir = os.path.join(
                            "dataframes-cumulative",
                            "trajectories",
                            args.model_name,
                            scenario_dir_name,
                            run_name,
                            str(ck_name),
                        )
                        _, _, curve, _ = _evaluate_checkpoint_for_env(
                            model_path,
                            env_config,
                            episodes=int(args.episodes),
                            seeds=VALIDATION_EPISODE_SEEDS,
                            return_curve=True,
                            log_trajectories_dir=traj_dir,
                            log_corridors=False,  # В этом месте corridor completion не нужен
                        )
                        if curve is None:
                            curve = []
                        scenario_to_run_curves[sid][run_name] = curve
                        print(f"[Batch][{run_name}] Stored curve for scenario {scenario['id']} (len={len(curve)})", flush=True)
                    except Exception as e:
                        print(f"  !! Curve/trajectory logging failed for run={run_name}, scenario_id={scenario['id']}: {e}", flush=True)

        
        # Добавляем уникальный суффикс на основе конфигурации окружения
        sr_csv_path = os.path.join(root_sr, f"{model_base_name}{env_config_suffix}_success_rate.csv")
        mr_csv_path = os.path.join(root_mr, f"{model_base_name}{env_config_suffix}_mean_reward.csv")

        header = ["run"] + [f"scenario_{sid}" for sid in scenario_ids]
        with open(sr_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for run_name in sorted(table_sr.keys()):
                row = [run_name]
                for sid in scenario_ids:
                    val = table_sr[run_name].get(sid, float("nan"))
                    row.append(f"{float(val):.6f}" if val == val else "nan")
                writer.writerow(row)
        with open(mr_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            for run_name in sorted(table_mr.keys()):
                row = [run_name]
                for sid in scenario_ids:
                    val = table_mr[run_name].get(sid, float("nan"))
                    row.append(f"{float(val):.6f}" if val == val else "nan")
                writer.writerow(row)
        print(f"")
        print(f"")

        # Сохраним corridor completion данные
        if args.log_corridors:
            for scenario in scenarios_iter:
                sid = _get_scenario_id(scenario)
                scenario_dir_name = _scenario_name(scenario)
                corr_csv_path = os.path.join(root_corr, f"{scenario_dir_name}_corridor_scores.csv")

                # Соберем данные для всех запусков этого сценария
                run_to_corridor_data = {}
                max_corridors = 0
                for run_name in table_corridor_completion.keys():
                    corridor_data = table_corridor_completion[run_name].get(sid if isinstance(sid, int) else scenario["id"], [])
                    if corridor_data:
                        run_to_corridor_data[run_name] = dict(corridor_data)  # Преобразуем список кортежей в словарь
                        max_corridors = max(max_corridors, max(run_to_corridor_data[run_name].keys(), default=0))

                if run_to_corridor_data and max_corridors > 0:
                    run_names_sorted = sorted(run_to_corridor_data.keys())
                    with open(corr_csv_path, "w", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerow(["corridor"] + run_names_sorted)
                        for corridor_num in range(1, max_corridors + 1):
                            row = [corridor_num]
                            for run_name in run_names_sorted:
                                val = run_to_corridor_data[run_name].get(corridor_num, 0.0)
                                row.append(f"{float(val):.6f}")
                            writer.writerow(row)
                    print(f"[Corridor Completion] Saved to {corr_csv_path}")

        # Перезапишем выпуск кривых в формат RLlib: один CSV на сценарий, столбцы = запуски
        if args.log_corridors and scenario_to_run_curves:
            for scenario in scenarios_iter:
                sid = _get_scenario_id(scenario)
                run_to_curve = scenario_to_run_curves.get(sid, {})
                if not run_to_curve:
                    continue
                scenario_dir_name = _scenario_name(scenario)
                out_csv = os.path.join(root_corr, f"{scenario_dir_name}_best_ckpt_corridors_vs_timestep.csv")
                run_names_sorted = sorted(run_to_curve.keys())
                max_len = 0
                for c in run_to_curve.values():
                    if len(c) > max_len:
                        max_len = len(c)
                with open(out_csv, "w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(["timestep"] + run_names_sorted)
                    for ts in range(1, max_len + 1):
                        row = [ts]
                        for rn in run_names_sorted:
                            curve = run_to_curve.get(rn, [])
                            val = curve[ts-1] if (ts-1) < len(curve) else (curve[-1] if curve else 0.0)
                            row.append(f"{float(val):.6f}")
                        writer.writerow(row)
            print(f"", flush=True)

        return

    
    
    model_paths = all_model_paths[-1:] if len(all_model_paths) > 0 else []

    print(f"")
    for path in model_paths:
        print(f"- {os.path.basename(path)}")

    
    

    
    per_step_table = None

    
    for model_path in tqdm(model_paths, desc=""):
        run_name = os.path.splitext(os.path.basename(model_path))[0]

        state_dict, model_config = pickle.load(open(model_path, "rb"))
        dummy_env = create_env(model_config["train_env"])

        
        final_max_steps = int(dummy_env.max_episode_steps)
        model = ActorCriticModel(model_config, dummy_env.observation_space, (dummy_env.action_space.n,), final_max_steps).to(device)
        model.load_state_dict(state_dict)
        dummy_env.close()

        
        

        
        # Если указан пользовательский конфиг среды
        if args.env_config is not None:
            try:
                custom_env_config = json.loads(args.env_config)
                scenarios_iter = [{"id": "custom", **custom_env_config}]
                print(f"Используется пользовательский конфиг среды: {custom_env_config}")
            except json.JSONDecodeError as e:
                print(f"Ошибка парсинга JSON конфига среды: {e}")
                return
        elif args.exp_id is not None:
            try:
                exp_id_int = int(str(args.exp_id).strip())
                scenarios_iter = [s for s in VALIDATION_ENV_CONFIGS if int(s.get("id")) == exp_id_int]
                if not scenarios_iter:
                    print(f"")
                    scenarios_iter = VALIDATION_ENV_CONFIGS
            except Exception:
                print(f"")
                scenarios_iter = VALIDATION_ENV_CONFIGS
        else:
            scenarios_iter = VALIDATION_ENV_CONFIGS

        for val_params in tqdm(scenarios_iter, desc="", leave=False):
            
            env_config = _scenario_to_env_config(val_params)
            
            success_rate, mean_reward, step_return_means, step_counts, timeline, corridor_completion = evaluate_model(
                model, model_config, env_config, device, gamma=float(args.gamma), episodes=int(args.episodes), log_corridors=bool(args.log_corridors)
            )

            # Логируем новую метрику доли пройденных коридоров
            if corridor_completion:
                print(f"Модель {run_name}, сценарий {val_params['id']}:")
                print("Доля пройденных коридоров:")
                for k, rate in corridor_completion:
                    print(f"  {k} коридоров: {rate:.3f}")
                print()

                # Строим график для визуализации
                plot_corridor_completion_graph(corridor_completion, run_name, val_params)


            if per_step_table is None:
                per_step_table = pd.DataFrame({"step": np.arange(len(step_return_means), dtype=int)})
            else:
                current_len = len(per_step_table)
                needed_len = int(len(step_return_means))
                if needed_len > current_len:
                    per_step_table = per_step_table.reindex(range(needed_len))
                    per_step_table.loc[:, "step"] = np.arange(needed_len, dtype=int)

            
            scenario_col = f"scenario_{val_params['id']}"
            if scenario_col not in per_step_table.columns:
                per_step_table[scenario_col] = np.nan
            steps_range = np.arange(len(step_return_means), dtype=int)
            per_step_table.loc[steps_range, scenario_col] = step_return_means

    
    if per_step_table is None:
        print("")
        return
    output_filename = f"cross_validation_results_{model_base_name}.csv"
    per_step_table.to_csv(output_filename, index=False)
    print(f"")


if __name__ == "__main__":
    run_cross_validation()
