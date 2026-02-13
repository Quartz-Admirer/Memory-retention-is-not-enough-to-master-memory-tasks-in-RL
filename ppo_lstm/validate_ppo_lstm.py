import os
import glob
import argparse
import csv
import json
from typing import Optional

import numpy as np
import torch
from tqdm import tqdm
from sb3_contrib import RecurrentPPO

from endless_tmaze_env import EndlessTMazeGym

# Импортируем matplotlib только при необходимости для графиков
try:
    import matplotlib.pyplot as plt
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    print("Warning: matplotlib not available, plots will be skipped")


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

VALIDATION_EPISODE_SEEDS = [
    2, 3, 4, 6, 10, 12, 14, 16, 17, 18, 20, 21, 22, 23, 25, 29, 31, 32, 33, 35,
    36, 40, 43, 44, 45, 47, 48, 52, 53, 54, 55, 56, 63, 64, 67, 70, 72, 73, 78,
    80, 81, 82, 89, 90, 91, 92, 94, 98, 101, 104,
    1, 5, 7, 8, 9, 11, 13, 15, 19, 24, 26, 27, 28, 30, 34, 37, 38, 39, 41, 42,
    46, 49, 50, 51, 57, 58, 59, 60, 61, 62, 65, 66, 68, 69, 71, 74, 75, 76, 77,
    79, 83, 84, 85, 86, 87, 88, 93, 95, 96, 97
]


def _scenario_to_env_config(s: dict) -> dict:
    # Our gym uses a fixed corridor length, so map max_length
    return {
        "lengths": {
            "mode": s.get("mode", "fixed"),
            "max": int(s.get("max_length", 5))
        },
        "num_corridors": int(s.get("num_corridors", 5)),
        "penalty": -0.01,
        "goal_reward": 1.0,
    }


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

    # Проверяем доступность matplotlib
    if not MATPLOTLIB_AVAILABLE:
        print(f"Пропускаем создание графика для {model_name} - matplotlib недоступен")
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


def _evaluate_checkpoint(model_path: str, env_config: dict, episodes: int = 100, seeds: Optional[list[int]] = None,
                         return_curve: bool = False, log_trajectories_dir: Optional[str] = None, log_corridors: bool = False) -> tuple[float, float, Optional[list[float]], Optional[list]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Определяем формат файла и загружаем модель
    if model_path.endswith('.zip'):
        # SB3 формат
        model = RecurrentPPO.load(model_path, device=device)
    else:
        # PyTorch формат (.pt) - state_dict
        # Создаем dummy environment для определения размеров
        dummy_env_config = {
            "lengths": {
                "mode": "fixed",
                "max": int(env_config.get("corridor_length", 5))
            },
            "num_corridors": int(env_config.get("num_corridors", 3)),
            "penalty": float(env_config.get("penalty", -0.01)),
            "goal_reward": float(env_config.get("goal_reward", 1.0)),
        }
        dummy_env = EndlessTMazeGym(env_config=dummy_env_config)

        # Создаем модель с правильными размерами на основе checkpoint
        # Из анализа checkpoint: net_arch=[128, 128], lstm_hidden_size=128
        model = RecurrentPPO(
            policy="MlpLstmPolicy",
            env=dummy_env,
            learning_rate=0.0003,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            clip_range_vf=None,
            normalize_advantage=True,
            ent_coef=0.0,
            vf_coef=0.5,
            max_grad_norm=0.5,
            use_sde=False,
            sde_sample_freq=-1,
            target_kl=None,
            stats_window_size=100,
            tensorboard_log=None,
            policy_kwargs={
                "net_arch": [128, 128],  # два слоя по 128 нейронов
                "lstm_hidden_size": 128,  # размер скрытого состояния LSTM
            },
            verbose=0,
            seed=None,
            device=device,
            _init_setup_model=True,
        )

        # Загружаем state_dict в политику модели
        state_dict = torch.load(model_path, map_location=device, weights_only=True)
        model.policy.load_state_dict(state_dict)

        dummy_env.close()

    model.policy.eval()

    successes = []
    ep_rewards = []
    want_curve = bool(return_curve or log_trajectories_dir)
    per_episode_series = []
    per_episode_corridor_series = []

    if log_trajectories_dir:
        os.makedirs(log_trajectories_dir, exist_ok=True)

    goal_reward = float(env_config.get("goal_reward", 1.0))
    corr_len = int(env_config.get("lengths", {}).get("max", 5))
    n_corr = int(env_config.get("num_corridors", 5))

    for ep in range(int(episodes)):
        seed = seeds[ep] if (seeds and ep < len(seeds)) else None
        env_config_full = {
            "lengths": {
                "mode": "fixed",
                "max": corr_len
            },
            "num_corridors": n_corr,
            "penalty": float(env_config.get("penalty", -0.01)),
            "goal_reward": goal_reward,
        }
        env = EndlessTMazeGym(env_config=env_config_full, seed=seed)
        obs, _ = env.reset()
        done = False
        state = None
        episode_starts = np.ones((1,), dtype=bool)
        last_r = 0.0
        series = []
        cum_succ = 0.0
        ep_cum_corridors = 0
        ep_corridor_series = []
        traj_file = None
        if log_trajectories_dir:
            traj_file = open(os.path.join(log_trajectories_dir, f"episode-{ep+1:03d}.txt"), "w")
            traj_file.write(f"seed={seed}\n")
            traj_file.write(f"env_config={json.dumps(env_config)}\n")
            traj_file.write("timestep,action,reward\n")
        t = 0
        while not done:
            t += 1
            action, state = model.predict(obs, state=state, episode_start=episode_starts, deterministic=True)
            obs, r, terminated, truncated, _ = env.step(action)
            done = bool(terminated or truncated)
            episode_starts[0] = done
            last_r = float(r)
            if traj_file is not None:
                try:
                    action_int = int(action[0]) if hasattr(action, "__len__") else int(action)
                except Exception:
                    action_int = int(action)
                traj_file.write(f"{t},{action_int},{float(r):.6f}\n")
            if want_curve:
                if float(r) >= goal_reward - 1e-9:
                    cum_succ += 1.0
                series.append(cum_succ)

            if log_corridors:
                try:
                    if float(r) > 0.05:
                        ep_cum_corridors += 1
                except Exception:
                    pass
                ep_corridor_series.append(ep_cum_corridors)
        if traj_file is not None:
            traj_file.close()
        env.close()
        successes.append(1.0 if last_r > 0.0 else 0.0)
        ep_rewards.append(cum_succ if n_corr > 1 else last_r)
        if want_curve:
            per_episode_series.append(series)
        if log_corridors:
            per_episode_corridor_series.append(ep_corridor_series)

    sr = float(np.mean(successes)) if successes else 0.0
    mr = float(np.mean(ep_rewards)) if ep_rewards else 0.0

    avg_curve = None
    if want_curve:
        max_len = max((len(s) for s in per_episode_series), default=0)
        avg_curve = []
        for i in range(max_len):
            vals = [s[i] if i < len(s) else (s[-1] if s else 0.0) for s in per_episode_series]
            avg_curve.append(float(np.mean(vals)) if vals else 0.0)

    corridor_completion = None
    if log_corridors:
        corridor_completion = calculate_corridor_completion_metric(per_episode_corridor_series, env_config)

    return sr, mr, (avg_curve if (return_curve or log_trajectories_dir) else None), corridor_completion


def main():
    parser = argparse.ArgumentParser(description="Validate PPO-LSTM checkpoints (SB3) with GTRXL-like outputs")
    parser.add_argument("--name", type=str, required=True, help="Base model prefix (used to filter checkpoints in ./models)")
    parser.add_argument("--episodes", type=int, default=100, help="Episodes per scenario")
    parser.add_argument("--exp_id", type=str, default=None, help="Evaluate only a specific scenario id")
    parser.add_argument("--run_filter", type=str, default=None, help="Substring filter on checkpoint filename")
    parser.add_argument("--batch", action="store_true", help="Evaluate all matching checkpoints and write CSVs")
    parser.add_argument("--env_config", type=str, default=None, help="JSON env config override {\"num_corridors\":5,\"max_length\":10}")
    parser.add_argument("--paths", type=str, nargs='*', default=None, help="Explicit checkpoint path(s) or glob(s)")
    parser.add_argument("--model_name", type=str, default="ppo-lstm", help="Model name for output folder structure")
    parser.add_argument("--log_corridors", action="store_true", help="Log cumulative success trajectories and curves")
    args = parser.parse_args()

    # Изменяем директорию моделей на ../models (из ppo_lstm в корень проекта)
    model_dir = "../models"
    all_model_paths = []
    for model_file in glob.glob(os.path.join(model_dir, "*.pt")):
        model_name = os.path.splitext(os.path.basename(model_file))[0]
        if model_name.startswith(args.name):
            all_model_paths.append(model_file)
    all_model_paths = sorted(all_model_paths)

    # Также ищем .zip файлы для совместимости
    for model_file in glob.glob(os.path.join(model_dir, "*.zip")):
        model_name = os.path.splitext(os.path.basename(model_file))[0]
        if model_name.startswith(args.name):
            all_model_paths.append(model_file)
    all_model_paths = sorted(set(all_model_paths))  # Убираем дубликаты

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
    else:
        model_paths = all_model_paths

    if args.run_filter:
        model_paths = [p for p in model_paths if args.run_filter in os.path.basename(p)]

    if not model_paths:
        print("No checkpoints found for validation.")
        return

    if args.exp_id is not None:
        try:
            exp_id_int = int(str(args.exp_id).strip())
            scenarios_iter = [s for s in VALIDATION_ENV_CONFIGS if int(s.get("id")) == exp_id_int]
            if not scenarios_iter:
                print("No scenario matched exp_id; defaulting to all.")
                scenarios_iter = VALIDATION_ENV_CONFIGS
        except Exception:
            scenarios_iter = VALIDATION_ENV_CONFIGS
    else:
        scenarios_iter = VALIDATION_ENV_CONFIGS

    if args.env_config is not None:
        try:
            custom_env = json.loads(args.env_config)
            scenarios_iter = [{"id": "custom", **custom_env}]
            print(f"Using custom env config: {custom_env}")
        except json.JSONDecodeError as e:
            print(f"Failed to parse --env_config JSON: {e}")
            return

    root_sr = os.path.join("dataframes", args.model_name, "success_rate")
    root_mr = os.path.join("dataframes", args.model_name, "mean_reward")
    root_corr = os.path.join("dataframes-cumulative", "corridors", args.model_name)
    os.makedirs(root_sr, exist_ok=True)
    os.makedirs(root_mr, exist_ok=True)
    os.makedirs(root_corr, exist_ok=True)

    scenario_ids = [s.get("id") for s in scenarios_iter]
    table_sr: dict[str, dict[int, float]] = {}
    table_mr: dict[str, dict[int, float]] = {}
    table_corridor_completion: dict[str, dict[int, list]] = {}
    scenario_to_run_curves: dict[int, dict[str, list[float]]] = {}

    print(f"[Batch] Found {len(model_paths)} checkpoint(s)")
    for model_path in tqdm(model_paths, desc="Checkpoints"):
        run_name = os.path.splitext(os.path.basename(model_path))[0]
        table_sr[run_name] = {}
        table_mr[run_name] = {}
        table_corridor_completion[run_name] = {}

        for scenario in tqdm(scenarios_iter, desc=f"{run_name}", leave=False):
            env_config = _scenario_to_env_config(scenario)
            try:
                sr, mr, _, corridor_completion = _evaluate_checkpoint(
                    model_path,
                    env_config,
                    episodes=int(args.episodes),
                    seeds=VALIDATION_EPISODE_SEEDS,
                    return_curve=False,
                    log_trajectories_dir=None,
                    log_corridors=bool(args.log_corridors),
                )
            except Exception as e:
                print(f"  !! Error: run={run_name}, scenario_id={scenario['id']}: {e}")
                sr, mr, corridor_completion = None, None, None
            sid = scenario.get("id")
            sid_int = int(sid) if isinstance(sid, (int, str)) and str(sid).isdigit() else sid
            table_sr[run_name][sid_int] = float(sr) if sr is not None else float("nan")
            table_mr[run_name][sid_int] = float(mr) if mr is not None else float("nan")
            table_corridor_completion[run_name][sid_int] = corridor_completion if corridor_completion is not None else []

            if args.log_corridors:
                try:
                    scenario_to_run_curves.setdefault(sid_int, {})
                    traj_dir = os.path.join(
                        "dataframes-cumulative",
                        "trajectories",
                        args.model_name,
                        f"cor_{env_config['num_corridors']}_len_{env_config['corridor_length']}_{scenario.get('mode','fixed')}",
                        run_name,
                    )
                    _, _, curve, _ = _evaluate_checkpoint(
                        model_path,
                        env_config,
                        episodes=int(args.episodes),
                        seeds=VALIDATION_EPISODE_SEEDS,
                        return_curve=True,
                        log_trajectories_dir=traj_dir,
                        log_corridors=False,  # В этом месте corridor completion не нужен
                    )
                    scenario_to_run_curves[sid_int][run_name] = curve or []
                except Exception as e:
                    print(f"  !! Curve logging failed for run={run_name}, scenario_id={scenario['id']}: {e}")

    # Write CSVs
    base = args.name
    sr_csv_path = os.path.join(root_sr, f"{base}_success_rate.csv")
    mr_csv_path = os.path.join(root_mr, f"{base}_mean_reward.csv")

    header = ["run"] + [f"scenario_{sid}" for sid in scenario_ids]
    with open(sr_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for run_name in sorted(table_sr.keys()):
            row = [run_name]
            for sid in scenario_ids:
                val = table_sr[run_name].get(int(sid), float("nan")) if isinstance(sid, int) else table_sr[run_name].get(sid, float("nan"))
                row.append(f"{float(val):.6f}" if val == val else "nan")
            writer.writerow(row)

    with open(mr_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for run_name in sorted(table_mr.keys()):
            row = [run_name]
            for sid in scenario_ids:
                val = table_mr[run_name].get(int(sid), float("nan")) if isinstance(sid, int) else table_mr[run_name].get(sid, float("nan"))
                row.append(f"{float(val):.6f}" if val == val else "nan")
            writer.writerow(row)

    # Сохраним corridor completion данные
    if args.log_corridors:
        for scenario in scenarios_iter:
            sid = scenario.get("id")
            sid_int = int(sid) if isinstance(sid, (int, str)) and str(sid).isdigit() else sid
            scenario_dir_name = f"cor_{scenario.get('num_corridors')}_len_{scenario.get('max_length')}_{scenario.get('mode','fixed')}"
            corr_csv_path = os.path.join(root_corr, f"{scenario_dir_name}_corridor_scores.csv")

            # Соберем данные для всех запусков этого сценария
            run_to_corridor_data = {}
            max_corridors = 0
            for run_name in table_corridor_completion.keys():
                corridor_data = table_corridor_completion[run_name].get(sid_int, [])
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

    if args.log_corridors and scenario_to_run_curves:
        for scenario in scenarios_iter:
            sid = scenario.get("id")
            sid_int = int(sid) if isinstance(sid, (int, str)) and str(sid).isdigit() else sid
            run_to_curve = scenario_to_run_curves.get(sid_int, {})
            if not run_to_curve:
                continue
            out_csv = os.path.join(root_corr, f"cor_{scenario.get('num_corridors')}_len_{scenario.get('max_length')}_{scenario.get('mode','fixed')}_best_ckpt_corridors_vs_timestep.csv")
            run_names_sorted = sorted(run_to_curve.keys())
            max_len = max((len(c) for c in run_to_curve.values()), default=0)
            with open(out_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["timestep"] + run_names_sorted)
                for ts in range(1, max_len + 1):
                    row = [ts]
                    for rn in run_names_sorted:
                        curve = run_to_curve.get(rn, [])
                        val = curve[ts - 1] if (ts - 1) < len(curve) else (curve[-1] if curve else 0.0)
                        row.append(f"{float(val):.6f}")
                    writer.writerow(row)

    print("Validation complete.")


if __name__ == "__main__":
    main()


