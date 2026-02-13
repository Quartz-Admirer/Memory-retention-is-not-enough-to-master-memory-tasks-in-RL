import torch
import os
import json
from docopt import docopt

from trainer import PPOTrainer
from yaml_parser import YamlParser

def main():
    # Command line arguments via docopt
    _USAGE = """
    Usage:
        train.py [options]
        train.py --help
    
    Options:
        --config=<path>            Path to the yaml config file [default: ./configs/endless_tmaze.yaml]
        --run-id=<path>            Specifies the base tag for saving models and logs. If not set, uses run_id from config.
        --env-json=<json>          JSON to override training env config (merged into config.train_env)
        --n-runs=<n>               Override number of runs (repeat training N times)
        --total-steps=<n>          Target total environment steps per run (approximate)
        --cpu                      Force training on CPU [default: False]
    """
    options = docopt(_USAGE)
    config_path = options["--config"]
    cpu = options["--cpu"]
    
    # Parse the yaml config file.
    config = YamlParser(config_path).get_config()
    
    base_run_id = options["--run-id"] if options["--run-id"] else config["run_id"]
    num_runs = int(options["--n-runs"]) if options.get("--n-runs") else config.get("n_runs", 1)

    # Determine the device to be used for training
    device = torch.device("cpu") if cpu or not torch.cuda.is_available() else torch.device("cuda")
    if device.type == 'cuda':
        torch.set_default_tensor_type("torch.cuda.FloatTensor")
    else:
        torch.set_default_tensor_type("torch.FloatTensor")

    # Optional: override environment parameters via JSON
    if options.get("--env-json"):
        try:
            override_env = json.loads(options["--env-json"]) if options["--env-json"] else None
        except Exception as e:
            override_env = None
        if isinstance(override_env, dict):
            # Support both nested structure (defaults/train_env) and flat (environment)
            target_key = "train_env" if "train_env" in config else ("environment" if "environment" in config else None)
            if target_key is not None:
                merged = dict(config.get(target_key, {}))
                merged.update(override_env)
                config[target_key] = merged
                print(f"Applied --env-json override to {target_key}: {override_env}")
                
                # Also apply to validation env if validation is enabled
                if "validation" in config and "env" in config["validation"]:
                    val_merged = dict(config["validation"]["env"])
                    val_merged.update(override_env)
                    config["validation"]["env"] = val_merged
                    print(f"Applied --env-json override to validation.env: {override_env}")

    # Optional: target total steps (~= updates * n_workers * worker_steps); adjust updates accordingly
    if options.get("--total-steps"):
        try:
            target_steps = int(options["--total-steps"]) if options["--total-steps"] else None
        except Exception:
            target_steps = None
        try:
            defaults = config["defaults"] if "defaults" in config else config
            n_workers = int(defaults.get("n_workers", 1))
            worker_steps = int(defaults.get("worker_steps", 1))
            if target_steps and n_workers > 0 and worker_steps > 0:
                new_updates = max(1, target_steps // (n_workers * worker_steps))
                if "defaults" in config:
                    config["defaults"]["updates"] = int(new_updates)
                else:
                    config["updates"] = int(new_updates)
                print(f"Adjusted updates to {new_updates} for ~{target_steps} total steps ({n_workers} workers x {worker_steps} steps)")
        except Exception:
            pass

    # --- Training Loop for Multiple Runs ---
    for i in range(num_runs):
        run_id = f"{base_run_id}_run_{i+1}"
        print(f"\n{'='*40}\n--- Starting Run {i+1}/{num_runs} with ID: {run_id} ---\n{'='*40}\n")
        
        # Initialize the PPO trainer and commence training
        trainer = PPOTrainer(config, run_id=run_id, device=device)
        trainer.run_training()
        trainer.close()
        
    print(f"\nAll {num_runs} training runs are complete.")
    print(f"Best models saved to './models/' with prefix 'best_model_{base_run_id}_...'.")
    print("Use validate_models.py for cross-validation.")

if __name__ == "__main__":
    main()
