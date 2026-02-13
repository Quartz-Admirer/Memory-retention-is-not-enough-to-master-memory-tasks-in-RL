import numpy as np
import os
import pickle
import time
import json
import torch

from collections import deque
from torch import optim
from torch.utils.tensorboard import SummaryWriter

from buffer import Buffer
from model import ActorCriticModel
from utils import batched_index_select, create_env, polynomial_decay, process_episode_info
from worker import Worker

class PPOTrainer:
    def __init__(self, config:dict, run_id:str="run", device:torch.device=torch.device("cpu")) -> None:
        """
        Initializes all components, adapting to YAML file structure.
        """
        self.config = config
        self.device = device
        self.run_id = run_id
        
        if "defaults" in config:
            print("Detected nested config structure with 'defaults'.")
            self.defaults_config = config["defaults"]
            self.train_env_config = config["train_env"]
            self.ppo_config = self.defaults_config
        else:
            print("Detected flat config structure.")
            self.ppo_config = config
            self.train_env_config = config["environment"]

        self.num_workers = self.ppo_config["n_workers"]
        self.worker_steps = self.ppo_config["worker_steps"]
        self.lr_schedule = config["learning_rate_schedule"]
        self.beta_schedule = config["beta_schedule"]
        self.cr_schedule = config["clip_range_schedule"]
        
        self.transformer_config = config["transformer"]
        self.memory_length = self.transformer_config["memory_length"]
        self.num_blocks = self.transformer_config["num_blocks"]
        self.embed_dim = self.transformer_config["embed_dim"]
        
        self.validation_config = config.get("validation", {"enabled": False})

        if not os.path.exists("./summaries"):
            os.makedirs("./summaries")
        timestamp = time.strftime("/%Y%m%d-%H%M%S")
        self.writer = SummaryWriter("./summaries/" + run_id + timestamp)

        print("Step 1: Init dummy environment for spaces")
        dummy_env = create_env(self.train_env_config)
        observation_space = dummy_env.observation_space
        self.action_space_shape = (dummy_env.action_space.n,)
        self.max_episode_length = dummy_env.max_episode_steps
        self.obs_dim = observation_space.shape[0]
        dummy_env.close()

        print("Step 2: Init buffer")
        self.buffer = Buffer(self.config, observation_space, self.action_space_shape, self.max_episode_length, self.device)

        print("Step 3: Init model and optimizer")
        self.model = ActorCriticModel(config, observation_space, self.action_space_shape, self.max_episode_length).to(self.device)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.lr_schedule["initial"])

        print("Step 4: Init training workers")
        self.workers = [Worker(self.train_env_config) for _ in range(self.num_workers)]
        self.obs = np.zeros((self.num_workers,) + observation_space.shape, dtype=np.float32)
        for w, worker in enumerate(self.workers):
            worker.child.send(("reset", None))
            self.obs[w], _ = worker.child.recv()

        self.worker_ids = range(self.num_workers)
        self.worker_current_episode_step = torch.zeros((self.num_workers, ), dtype=torch.long)
        self.memory = torch.zeros((self.num_workers, self.max_episode_length, self.num_blocks, self.embed_dim), dtype=torch.float32, device=self.device)
        self.memory_mask = torch.tril(torch.ones((self.memory_length, self.memory_length), dtype=torch.bool, device=self.device), diagonal=0)
        self.memory_indices = self._create_memory_indices().to(self.device)
        
        # Track best validation performance
        self.best_val_metric = -float('inf')
        self.best_val_metric_name = self.validation_config.get("best_model_metric", "success_mean")

    def _create_memory_indices(self) -> torch.Tensor:
        if self.max_episode_length <= self.memory_length:
            return torch.arange(0, self.memory_length).unsqueeze(0).repeat(self.max_episode_length, 1).long()
            
        repetitions = torch.repeat_interleave(torch.arange(0, self.memory_length).unsqueeze(0), self.memory_length - 1, dim=0).long()
        indices = torch.stack([torch.arange(i, i + self.memory_length) for i in range(self.max_episode_length - self.memory_length + 1)]).long()
        return torch.cat((repetitions, indices))

    def run_training(self) -> None:
        print(f"Step 5: Starting training using {self.device}")
        episode_infos = deque(maxlen=100)

        for update in range(self.ppo_config["updates"]):
            # Validation: only run if enabled, after first update, and at specified intervals
            val_every = self.validation_config.get("val_every", 50)
            if self.validation_config.get("enabled", False) and update > 0 and update % val_every == 0:
                print(f"\n[Validation Trigger] Update {update}/{self.ppo_config['updates']} (val_every={val_every})")
                self.run_validation(model=self.model, update_step=update)

            learning_rate = polynomial_decay(self.lr_schedule["initial"], self.lr_schedule["final"], self.lr_schedule["max_decay_steps"], self.lr_schedule["power"], update)
            beta = polynomial_decay(self.beta_schedule["initial"], self.beta_schedule["final"], self.beta_schedule["max_decay_steps"], self.beta_schedule["power"], update)
            clip_range = polynomial_decay(self.cr_schedule["initial"], self.cr_schedule["final"], self.cr_schedule["max_decay_steps"], self.cr_schedule["power"], update)

            sampled_episode_info = self._sample_training_data()
            self.buffer.prepare_batch_dict()

            training_stats, grad_info = self._train_epochs(learning_rate, clip_range, beta)
            if training_stats:
                training_stats = np.mean(training_stats, axis=0)
            
            episode_infos.extend(sampled_episode_info)
            self._log_stats(update, training_stats, process_episode_info(episode_infos), grad_info)

        self._save_model()

    def run_validation(self, model_path: str = None, model: ActorCriticModel = None, update_step: int = 0) -> None:
        print("\n--- Running Validation ---")
        
        val_env_overrides = self.validation_config.get("env")
        if not val_env_overrides:
            print("Warning: 'validation.env' configuration not found. Skipping validation.")
            self.model.train()
            return
        # Merge with training env to ensure identical observation dimensionality
        val_env_config = dict(self.train_env_config)
        val_env_config.update(val_env_overrides)
        
        # Print appropriate config based on environment type
        env_name = val_env_config.get('name', 'endless_tmaze')
        if env_name in ('rune_tmaze', 'rune_multi_corridor'):
            if env_name == 'rune_tmaze':
                print(f"Validation env config: name={env_name}, max_length={val_env_config.get('max_length')}, "
                      f"min_length={val_env_config.get('min_length')}, rune_counts={val_env_config.get('rune_counts')}")
            elif env_name == 'rune_multi_corridor':
                print(f"Validation env config: name={env_name}, n_dims={val_env_config.get('n_dims')}, "
                      f"num_invert_runes={val_env_config.get('num_invert_runes')}, max_len={val_env_config.get('max_len')}")
        else:
            print(f"Validation env config: num_corridors={val_env_config.get('num_corridors')}, "
                  f"lengths={val_env_config.get('lengths')}")

        if model is None:
            if model_path and os.path.exists(model_path):
                state_dict, _ = pickle.load(open(model_path, "rb"))
                self.model.load_state_dict(state_dict)
                print(f"Loaded model from {model_path} for validation.")
            else:
                print(f"Warning: Model file not found at {model_path}. Skipping validation.")
                return
        
        self.model.eval()

        val_env = create_env(val_env_config)
        # Support both num_episodes and n_eval_episodes (for compatibility)
        if "num_episodes" in self.validation_config:
            num_episodes = int(self.validation_config["num_episodes"])
        elif "n_eval_episodes" in self.validation_config:
            num_episodes = int(self.validation_config["n_eval_episodes"])
        else:
            num_episodes = 10
        
        episode_rewards, episode_lengths, episode_successes = [], [], []
        
        # Pre-compute full memory indices for the entire episode
        mem_indices_full = torch.arange(0, self.max_episode_length).long().to(self.device)

        for ep in range(num_episodes):
            print(f"Validation episode {ep + 1}/{num_episodes}")
            obs, _ = val_env.reset()
            terminated, truncated = False, False
            
            memory = torch.zeros((1, self.max_episode_length, self.num_blocks, self.embed_dim), device=self.device)
            current_step = 0

            while not (terminated or truncated):
                # Safety guard to avoid any accidental infinite loops
                if current_step >= self.max_episode_length:
                    truncated = True
                    # Try to get info from last step if available
                    if 'info' not in locals() or info is None:
                        info = {}
                    info.update({"reward": 0.0, "length": current_step, "success": 0.0})
                    break

                with torch.no_grad():
                    # Ensure observation matches the model's expected input size
                    obs_arr = np.asarray(obs, dtype=np.float32)
                    if obs_arr.shape[0] != self.obs_dim:
                        if obs_arr.shape[0] < self.obs_dim:
                            pad_width = self.obs_dim - obs_arr.shape[0]
                            obs_arr = np.pad(obs_arr, (0, pad_width), mode='constant', constant_values=0.0)
                        else:
                            obs_arr = obs_arr[:self.obs_dim]
                    obs_tensor = torch.from_numpy(obs_arr).unsqueeze(0).to(self.device)
                    
                    # Dynamic memory window: from max(0, current_step - memory_length + 1) to current_step + 1
                    mem_indices_step = mem_indices_full[max(0, current_step - self.memory_length + 1) : current_step + 1].unsqueeze(0)
                    current_seq_len = mem_indices_step.shape[1]
                    
                    # Get mask row and trim to current sequence length
                    full_mask_row = self.memory_mask[min(current_step, self.memory_length - 1)]
                    mem_mask_step = full_mask_row[:current_seq_len].unsqueeze(0)
                    
                    sliced_memory = batched_index_select(memory, 1, mem_indices_step)

                    policy, _, new_mem_item = self.model(obs_tensor, sliced_memory, mem_mask_step, mem_indices_step)
                    
                    memory[0, current_step] = new_mem_item.squeeze(0)
                    action_array = torch.stack([b.sample() for b in policy], dim=1).cpu().numpy()[0]
                    # For Discrete action space, extract scalar from array
                    if isinstance(action_array, np.ndarray):
                        if action_array.size == 1:
                            action = int(action_array.item())
                        elif len(action_array) > 0:
                            action = int(action_array[0])
                        else:
                            action = int(action_array.item() if action_array.size > 0 else 0)
                    else:
                        action = int(action_array)
                
                obs, reward, terminated, truncated, info = val_env.step(action)
                current_step += 1
                
                # Track cumulative reward if not in info
                if 'cumulative_reward' not in locals():
                    cumulative_reward = 0.0
                cumulative_reward += float(reward)
            
            # Collect episode statistics
            # Use info if available, otherwise use tracked values
            if info and isinstance(info, dict):
                ep_reward = info.get("reward", cumulative_reward if 'cumulative_reward' in locals() else 0.0)
                ep_length = info.get("length", current_step)
                ep_success = info.get("success", 1.0 if terminated and reward > 0 else 0.0)
            else:
                ep_reward = cumulative_reward if 'cumulative_reward' in locals() else 0.0
                ep_length = current_step
                ep_success = 1.0 if terminated and 'reward' in locals() and reward > 0 else 0.0
            
            episode_rewards.append(ep_reward)
            episode_lengths.append(ep_length)
            episode_successes.append(ep_success)

        val_env.close()
        
        val_metrics = {}
        if episode_rewards:
            mean_reward = np.mean(episode_rewards)
            mean_length = np.mean(episode_lengths)
            mean_success = np.mean(episode_successes)
            
            val_metrics = {
                "reward_mean": mean_reward,
                "length_mean": mean_length,
                "success_mean": mean_success
            }
            
            self.writer.add_scalar("validation/reward_mean", mean_reward, update_step)
            self.writer.add_scalar("validation/length_mean", mean_length, update_step)
            self.writer.add_scalar("validation/success_mean", mean_success, update_step)
            
            print(f"Validation @ step {update_step}: Reward={mean_reward:.2f}, Length={mean_length:.1f}, Success={mean_success:.2f}")
            
            # Save best model based on configured metric
            current_metric = val_metrics.get(self.best_val_metric_name, mean_success)
            if current_metric > self.best_val_metric:
                self.best_val_metric = current_metric
                self._save_best_model(update_step, current_metric)
                print(f"  ✓ New best {self.best_val_metric_name}: {current_metric:.4f}")

        self.model.train()
        print("--- Validation Complete ---\n")
        return val_metrics

    def _sample_training_data(self) -> list:
        episode_infos = []
        
        self.buffer.memories = [self.memory[w] for w in range(self.num_workers)]
        for w in range(self.num_workers):
            self.buffer.memory_index[w] = w

        for t in range(self.worker_steps):
            with torch.no_grad():
                self.buffer.obs[:, t] = torch.from_numpy(self.obs).to(self.device)
                clamped_steps = torch.clamp(self.worker_current_episode_step, 0, self.memory_length - 1)
                self.buffer.memory_mask[:, t] = self.memory_mask[clamped_steps]
                self.buffer.memory_indices[:, t] = self.memory_indices[self.worker_current_episode_step]
                sliced_memory = batched_index_select(self.memory, 1, self.buffer.memory_indices[:,t])
                
                policy, value, memory_item = self.model(torch.from_numpy(self.obs).to(self.device), sliced_memory, self.buffer.memory_mask[:, t], self.buffer.memory_indices[:,t])
                
                self.memory[self.worker_ids, self.worker_current_episode_step] = memory_item

                actions = [b.sample() for b in policy]
                log_probs = [b.log_prob(a) for b, a in zip(policy, actions)]
                
                self.buffer.actions[:, t] = torch.stack(actions, dim=1)
                self.buffer.log_probs[:, t] = torch.stack(log_probs, dim=1)
                self.buffer.values[:, t] = value

            for w, worker in enumerate(self.workers):
                action = self.buffer.actions[w, t].cpu().numpy()
                # For Discrete action space, action_space_shape = (n,) creates array of n actions
                # But we need only the first action (or convert to scalar if single element)
                if isinstance(action, np.ndarray):
                    if action.size == 1:
                        action = int(action.item())
                    elif len(action) > 0:
                        # Take first action from multi-discrete array
                        action = int(action[0])
                    else:
                        action = int(action.item() if action.size > 0 else 0)
                else:
                    action = int(action)
                worker.child.send(("step", action))

            for w, worker in enumerate(self.workers):
                obs_new, reward, terminated, truncated, info = worker.child.recv()
                
                self.buffer.rewards[w, t] = reward
                self.buffer.dones[w, t] = terminated

                if terminated or truncated:
                    self.worker_current_episode_step[w] = 0
                    if info:
                        episode_infos.append(info)
                    
                    worker.child.send(("reset", None))
                    obs_new, _ = worker.child.recv()
                    
                    mem_index = int(self.buffer.memory_index[w, t].item())
                    if mem_index < len(self.buffer.memories):
                        self.buffer.memories[mem_index] = self.buffer.memories[mem_index].clone()
                    
                    self.memory[w].zero_()
                    
                    if t < self.worker_steps - 1:
                        self.buffer.memories.append(self.memory[w])
                        self.buffer.memory_index[w, t + 1:] = len(self.buffer.memories) - 1
                else:
                    self.worker_current_episode_step[w] += 1
                
                self.obs[w] = np.asarray(obs_new, dtype=np.float32)

        last_value = self.get_last_value()
        self.buffer.calc_advantages(last_value, self.ppo_config["gamma"], self.ppo_config["lamda"])

        return episode_infos

    def get_last_value(self) -> torch.Tensor:
        """
        Correctly computes value of the last state using
        properly sliced memory window.
        """
        with torch.no_grad():
            obs_tensor = torch.from_numpy(self.obs).to(self.device)

            indices_tensor = self.memory_indices[self.worker_current_episode_step]

            sliced_memory = batched_index_select(self.memory, 1, indices_tensor)

            mask_tensor = self.memory_mask[torch.clamp(self.worker_current_episode_step, 0, self.memory_length - 1)]

            _, last_value, _ = self.model(obs_tensor, sliced_memory, mask_tensor, indices_tensor)

        return last_value

    def _train_epochs(self, learning_rate: float, clip_range: float, beta: float) -> tuple:
        train_info, grad_info = [], {}
        if self.buffer.batch_size == 0:
            return train_info, grad_info
        
        for _ in range(self.ppo_config["epochs"]):
            mini_batch_generator = self.buffer.mini_batch_generator()
            for mini_batch in mini_batch_generator:
                train_info.append(self._train_mini_batch(mini_batch, learning_rate, clip_range, beta))
                for key, value in self.model.get_grad_norm().items():
                    if value is not None:
                        grad_info.setdefault(key, []).append(value)
        return train_info, grad_info

    def _train_mini_batch(self, samples: dict, learning_rate: float, clip_range: float, beta: float) -> list:
        memory = batched_index_select(samples["memories"], 1, samples["memory_indices"])
        policy, value, _ = self.model(samples["obs"], memory, samples["memory_mask"], samples["memory_indices"])

        log_probs, entropies = [], []
        for i, branch in enumerate(policy):
            log_probs.append(branch.log_prob(samples["actions"][:, i]))
            entropies.append(branch.entropy())
        log_probs = torch.stack(log_probs, dim=1)
        entropies = torch.stack(entropies, dim=1).sum(1)

        normalized_advantage = (samples["advantages"] - samples["advantages"].mean()) / (samples["advantages"].std() + 1e-8)
        
        log_ratio = log_probs - samples["log_probs"]
        ratio = torch.exp(log_ratio)
        surr1 = ratio * normalized_advantage.unsqueeze(1)
        surr2 = torch.clamp(ratio, 1.0 - clip_range, 1.0 + clip_range) * normalized_advantage.unsqueeze(1)
        policy_loss = -torch.min(surr1, surr2).mean()

        sampled_return = samples["values"] + samples["advantages"]
        clipped_value = samples["values"] + (value - samples["values"]).clamp(min=-clip_range, max=clip_range)
        vf_loss = torch.max((value - sampled_return) ** 2, (clipped_value - sampled_return) ** 2).mean()

        entropy_bonus = entropies.mean()

        loss = policy_loss + self.ppo_config["value_loss_coefficient"] * vf_loss - beta * entropy_bonus

        for pg in self.optimizer.param_groups:
            pg["lr"] = learning_rate
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.ppo_config["max_grad_norm"])
        self.optimizer.step()

        with torch.no_grad():
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
        clip_fraction = (torch.abs(ratio - 1.0) > clip_range).float().mean()

        return [policy_loss.cpu().data.numpy(),
                vf_loss.cpu().data.numpy(),
                loss.cpu().data.numpy(),
                entropy_bonus.cpu().data.numpy(),
                approx_kl.cpu().data.numpy(),
                clip_fraction.cpu().data.numpy()]
        
    def _log_stats(self, update, training_stats, episode_result, grad_info):
        if training_stats is not None and len(training_stats) > 0 and "reward_mean" in episode_result:
            result_str = (f"Update: {update:4} | "
                          f"Reward: {episode_result['reward_mean']:.2f} | "
                          f"Length: {episode_result['length_mean']:.1f} | "
                          f"Success: {episode_result.get('success_mean', 0):.2f} | "
                          f"Pi_Loss: {training_stats[0]:.3f} | V_Loss: {training_stats[1]:.3f} | "
                          f"Entropy: {training_stats[3]:.3f}")
            print(result_str)

        self._write_training_summary(update, training_stats, episode_result)
        self._write_gradient_summary(update, grad_info)

    def _write_training_summary(self, update, training_stats, episode_result):
        if episode_result:
            for key in episode_result:
                if "std" not in key:
                    self.writer.add_scalar(f"episode/{key}", episode_result[key], update)
        
        if training_stats is not None and len(training_stats) > 0:
            self.writer.add_scalar("losses/total_loss", training_stats[2], update)
            self.writer.add_scalar("losses/policy_loss", training_stats[0], update)
            self.writer.add_scalar("losses/value_loss", training_stats[1], update)
            self.writer.add_scalar("losses/entropy", training_stats[3], update)
            self.writer.add_scalar("training/kl_divergence", training_stats[4], update)
            self.writer.add_scalar("training/clip_fraction", training_stats[5], update)
            self.writer.add_scalar("training/value_mean", torch.mean(self.buffer.values), update)
            self.writer.add_scalar("training/advantage_mean", torch.mean(self.buffer.advantages), update)
        
    def _write_gradient_summary(self, update, grad_info):
        for key, value in grad_info.items():
            if value:
                self.writer.add_scalar(f"gradients/{key}", np.mean(value), update)

    def _save_model(self):
        if not os.path.exists("./models"):
            os.makedirs("./models")
        
        save_path = f"./models/{self.run_id}.nn"
        pickle.dump((self.model.state_dict(), self.config), open(save_path, "wb"))
        print(f"\nModel saved to {save_path}")
    
    def _save_best_model(self, update_step: int, metric_value: float):
        """Save the best model checkpoint based on validation metric."""
        if not os.path.exists("./models"):
            os.makedirs("./models")
        
        save_path = f"./models/best_model_{self.run_id}.nn"
        pickle.dump((self.model.state_dict(), self.config), open(save_path, "wb"))
        
        # Also save a timestamped version for tracking
        timestamped_path = f"./models/best_model_{self.run_id}_step_{update_step}.nn"
        pickle.dump((self.model.state_dict(), self.config), open(timestamped_path, "wb"))
        
        # Save metadata about the best model
        metadata = {
            "update_step": update_step,
            "metric_name": self.best_val_metric_name,
            "metric_value": float(metric_value),
            "model_path": save_path
        }
        metadata_path = f"./models/best_model_{self.run_id}_metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

    def close(self):
        print("Closing trainer and workers...")
        try:
            for worker in self.workers:
                worker.child.send(("close", None))
        except:
            pass
        
        self.writer.close()
        time.sleep(1.0)