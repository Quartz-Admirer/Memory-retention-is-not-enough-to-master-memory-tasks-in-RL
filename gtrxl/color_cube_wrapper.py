"""Gymnasium wrapper for ColorCubeEnv to match GTrXL interface."""
import gymnasium as gym
import numpy as np
from typing import Dict, Any, Tuple, Optional

# Import the base environment
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from color_cube_env import ColorCubeEnv

class ColorCubeGym(gym.Env):
    """Gymnasium wrapper for Color Cube environment."""
    
    def __init__(self, env_config: Dict[str, Any]):
        super().__init__()
        
        # Extract config parameters
        num_cubes = env_config.get("num_cubes", 3)
        grid_size = env_config.get("grid_size", 5)
        num_subepisodes = env_config.get("num_subepisodes", 3)
        teleport_chance = env_config.get("teleport_chance", 0.3)
        distance_penalty = env_config.get("distance_penalty", -0.01)
        not_pick_penalty = env_config.get("not_pick_penalty", -0.1)
        max_steps = env_config.get("max_steps", 150)
        
        # Create base environment  
        self.env = ColorCubeEnv(
            num_cubes=num_cubes,
            grid_size=grid_size,
            num_subepisodes=num_subepisodes,
            teleport_chance=teleport_chance,
            distance_penalty=distance_penalty,
            not_pick_penalty=not_pick_penalty,
            max_steps=max_steps
        )
        
        # Flatten observation space for GTrXL
        # Observation: [agent_x, agent_y, target_color, ...cube states...]
        # Total dim: 2 + 1 + num_cubes*3
        self.obs_dim = 2 + 1 + num_cubes * 3
        self.observation_space = gym.spaces.Box(
            low=-1, high=max(grid_size, num_cubes), 
            shape=(self.obs_dim,), dtype=np.float32
        )
        
        self.action_space = self.env.action_space
        self.max_episode_steps = max_steps
    
    def _flatten_obs(self, obs_dict: Dict) -> np.ndarray:
        """Convert dict observation to flat array."""
        agent_pos = obs_dict["agent_pos"]  # [x, y]
        target = obs_dict["target_color"]   # scalar
        cubes = obs_dict["full_state_update"]  # [num_cubes, 3]
        
        # Flatten: [x, y, target, cube0_x, cube0_y, cube0_color, ...]
        flat = np.concatenate([
            agent_pos,
            [target],
            cubes.flatten()
        ]).astype(np.float32)
        
        return flat
    
    def reset(self, seed: Optional[int] = None) -> Tuple[np.ndarray, Dict]:
        if seed is not None:
            np.random.seed(seed)
        
        obs_dict, info = self.env.reset()
        flat_obs = self._flatten_obs(obs_dict)
        return flat_obs, info
    
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict]:
        obs_dict, reward, terminated, truncated, info = self.env.step(action)
        flat_obs = self._flatten_obs(obs_dict)
        return flat_obs, reward, terminated, truncated, info
    
    def close(self):
        self.env.close()
