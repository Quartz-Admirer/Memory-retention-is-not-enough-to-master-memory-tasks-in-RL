import gymnasium as gym
from gymnasium import spaces
import random
import numpy as np

_ACTIONS = {"UP": 0, "DOWN": 1, "LEFT": 2, "RIGHT": 3, "INTERACT": 4}

class ColorCubeEnv(gym.Env):
    def __init__(self, num_cubes, grid_size, num_subepisodes, teleport_chance=0.3, distance_penalty=-0.01, not_pick_penalty=-0.1, max_steps=150):
        super().__init__()
        
        assert num_cubes > 0, "Number of cubes must be positive."
        assert grid_size * grid_size >= num_cubes, "Grid is too small for the number of cubes."
        
        self.num_subepisodes = num_subepisodes
        self.num_cubes = num_cubes
        self.grid_size = grid_size
        self.num_colors = num_cubes 
        self.teleport_chance = teleport_chance
        self.distance_penalty = distance_penalty
        self.not_pick_penalty = not_pick_penalty
        self.max_steps = max_steps

        self.action_space = spaces.Discrete(len(_ACTIONS))
        self.observation_space = spaces.Dict({
            "agent_pos": spaces.Box(low=0, high=self.grid_size - 1, shape=(2,), dtype=np.int32),
            "target_color": spaces.Discrete(self.num_colors),
            "full_state_update": spaces.Box(
                low=-1, 
                high=max(self.grid_size - 1, self.num_colors - 1),
                shape=(self.num_cubes, 3), 
                dtype=np.int32
            )
        })

        self._agent_position = None
        self._cubes = None
        self._target_color = None
        self._iteration = None
        self._total_reward = None
        self._step_count = None
    
    def _get_obs(self, full_update=False):
        if full_update:
            state_update = np.array([[c[1][0], c[1][1], c[2]] for c in self._cubes], dtype=np.int32)
        else:
            state_update = np.full((self.num_cubes, 3), -1, dtype=np.int32)
            
        return {
            "agent_pos": np.array(self._agent_position, dtype=np.int32),
            "target_color": self._target_color,
            "full_state_update": state_update
        }

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._agent_position = [self.grid_size // 2, self.grid_size // 2]
        
        all_possible_coords = [[x, y] for x in range(self.grid_size) for y in range(self.grid_size)]
        all_coords = random.sample(all_possible_coords, k=self.num_cubes)
        colors = random.sample(range(self.num_colors), self.num_cubes)

        self._cubes = []
        for i in range(self.num_cubes):
            self._cubes.append([i, all_coords[i], colors[i]])

        self._target_color = random.choice(colors)
        self._iteration = 0
        self._total_reward = 0.0
        self._step_count = 0
        
        return self._get_obs(full_update=True), {}

    def step(self, action):
        reward = 0.0
        teleport_occurred = False
        terminated = False
        truncated = False
        # Target position before applying action/teleport
        target_cube_pos_before = next((c[1] for c in self._cubes if c[2] == self._target_color), None)
        agent_pos_before = list(self._agent_position)
        # Penalize if standing on the target but not picking it up
        if target_cube_pos_before is not None and agent_pos_before == target_cube_pos_before and action != _ACTIONS["INTERACT"]:
            reward += self.not_pick_penalty
        
        if action < _ACTIONS["INTERACT"]:
            pos = self._agent_position
            if action == _ACTIONS["UP"]: pos[1] += 1
            elif action == _ACTIONS["DOWN"]: pos[1] -= 1
            elif action == _ACTIONS["LEFT"]: pos[0] -= 1
            elif action == _ACTIONS["RIGHT"]: pos[0] += 1
            self._agent_position = np.clip(pos, 0, self.grid_size - 1).tolist()
            # Distance penalty if agent moved farther from current target (Manhattan distance)
            if target_cube_pos_before is not None:
                dist_before = abs(agent_pos_before[0] - target_cube_pos_before[0]) + abs(agent_pos_before[1] - target_cube_pos_before[1])
                dist_after = abs(self._agent_position[0] - target_cube_pos_before[0]) + abs(self._agent_position[1] - target_cube_pos_before[1])
                if dist_after > dist_before:
                    reward += self.distance_penalty
                reward-=0.01
        
        elif action == _ACTIONS["INTERACT"]:
            target_cube_pos = next((c[1] for c in self._cubes if c[2] == self._target_color), None)
            if self._agent_position == target_cube_pos:
                reward = 1.0
                self._iteration += 1
                self._teleport_cube(target_cube_pos)
                teleport_occurred = True
                
                remaining_colors = [c[2] for c in self._cubes if c[2] != self._target_color]
                if remaining_colors:
                    self._target_color = random.choice(remaining_colors)
            else:
                reward = -0.1

        self._total_reward += reward


        if not teleport_occurred and random.random() < self.teleport_chance:
            non_target_cubes = [c for c in self._cubes if c[2] != self._target_color]
            if non_target_cubes:
                cube_to_move = random.choice(non_target_cubes)
                self._teleport_cube(cube_to_move[1])
                teleport_occurred = True

        if self._iteration >= self.num_subepisodes:
            terminated = True

        # Step-limit based truncation
        self._step_count += 1
        if not terminated and self._step_count >= self.max_steps:
            truncated = True

        
        observation = self._get_obs(full_update=teleport_occurred)
        info = {}
        if terminated or truncated:
            info = {"success": 1.0 if terminated and not truncated else 0.0}
        return observation, reward, terminated, truncated, info

    def _teleport_cube(self, old_pos):
        occupied_coords = {tuple(c[1]) for c in self._cubes}
        all_coords = {(x, y) for x in range(self.grid_size) for y in range(self.grid_size)}
        free_coords = list(all_coords - occupied_coords)
        
        if free_coords:
            new_pos = random.choice(free_coords)
            for cube in self._cubes:
                if cube[1] == old_pos:
                    cube[1] = list(new_pos)
                    break




class ColorCubeFlatEnv(gym.Env):
    """
    Wrapper around ColorCubeEnv that flattens the Dict observation into a fixed-size vector.

    Vector layout (length = 2 + num_colors + 3 * num_cubes; note num_colors == num_cubes):
    - [0:2]         -> agent (x, y) normalized to [0, 1]
    - [2:2+K]       -> one-hot of target_color (K = num_colors)
    - [2+K:]        -> per-cube triplets [x_norm, y_norm, color_norm] for each of num_cubes
                       if value was unknown (-1), the triplet is [-1, -1, -1]
    """

    def __init__(self, env_config, seed=None):
        super().__init__()

        self.num_cubes = int(env_config.get("num_cubes", 4))
        self.grid_size = int(env_config.get("grid_size", 5))
        self.num_subepisodes = int(env_config.get("num_subepisodes", 10))
        self.teleport_chance = float(env_config.get("teleport_chance", 0.3))
        self.distance_penalty = float(env_config.get("distance_penalty", -0.01))
        self.not_pick_penalty = float(env_config.get("not_pick_penalty", -0.1))
        self.max_steps = int(env_config.get("max_steps", 500))

        # Underlying env
        self._env = ColorCubeEnv(
            num_cubes=self.num_cubes,
            grid_size=self.grid_size,
            num_subepisodes=self.num_subepisodes,
            teleport_chance=self.teleport_chance,
            distance_penalty=self.distance_penalty,
            not_pick_penalty=self.not_pick_penalty,
            max_steps=self.max_steps,
        )

        # Vector observation size
        self.num_colors = self.num_cubes
        self._vec_obs_dim = 2 + self.num_colors + 3 * self.num_cubes

        low = np.full((self._vec_obs_dim,), -1.0, dtype=np.float32)
        high = np.full((self._vec_obs_dim,), 1.0, dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.action_space = self._env.action_space

        if seed is not None:
            self.reset(seed=seed)

    def _flatten_obs(self, obs):
        gx = max(1, self.grid_size - 1)
        kc = max(1, self.num_colors - 1)

        # Agent position normalized
        agent = obs["agent_pos"]
        ax = float(agent[0]) / gx
        ay = float(agent[1]) / gx

        # One-hot target color
        target = int(obs["target_color"]) if self.num_colors > 0 else 0
        one_hot = np.zeros((self.num_colors,), dtype=np.float32)
        if 0 <= target < self.num_colors:
            one_hot[target] = 1.0

        # Full state update -> normalized triplets
        fsu = obs["full_state_update"]
        flat_trips = []
        for i in range(self.num_cubes):
            x, y, c = fsu[i]
            if x < 0 or y < 0 or c < 0:
                flat_trips.extend([-1.0, -1.0, -1.0])
            else:
                flat_trips.append(float(x) / gx)
                flat_trips.append(float(y) / gx)
                flat_trips.append(float(c) / kc if kc > 0 else 0.0)

        vec = np.concatenate([
            np.array([ax, ay], dtype=np.float32),
            one_hot.astype(np.float32),
            np.array(flat_trips, dtype=np.float32),
        ]).astype(np.float32)

        return vec

    def reset(self, *, seed=None, options=None):
        obs, info = self._env.reset(seed=seed, options=options)
        return self._flatten_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self._env.step(action)
        return self._flatten_obs(obs), reward, terminated, truncated, info