import numpy as np
import torch

from torch import nn

from environments.endless_tmaze_env import EndlessTMazeGym
from environments.rune_tmaze import TMazeRuneFlatEnv

# Import Color Cube wrapper from gtrxl directory
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))
from color_cube_wrapper import ColorCubeGym

# Import rune-multi-corridor with special handling for hyphenated filename
import importlib.util
def _import_rune_multi_corridor():
    """Import RuneMultiCorridorFlatEnv from rune-multi-corridor.py"""
    module_path = os.path.join(os.path.dirname(__file__), "environments", "rune-multi-corridor.py")
    spec = importlib.util.spec_from_file_location("rune_multi_corridor_mod", module_path)
    if spec is not None and spec.loader is not None:
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return getattr(mod, "RuneMultiCorridorFlatEnv")
    raise ImportError("Could not import RuneMultiCorridorFlatEnv")

RuneMultiCorridorFlatEnv = _import_rune_multi_corridor()

def create_env(config:dict, render:bool=False):
    """
    Initializes an environment with the provided configuration dictionary.
    
    Arguments:
        config {dict}: Dictionary with environment parameters
        render {bool}: Flag for rendering mode (not currently used).

    Returns:
        {gym.Env}: Returns an environment instance.
    
    Supported env names:
        - "endless_tmaze" (default)
        - "color_cube"
        - "rune_tmaze"
        - "rune_multi_corridor"
    """
    env_params = config.copy()
    if render:
        env_params["render_mode"] = "human"
    
    # Extract env name and remove it from params (so it doesn't get passed to env constructor)
    env_name = env_params.pop("name", "endless_tmaze")
    
    if isinstance(env_name, str):
        env_name_lower = env_name.lower().replace("-", "_").replace(" ", "_")
        
        if env_name_lower == "color_cube":
            return ColorCubeGym(env_config=env_params)
        
        elif env_name_lower == "rune_tmaze":
            # TMazeRuneFlatEnv expects specific parameters
            return TMazeRuneFlatEnv(env_config=env_params)
        
        elif env_name_lower == "rune_multi_corridor":
            # RuneMultiCorridorFlatEnv expects specific parameters
            return RuneMultiCorridorFlatEnv(env_config=env_params)
    
    # Default: endless_tmaze
    return EndlessTMazeGym(env_config=env_params)

def polynomial_decay(initial:float, final:float, max_decay_steps:int, power:float, current_step:int) -> float:
    """Decays hyperparameters polynomially. If power is set to 1.0, the decay behaves linearly. 

    Arguments:
        initial {float} -- Initial hyperparameter such as the learning rate
        final {float} -- Final hyperparameter such as the learning rate
        max_decay_steps {int} -- The maximum numbers of steps to decay the hyperparameter
        power {float} -- The strength of the polynomial decay
        current_step {int} -- The current step of the training

    Returns:
        {float} -- Decayed hyperparameter
    """
    if current_step > max_decay_steps or initial == final:
        return final
    else:
        return  ((initial - final) * ((1 - current_step / max_decay_steps) ** power) + final)
    
def batched_index_select(input_tensor, dim, index):
    """
    Select values from input_tensor at batched indices along dimension `dim`.
    Ensures index dtype/device match input and clamps indices to valid range.
    """
    # Ensure dtype and device
    if not torch.is_tensor(index):
        index = torch.as_tensor(index)
    index = index.long()
    if index.device != input_tensor.device:
        index = index.to(input_tensor.device)

    # Clamp to valid range for safety
    max_idx = input_tensor.size(dim) - 1
    if max_idx >= 0:
        index = torch.clamp(index, 0, max_idx)

    # Unsqueeze to broadcast across non-indexed dims
    for ii in range(1, len(input_tensor.shape)):
        if ii != dim:
            index = index.unsqueeze(ii)

    # Expand to match input tensor shape except batch and selected dim
    expanse = list(input_tensor.shape)
    expanse[0] = -1
    expanse[dim] = -1
    index = index.expand(expanse)

    return torch.gather(input_tensor, dim, index)

def process_episode_info(episode_info:list) -> dict:
    """Extracts the mean and std of completed episode statistics like length and total reward.

    Arguments:
        episode_info {list} -- list of dictionaries containing results of completed episodes during the sampling phase

    Returns:
        {dict} -- Processed episode results (computes the mean and std for most available keys)
    """
    result = {}
    if len(episode_info) > 0:
        all_keys = set().union(*(d.keys() for d in episode_info))
        for key in all_keys:
            valid_values = [info[key] for info in episode_info if key in info and isinstance(info[key], (int, float))]
            if valid_values:
                result[key + "_mean"] = np.mean(valid_values)
                result[key + "_std"] = np.std(valid_values)
    return result

class Module(nn.Module):
    """nn.Module is extended by functions to compute the norm and the mean of this module's parameters."""
    def __init__(self):
        super().__init__()

    def grad_norm(self):
        """Concatenates the gradient of this module's parameters and then computes the norm."""
        grads = []
        for name, parameter in self.named_parameters():
            if parameter.grad is not None:
                grads.append(parameter.grad.view(-1))
        return torch.linalg.norm(torch.cat(grads)).item() if len(grads) > 0 else None

    def grad_mean(self):
        """Concatenates the gradient of this module's parameters and then computes the mean."""
        grads = []
        for name, parameter in self.named_parameters():
             if parameter.grad is not None:
                grads.append(parameter.grad.view(-1))
        return torch.mean(torch.cat(grads)).item() if len(grads) > 0 else None