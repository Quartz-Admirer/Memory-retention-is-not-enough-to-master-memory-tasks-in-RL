from typing import List, Tuple
import gymnasium as gym
import torch
from ray.rllib.utils.typing import ModelConfigDict, TensorType
from torch import nn
from popgym.baselines.ray_models.base_model import BaseModel
import random

class SHMAgent(BaseModel):
	

	MODEL_CONFIG = {
		# Whether to use the sum normalization over the key/query term
		# as in the paper
		"sum_normalization": True,
		# Which positional embedding to use
		"embedding": "sine",
		# "embedding": None,
		# Which cumulative aggregator to use. Only sum is used in the paper.
		# This can be sum or max
		"aggregator": "sum",
		"mem_size": 16,
		"post_size": 1024,
	}

	def __init__(
		self,
		obs_space: gym.spaces.Space,
		action_space: gym.spaces.Space,
		num_outputs: int,
		model_config: ModelConfigDict,
		name: str,
		**custom_model_kwargs,
	):
		super().__init__(obs_space, action_space, num_outputs, model_config, name)
		
		
		self.add_space = 7
		self.L =  2**self.add_space
		self.mem_size = self.cfg["mem_size"] #H in the paper
		self.key = nn.Linear(self.cfg["preprocessor_output_size"], self.mem_size, bias=False)
		self.query = nn.Linear(self.cfg["preprocessor_output_size"], self.mem_size, bias=False)
		self.value = nn.Linear(self.cfg["preprocessor_output_size"], self.mem_size, bias=False)
		self.vc_net = nn.Linear(self.cfg["preprocessor_output_size"], self.mem_size, bias=False)
		self.eta = nn.Linear(self.cfg["preprocessor_output_size"], 1, bias=False)
		self.theta_matrix = nn.Parameter(torch.empty(self.L, self.mem_size))
		torch.nn.init.xavier_uniform_(self.theta_matrix)
		self.shortcut = nn.Linear(self.cfg["preprocessor_output_size"], self.mem_size)
		self.out = nn.Linear(self.cfg["mem_size"], self.cfg["post_size"])
		self.norm = nn.LayerNorm(self.cfg["preprocessor_output_size"])

		# Small init for stability
		def _small_init(m: nn.Module) -> None:
			if isinstance(m, nn.Linear):
				nn.init.xavier_uniform_(m.weight, gain=0.1)
		self.key.apply(_small_init)
		self.query.apply(_small_init)
		self.value.apply(_small_init)
		self.vc_net.apply(_small_init)
		self.eta.apply(_small_init)
		self.shortcut.apply(_small_init)
		self.out.apply(_small_init)

		# Write scaling to control outer-product magnitude
		self.write_scale = 1.0 / max(1, int(self.mem_size))
	

	def initial_state(self) -> List[TensorType]:
		return [torch.zeros(1, self.mem_size, self.mem_size)]


	def retrieve_theta(self, x, theta_matrix):
		B, T, D = x.shape

		#a = torch.empty(x.shape[0], x.shape[1])
		#a = a.uniform_(0, 1).long().to(x.device)  # generate a uniform random matrix with range [0, 1]

		a = torch.randint(self.L, (x.shape[0], x.shape[1]), device=x.device)
		
		attention = torch.nn.functional.one_hot(a, num_classes=self.L).float()
		theta = torch.einsum("ij, bti -> btj", theta_matrix, attention)
		return theta


	def matrix_memory_update(self, x, z, state):
		x = self.norm(x)
		self._check_blowup(x, "SHM.x_norm")
		B, T, d = x.shape #B, T, d
		
		K = self.key(x).relu()
		Q = self.query(x).relu()
		self._check_blowup(K, "SHM.K_raw")
		self._check_blowup(Q, "SHM.Q_raw")
		
		
		eta1 = torch.sigmoid(self.eta(x))
		vc = self.vc_net(x)
		theta = self.retrieve_theta(x, self.theta_matrix)
		C = torch.einsum("bti, btj -> btij",  theta, vc)
		# Bound multiplicative factor C in [0, 2]
		C = 1.0 + torch.tanh(C)
		self._check_blowup(C, "SHM.C")

		K = K / (1e-5 + K.sum(dim=-1, keepdim=True).abs())
		Q = Q / (1e-5 + Q.sum(dim=-1, keepdim=True).abs())
		V = self.value(x)
		self._check_blowup(V, "SHM.V_raw")
		# Clip V to avoid oversized writes
		#V = torch.clamp(V, min=-50.0, max=50.0)

		# Debug finite checks
		if torch.isnan(K).any() or torch.isinf(K).any():
			raise RuntimeError("NaN/Inf in SHM.K")
		if torch.isnan(Q).any() or torch.isinf(Q).any():
			raise RuntimeError("NaN/Inf in SHM.Q")
		if torch.isnan(V).any() or torch.isinf(V).any():
			raise RuntimeError("NaN/Inf in SHM.V")
		if torch.isnan(C).any() or torch.isinf(C).any():
			raise RuntimeError("NaN/Inf in SHM.C")

		state = state.squeeze(1)
		states = []
		#Memory writting: naive sequential implementation
		for t in range(T):
			write_term = torch.einsum("bi, bj -> bij", eta1[:, t] * V[:, t], K[:, t, :])
			write_term = write_term * self.write_scale
			state_before = state
			state = state * C[:, t] + write_term
			# Debug: check state magnitude over time
			try:
				self._check_blowup(state, f"SHM.state_t{t}")
			except RuntimeError:
				if self.debug_mode:
					self._dump_step_stats(t, x, K, Q, V, eta1, C, write_term, state_before, state)
				raise
			states.append(state)
		state = torch.stack(states, dim=1)

		#Memory reading: following original FWP code of the benchmark
		y = torch.einsum("btij, btj -> bti", state, Q)
		# Clip readout to mitigate exploding values
		#y = torch.clamp(y, min=-50.0, max=50.0)
		if torch.isnan(y).any() or torch.isinf(y).any():
			raise RuntimeError("NaN/Inf in SHM.read_y")
		self._check_blowup(y, "SHM.read_y")
		y = y + self.shortcut(x) 
		return y, state

	# Debug helper
	def _dump_step_stats(self, t, x, K, Q, V, eta1, C, write_term, state_before, state_after) -> None:
		def stats(tensor, name):
			if not isinstance(tensor, torch.Tensor) or tensor.numel() == 0:
				return {"empty": True}
			with torch.no_grad():
				finite = torch.isfinite(tensor)
				vals = tensor[finite]
				if vals.numel() == 0:
					return {"all_non_finite": True}
				return {
					"shape": tuple(tensor.shape),
					"min": float(vals.min().item()),
					"max": float(vals.max().item()),
					"mean": float(vals.mean().item()),
					"std": float(vals.std().item()) if vals.numel() > 1 else 0.0,
					"l2": float(torch.linalg.vector_norm(vals).item()),
					"linf": float(vals.abs().max().item()),
					"sum": float(vals.sum().item()),
				}

		try:
			debug_report = {
				"t": int(t),
				"x_norm": stats(x[:, t], "x"),
				"K": stats(K[:, t], "K"),
				"Q": stats(Q[:, t], "Q"),
				"V": stats(V[:, t], "V"),
				"eta1": stats(eta1[:, t], "eta1"),
				"C": stats(C[:, t], "C"),
				"write": stats(write_term, "write"),
				"K_row_sum": float(K[:, t].sum(dim=-1).mean().item()),
			}
			# Top-k cell analysis
			with torch.no_grad():
				B = state_after.shape[0]
				d = state_after.shape[-1]
				k = min(5, d * d)
				tops = []
				for b in range(B):
					sa_flat = state_after[b].abs().reshape(-1)
					values, indices = torch.topk(sa_flat, k)
					entries = []
					for j in range(indices.shape[0]):
						idx = int(indices[j].item())
						r = idx // d
						c = idx % d
						sb = float(state_before[b, r, c].item())
						wt = float(write_term[b, r, c].item())
						ct = float(C[b, t, r, c].item())
						den = sb if abs(sb) > 1e-12 else (1e-12 if sb >= 0 else -1e-12)
						ceff = float(((state_after[b, r, c] - write_term[b, r, c]) / den).item())
						entries.append({
							"rc": [int(r), int(c)],
							"state_before": sb,
							"write": wt,
							"C_t": ct,
							"C_eff": ceff,
							"state_after": float(state_after[b, r, c].item()),
						})
					tops.append({"batch": int(b), "topk": entries})
			debug_report["top_cells"] = tops
			print(f"[SHM DEBUG] Step blowup stats: {debug_report}")
		except Exception as e:
			print(f"[SHM DEBUG] Failed to dump stats at t={t}: {e}")

	def forward_memory(
		self,
		z: TensorType,
		state: List[TensorType],
		t_starts: TensorType,
		seq_lens: TensorType,
	) -> Tuple[TensorType, List[TensorType]]:
		# Handle empty device-batches (T==0) produced by RLlib's sharding
		if z.shape[1] == 0:
			B = z.shape[0]
			empty = z.new_zeros((B, 0, self.cfg["post_size"]))
			return empty, state
		M = state[0]
		x = z
		y, M = self.matrix_memory_update(x, z, M)
		state = [M[:, -1].reshape(z.shape[0], 1, self.mem_size, self.mem_size)]  # type: ignore
		y = torch.nan_to_num(y, nan=0.0, posinf=1e6, neginf=-1e6)
		z = self.out(y)
		if torch.isnan(z).any() or torch.isinf(z).any():
			raise RuntimeError("NaN/Inf in SHM.out")
		return z, state
