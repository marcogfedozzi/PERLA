import torch

from torch import nn

import lightning.pytorch as pl
from tensordict import TensorDict
from tensordict.nn import TensorDictModule, TensorDictSequential
import torch.nn.functional as F
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn


from torchrl.envs.transforms import CatTensors
from functools import partial

from typing import Dict, Optional, List, Tuple

#from torchrl.envs.transforms import RenameTransform

from typing import Type, OrderedDict
import copy
from babybotreprise.training.utils import _LightningModule
import logging

# DEBUGGING

import matplotlib.pyplot as plt
import PIL

"""
Look here https://pytorch.org/docs/stable/optim.html#weight-averaging-swa-and-ema
for a torch lib implementation of EMA
"""

# utils
@torch.no_grad()
def concat_all_gather(tensor):
	"""
	Performs all_gather operation on the provided tensors.
	*** Warning ***: torch.distributed.all_gather has no gradient.
	"""
	if not torch.distributed.is_available() or not torch.distributed.is_initialized():
		return tensor

	world_size = torch.distributed.get_world_size()
	if world_size == 1:
		return tensor
	
	tensors_gather = [torch.empty_like(tensor) for _ in range(world_size)]

	torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

	return torch.cat(tensors_gather, dim=0)

class _Contrastive_Loss(nn.Module):
	def __init__(self, temperature: float, batch_size: int, num_heads: int = 1, ignore_radius: int = 1):
		super().__init__()

		self.T = temperature
		
		self.batch_size = batch_size
		self.num_heads = num_heads # How many heads we are expecting, allows computing the mask just once
		self.ignore_radius = ignore_radius

		
		self._pick_negatives = lambda x: x
		self.structural_negative_mask = self.mask_correlated_samples(batch_size)

		self.N = 2 * self.num_heads * self.batch_size
		self.positive_samples_mask = self.structural_negative_mask.logical_not().fill_diagonal_(0)

		self.structural_negative_mask = self.mask_correlated_samples(batch_size)

		
	def mask_correlated_samples(self, batch_size):
		"""
		mask_correlated_samples takes the int batch_size
		and returns an torch tensor of size [num_heads*2*batchsize, num_heads*2*batchsize]
		which masks the entries that are the same image or
		the corresponding positive contrast
		"""
		total_size = self.num_heads * 2 * batch_size
		mask = torch.ones(total_size, total_size, dtype=torch.bool)
		mask.fill_diagonal_(0)

		# fill off-diagonals corresponding to positive samples
		# This fills the diagonals of each block in the diagonal of the
		# block matrix, with each block of size 2*batch_size x 2*batch_size 
		for head_idx in range(self.num_heads):
			head_offset = head_idx * 2 * batch_size
			for i in range(batch_size):
				mask[head_offset + i, head_offset + batch_size + i] = 0
				mask[head_offset + batch_size + i, head_offset + i] = 0

			# cross-head positives
			for other_head_idx in range(head_idx, self.num_heads):
				if other_head_idx == head_idx:
					continue
				other_head_offset = other_head_idx * 2 * batch_size
				for i in range(batch_size):
					# x^i with x^j for i!=j
					mask[head_offset + i, other_head_offset + i] = 0
					mask[other_head_offset + i, head_offset + i] = 0
					# x^i_k with x^j_k for i!=j
					mask[head_offset + batch_size + i, other_head_offset + batch_size + i] = 0
					mask[other_head_offset + batch_size + i, head_offset + batch_size + i] = 0

		return mask

	def _get_positive_samples(self, sim):
		return sim[self.positive_samples_mask].reshape(self.N, -1)
	
	def _get_negative_samples(self, sim, dynamic_valid_mask):
		# 1. Start with a clone of the similarity matrix
		sim_copy = sim.clone()
		
		# 2. Set "Invalid" negatives (Bad Neighbors) to -infinity
		# dynamic_valid_mask is True for "Good Negatives". 
		# So ~dynamic_valid_mask includes "Bad Neighbors" AND "Positives" AND "Self".
		# We set all of them to -inf temporarily.
		sim_copy[~dynamic_valid_mask] = -float('inf')

		# 3. Extract based on Structural Mask ONLY
		# This ensures every row has the same number of columns (N, Total-2).
		# Some of these values will be real similarities, others will be -inf.
		negative_samples = sim_copy[self.structural_negative_mask].reshape(self.N, -1)
		
		# 4. Pick N random samples
		# _pick_negatives sorts and picks. Since -inf is the smallest possible number,
		# the sorting will push the "Bad Neighbors" to the end of the list.
		# As long as num_negatives <= (Total - Max_Neighbors), we will only pick valid ones.
		return self._pick_negatives(negative_samples)
	
	def _get_dynamic_negative_mask(self, traj_ids, time_indices):
		# --- Dynamic Mask --- #
		traj_expanded = traj_ids.repeat(self.num_heads * 2)
		time_expanded = time_indices.repeat(self.num_heads * 2)
		
		traj_diff = traj_expanded[:, None] != traj_expanded[None, :] 
		time_diff = (time_expanded[:, None] - time_expanded[None, :]).abs()
		
		is_same_traj = ~traj_diff
		
		if self.ignore_radius < 0:
			# Ignore ALL samples from same trajectory (infinite radius)
			is_bad_neighbor = is_same_traj
		else:
			# Ignore samples from same trajectory within radius
			is_close_time = time_diff <= self.ignore_radius
			is_bad_neighbor = is_same_traj & is_close_time

		negative_mask = self.structural_negative_mask.to(traj_ids.device) & (~is_bad_neighbor.to(traj_ids.device))
		return negative_mask
	

class MultiHeadSimCLR_TT_Loss(_Contrastive_Loss):
	"""A loss designed to function like a SimCLR loss, but adapted to multiple heads.
	Notice that each head is expected to have two entries, x and x_k. 
	By default, positive pairs are:
	- x^i with x^j_k for i==j
	- x^i with x^j for i!=j
	- x^i_k with x^j_k for i!=j
	where i,j are head indices.
	
	SimCLR-TT code from https://github.com/trieschlab/CLTT/tree/release
	Schneider, Felix, et al. "Contrastive learning through time." SVRHM 2021 Workshop@ NeurIPS. 2021.
	"""
	def __init__(self, 
				 batch_size: int, 
				 temperature: float, 
				 num_negatives: int, 
				 is_bidirectional: bool = True, 
				 num_heads: int = 2,
				 ignore_radius: int = -1):
		"""
		Args:
			batch_size: Batch size per head.
			temperature: Softmax temperature.
			num_negatives: Number of negative samples to sample.
			is_bidirectional: If True, computes loss both ways (x->y and y->x).
			num_heads: Number of heads (e.g. 2 for Vision + Proprioception).
			ignore_radius: 
				- If >= 0: Observations from the same trajectory within this time radius 
				  are IGNORED (neither positive nor negative).
				- If < 0: ALL observations from the same trajectory (except the anchor itself)
				  are IGNORED.
		"""
		super().__init__(temperature, batch_size, num_heads, ignore_radius)

		self.is_bidirectional = is_bidirectional
		self.num_negatives = num_negatives

		self.sim_func = lambda x: F.cosine_similarity(x[:, None], x[None, :], dim=-1)

		self.structural_negative_mask = self.mask_correlated_samples(batch_size)
		self.criterion = nn.CrossEntropyLoss(reduction="sum")

		if self.num_negatives is not None and self.num_negatives > 0:
			assert self.num_negatives < 2*batch_size-1, f"num_negatives must be smaller than 2*batch_size-1. Got {num_negatives} over {2*batch_size-1}" 
			self._pick_negatives = partial(self._pick_N_negative_samples, num_negatives=self.num_negatives)
		else:
			self._pick_negatives = lambda x: x


		if self.is_bidirectional:
			self.N = 2 * self.num_heads * self.batch_size
			self.positive_samples_mask = self.structural_negative_mask.logical_not().fill_diagonal_(0)
		else:
			self.N = self.num_heads * self.batch_size
			self.positive_samples_mask = torch.triu(self.structural_negative_mask.logical_not(), 1)

	
	def _pick_N_negative_samples(self, negative_samples, num_negatives):
		 # if we specify N negative samples: do random permutation of negative sample losses,
		# such that we do consider different positions in the batch
		negative_samples = torch.take_along_dim(
			negative_samples, torch.rand(*negative_samples.shape).argsort(dim=1), dim=1)
		# cut off array to only consider N_negative samples per positive pair
		negative_samples = negative_samples[:, :num_negatives]
		# so what we are doing here is basically using the batch to sample N negative
		# samples.
		return negative_samples

	def _pick_hard_N_negative_sampled(self, negative_samples, num_negatives):
		"""
		Selects the top 'num_negatives' samples with the highest similarity.
		
		Since invalid/masked negatives (from the dynamic mask) are set to -inf,
		sorting in descending order guarantees that:
		1. Valid negatives (values between -1 and 1) come first.
		2. 'Hard' negatives (high similarity) come first.
		3. -inf values are pushed to the very end and ignored (unless we run out of valid negatives).
		"""
		# torch.topk is generally faster than torch.sort for small k
		# largest=True ensures we get the highest similarities (hardest negatives)
		values, _ = torch.topk(negative_samples, k=num_negatives, dim=1, largest=True, sorted=False)
		
		return values
	
	def forward(self, *args: Tuple[torch.Tensor],
				traj_ids: Optional[torch.Tensor] = None, 
				time_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
		"""
		Given a positive pair, we treat the other 2(N - 1)
		augmented examples within a minibatch as negative examples.
		to control for negative samples we just cut off losses
		"""
		# Q: should I remove this to save an extra check and just assume the user won't mess this up?
		# Actully, if python is run with -o flag assertions are skipped, good enough for now
		assert len(args) == self.num_heads * 2, f"Expected {self.num_heads*2} inputs, got {len(args)}"

		z = torch.cat((args), dim=0)

		z = F.normalize(z, dim=1)
		sim = self.sim_func(z) / self.T

		if traj_ids is None or time_indices is None:
			negative_mask = self.structural_negative_mask 
		else:
			negative_mask = self._get_dynamic_negative_mask(traj_ids, time_indices)

		positive_samples = self._get_positive_samples(sim)
		negative_samples = self._get_negative_samples(sim, negative_mask)
		   
		# the following is more or less a trick to reuse the cross-entropy function for the loss
		# Think of the loss as a multi-class problem and the label is 0
		# such that only the positive similarities are picked for the numerator
		# and everything else is picked for the denominator in cross-entropy
		labels = torch.zeros(self.N, device=positive_samples.device).long()
		logits = torch.cat((positive_samples, negative_samples), dim=1)
		loss = self.criterion(logits, labels)
		loss /= self.N
	 
		return loss


class SimCLR_TT_Loss(MultiHeadSimCLR_TT_Loss):
	def __init__(self, batch_size, temperature, num_negatives, is_bidirectional: bool = True, ignore_radius: int = -1):
		super().__init__(batch_size=batch_size, temperature=temperature, num_negatives=num_negatives,
						 is_bidirectional=is_bidirectional, num_heads=1, ignore_radius=ignore_radius)
	
class MoCo_TT_Loss(_Contrastive_Loss):
	"""https://github.com/facebookresearch/moco/blob/main/moco/builder.py"""

	def __init__(self, batch_size, embedding_size, temperature, queue_size: int = 65536):

		super().__init__(temperature, batch_size)

		self.criterion = nn.CrossEntropyLoss(reduction="mean")

		self.C = embedding_size
		self.K = queue_size

		self.register_buffer("queue", torch.randn(self.C, self.K))
		self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))

		self.queue:     torch.Tensor = F.normalize(self.queue, dim=1)
		self.queue_ptr: torch.Tensor


	@torch.no_grad()
	def _dequeue_and_enqueue(self, keys):
		# gather keys before updating queue
		#keys = concat_all_gather(keys)
		keys = concat_all_gather(keys)

		batch_size = keys.shape[0]

		ptr = int(self.queue_ptr)
		assert self.K % batch_size == 0  # for simplicity

		# replace the keys at ptr (dequeue and enqueue)
		self.queue[:, ptr : ptr + batch_size] = keys.T
		ptr = (ptr + batch_size) % self.K  # move pointer

		self.queue_ptr[0] = ptr

	def forward(self, x_q, x_k):
		"""
		Input:
			x_q: a batch of query images
			x_k: a batch of key images
		Output:
			logits, targets
		"""

		# compute logits
		# Einstein sum is more intuitive
		# positive logits: Nx1

		x_q = F.normalize(x_q, dim=1)
		x_k = F.normalize(x_k, dim=1)
		buf = self.queue.detach().clone()

		l_pos = torch.einsum("nc,nc->n", [x_q, x_k]).unsqueeze(-1)
		# negative logits: NxK
		l_neg = torch.einsum("nc,ck->nk", [x_q, buf])

		# logits: Nx(1+K)
		logits = torch.cat([l_pos, l_neg], dim=1)

		

		# apply temperature
		logits /= self.T

		# labels: N, positive key indicators
		labels = torch.zeros(logits.shape[0], dtype=torch.long, device=x_q.device)

		# dequeue and enqueue
		self._dequeue_and_enqueue(x_k)

		return self.criterion(logits, labels)

class WrappedMSELoss(_Contrastive_Loss):
	def __init__(self, batch_size):
		super().__init__(-1, batch_size, 1, 1)

	def forward(self, input, target):
		return torch.nn.functional.mse_loss(input, target)

class WeightedLossSum(nn.Module):
	def __init__(self, losses=None, weights=[], **kwargs):
		"""
		:param losses: A list of nn.Module loss functions.
		:param weights: A list of floats. If None, defaults to 1.0 for all.
		"""
		super().__init__()
		if losses is not None:
			self.losses = nn.ModuleList(losses)
		else:
			self.losses = nn.ModuleList([v for k, v in kwargs.items() if isinstance(v, nn.Module)])

		if weights is None:
			self.weights = [1.0] * len(self.losses)
		else:
			if len(weights) != len(self.losses):
				raise ValueError("Length of weights must match length of losses.")
			self.weights = weights

	def forward(self, input, target):
		"""
		Calculates the weighted sum of all loss functions.
		"""
		total_loss = 0
		for weight, loss_fn in zip(self.weights, self.losses):
			total_loss += weight * loss_fn(input, target)
		return total_loss

	def __getattr__(self, name):
		"""
		Redirects attribute/method access to the underlying loss functions
		if the attribute doesn't exist in the wrapper.
		"""
		try:
			# First, try to get the attribute from the wrapper itself (standard behavior)
			return super().__getattr__(name)
		except AttributeError:
			# Iterate through the loss functions to find the first one with the attribute
			for loss in self.losses:
				if hasattr(loss, name):
					return getattr(loss, name)
			
			# If not found anywhere, raise the standard AttributeError
			raise AttributeError(f"'{type(self).__name__}' or its sub-losses have no attribute '{name}'")
	
###################################################################

class _Lit_SimCLR_TT(_LightningModule):
	FCN_NAME = "projector"

	def __init__(self, 
				 loss: _Contrastive_Loss,
				 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
				 optimizer: Type[torch.optim.Optimizer],
				 projector_optimizer: Type[torch.optim.Optimizer] = None,
				 **kwargs):

		super().__init__(optimizer=optimizer,
						 lr_scheduler=lr_scheduler)
		# Switch to manual optimization to allow for separate optimizers for encoder and projector
		self.automatic_optimization = False
		self.save_hyperparameters(
			{"optimizer": optimizer, "projector_optimizer": projector_optimizer, "lr_scheduler": lr_scheduler}, 
			ignore=["loss"])

		# store loss
		self.loss = loss

		# optimizer classes and kwargs for later optimizer construction
		self._optimizer_class = optimizer
		self._projector_optimizer_class = projector_optimizer if projector_optimizer is not None else optimizer
	
	def setup(self, stage):

		if self.trainer.world_size > 1:
			logging.info("Running in DDP mode - activating all_gather for SimCLR_TT")

			self._shuffle_batch = self._batch_shuffle_ddp
			self._unshuffle_batch = self._batch_unshuffle_ddp
		else:
			self._shuffle_batch = self._batch_shuffle_local
			self._unshuffle_batch = self._batch_unshuffle_local

		return super().setup(stage)

	@classmethod
	@torch.no_grad()
	def _set_batch_size_gathered(cls, x: TensorDict, world_size: int, single_bath_size: int):

		x.batch_size = [world_size, single_bath_size]
		return x.reshape(-1)

	@torch.no_grad()
	def _batch_shuffle_local(self, x):
		"""
		Batch shuffle, for making use of BatchNorm.
		*** Only support single GPU. ***
		# NOTE: this works identically to the DDP version, but rewritten to avoid unnecessary
		# all_gather calls, which would be no-ops in single GPU mode.
		"""
		batch_size = x.shape[0]

		# random shuffle index
		idx_shuffle = torch.randperm(batch_size).to(self.device)

		# index for restoring
		idx_unshuffle = torch.argsort(idx_shuffle)

		# shuffled index for this gpu
		return x[idx_shuffle], idx_unshuffle

	@torch.no_grad()
	def _batch_unshuffle_local(self, x, idx_unshuffle):
		"""
		Undo batch shuffle.
		*** Only support single GPU. ***
		"""
		return x[idx_unshuffle]
	
	@torch.no_grad()
	def _batch_shuffle_ddp(self, x):
		"""
		Batch shuffle, for making use of BatchNorm.
		*** Only support DistributedDataParallel (DDP) model. ***
		"""
		# gather from all gpus
		batch_size_this = x.shape[0]
		batch_size_all = batch_size_this*self.trainer.world_size

		x_gather = self.all_gather(x, sync_grads=False) # [world_size, batch_size_this, ...]
		
		x_gather = self._set_batch_size_gathered(x_gather, self.trainer.world_size, batch_size_this)

		num_acc = batch_size_all // batch_size_this

		# random shuffle index
		idx_shuffle = torch.randperm(batch_size_all).to(self.device)

		# broadcast to all gpus
		
		self.trainer.strategy.broadcast(idx_shuffle, src=0)

		# index for restoring
		idx_unshuffle = torch.argsort(idx_shuffle)

		# shuffled index for this gpu
		acc_idx = self.trainer.global_rank
		idx_this = idx_shuffle.view(num_acc, -1)[acc_idx]

		return x_gather[idx_this], idx_unshuffle
	

	@torch.no_grad()
	def _batch_unshuffle_ddp(self, x, idx_unshuffle):
		"""
		Undo batch shuffle.
		*** Only support DistributedDataParallel (DDP) model. ***
		"""
		# gather from all gpus
		batch_size_this = x.shape[0]
		x_gather = self.all_gather(x, sync_grads=False)
		x_gather = self._set_batch_size_gathered(x_gather, self.trainer.world_size, batch_size_this)

		batch_size_all = x_gather.shape[0]

		num_acc = batch_size_all // batch_size_this

		# restored index for this gpu
		acc_idx = self.trainer.global_rank
		idx_this = idx_unshuffle.view(num_acc, -1)[acc_idx]

		return x_gather[idx_this]

	@property
	def is_training(self):
		try :
			return self.trainer.training
		except RuntimeError:
			return False

	def configure_optimizers(self):
		"""Create separate optimizers for encoder-like and projector-like modules.

		Heuristic: module name containing 'projector' is treated as projector; module
		name containing 'encoder' treated as encoder. If no projector params found,
		fall back to a single optimizer for all trainable parameters.
		"""
		enc_params = []
		proj_params = []


		# inspect all submodules once, removing duplicate modules from traversal
		for name, param in self.named_parameters():
			if not param.requires_grad:
				continue

			if self.FCN_NAME in name:
				proj_params.append(param)
			
			else: # put everything that does not match the "projector" in the same param group of the encoder
				enc_params.append(param)
		   

		opt_enc = self._optimizer_class(params=enc_params)

		# fallback: single optimizer if no projector params found
		if len(proj_params) == 0:
			return [opt_enc,]
		
		opt_proj = self._projector_optimizer_class(params=proj_params)

		# TODO: add support for separate lr schedulers for encoder and projector
		opts = [opt_enc, opt_proj]
		lr_scheduler_configs = [{
					"scheduler": opt,
					"interval": "epoch",
					"frequency": 1,
					"monitor": "val_loss/loss",
					"strict": False # wait for val_loss to be available without stopping training
					} for opt in opts]
		#

		return opts #, lr_scheduler_configs
		
	def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		"""Debug
		z = torch.cat((x[("embedding", "zq")], x[("embedding", "zk")]), dim=0).detach()
		sim = F.cosine_similarity(z[:, None], z[None, :], dim=-1)
		positive_samples = self.loss._get_positive_samples(sim)
		negative_samples = self.loss._get_negative_samples(sim)
		_d = {
			"pos_cs_mean": torch.mean(positive_samples).item(),
			"pos_cs_std": torch.std(positive_samples).item(),
			"neg_cs_mean": torch.mean(negative_samples).item(),
			"neg_cs_std": torch.std(negative_samples).item(),
		}
		"""

		return self.loss(x[("embedding", "zq")], x[("embedding", "zk")]), {}

	def _optim(self, loss: torch.Tensor):
		opts = self.optimizers()
		for opt in opts:
			opt.zero_grad()
		
		self.manual_backward(loss)

		for opt in opts:
			opt.step()

	def _step_return(self, loss: torch.Tensor, batch: TensorDict) -> Dict[str, torch.Tensor]:
		# Generic version for any number of modalities

		out = {f"features_{key[1:]}": batch[("embedding", key)].detach().cpu() for key in batch[("embedding",)].keys() if key[0] == "h"}
		out.update({f"projection_{key[1:]}": batch[("embedding", key)].detach().cpu() for key in batch[("embedding",)].keys() if key[0] == "z"})
		out.update({"trajectory": batch[("index","buffer_ids")].detach().cpu(), "index": batch[("index","index")].detach().cpu()})
		out.update({"loss": loss})
		
		return out
	
	# def _step_return(self, loss, batch):
	#     return {"loss": loss, 
	#             "features_q": batch[("embedding", "zq")].detach(),
	#             "features_k": batch[("embedding", "zk")].detach()
	#             }

	def forward(self, x: TensorDict) -> TensorDict:
		raise NotImplementedError("Using non implemented forward method")
	
def get_eye_encoder(vis_encoder: nn.Module, projector: nn.Module, module_wrapper: Optional[nn.Module] = None, 
						dominant_eye: str = "left", suffix: str = None, h_suffix: str = None, z_suffix: str = None) -> List[TensorDictModule]:
		
	assert suffix is not None or (h_suffix is not None and z_suffix is not None), \
		"Either provide suffix or h_suffix and z_suffix separately"
	H = "h"+ (suffix if h_suffix is None else h_suffix)
	Z = "z"+ (suffix if z_suffix is None else z_suffix)

	if module_wrapper is None:
		module_wrapper = lambda x: x

	eyes_encoder = OrderedDict()

	if dominant_eye not in ["left", "right"]:
		eyes_encoder.update({
			"cat_eyes": CatTensors(in_keys=[("input", "eye_left"), ("input", "eye_right")], out_key=("input", "eyes"), del_keys=False),
			"vis_encoder": TensorDictModule(module_wrapper(vis_encoder), in_keys=[("input", "eyes")], out_keys=[("embedding", H)]),
		})
	else:
		eyes_encoder.update({
			"vis_encoder": TensorDictModule(module_wrapper(vis_encoder), in_keys=[("input", "eye_"+dominant_eye)], out_keys=[("embedding", H)]),
		})

	if projector is not None:
		eyes_encoder.update({
				"vis_projector": TensorDictModule(projector, in_keys=[("embedding", H)], out_keys=[("embedding", Z)])
			})
	
	return eyes_encoder

def get_ppc_encoder(ppc_encoder: nn.Module, projector: nn.Module, module_wrapper: Optional[nn.Module] = None, 
						ppc_key: str = "qpos", suffix: str = None, h_suffix: str = None, z_suffix: str = None) -> List[TensorDictModule]:
	
	assert suffix is not None or (h_suffix is not None and z_suffix is not None), \
		"Either provide suffix or h_suffix and z_suffix separately"

	H = "h"+ (suffix if h_suffix is None else h_suffix)
	Z = "z"+ (suffix if z_suffix is None else z_suffix)

	if module_wrapper is None:
		module_wrapper = lambda x: x

	ppc_encoder_modules = OrderedDict({
		"ppc_encoder": TensorDictModule(module_wrapper(ppc_encoder), in_keys=[("input", ppc_key)], out_keys=[("embedding", H)])
	})

	if projector is not None:
		ppc_encoder_modules.update({
			"ppc_projector": TensorDictModule(projector, in_keys=[("embedding", H)], out_keys=[("embedding", Z)])
		})
	
	return ppc_encoder_modules

@torch.no_grad()
def set_td_batchsize(td: TensorDict, batch_size: int):

	td.batch_size = batch_size

	for k, v in td.items():
		if isinstance(v, TensorDict):
			set_td_batchsize(v, batch_size)


class _Lit_SimCLR_TT_Twin(_Lit_SimCLR_TT):

	BRANCH_KEYS = {}
	
	def __init__(self, 
			loss: _Contrastive_Loss,
			lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
			optimizer: Type[torch.optim.Optimizer],
			detach_k_net: bool = False,
			W: Optional[Dict] = None,
			k_net_ema_decay: Optional[float] = None,
			**kwargs):
		
		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, **kwargs)

		self.save_hyperparameters({
			"lr_scheduler": lr_scheduler,
			"detach_k_net": detach_k_net})

		self._detach_k_net = detach_k_net
		# initialize weight dict for branches
		self._init_W(W)
		
		self._is_k_net_ema = k_net_ema_decay is not None and k_net_ema_decay > 0

		self.q_net: TensorDictModule = self._make_qnet(**kwargs)

		self.k_net: TensorDictModule = self._make_knet(self.q_net, k_net_ema_decay, **kwargs)

		self._q_net_ema_ref = self.q_net # Q used as reference for EMA updates of K net
		# (can differ from q_net when k_net is not an exact copy of q_net)

	def _step_return(self, loss: torch.Tensor, batch: TensorDict) -> Dict[str, torch.Tensor]:
		# Generic version for any number of modalities

		out = {}

		#evaluated_keys = set()

		for tgt_pair in self.BRANCH_KEYS.values():
			out.update({f"target_{key}": batch["embedding", key].detach().cpu() for key in tgt_pair})
			#evaluated_keys.update(k for k in tgt_pair)

		for key in batch[("embedding",)].keys():
			#if key in evaluated_keys: # skip targets to avoid repetition
			#	continue
			
			_type = "features" if key[0] == 'h' else 'projection'

			out[_type+"_"+key] = batch[("embedding", key)].detach().cpu()
			
			#evaluated_keys.update(key)

		out.update({"trajectory": batch[("index","buffer_ids")].detach().cpu(), "index": batch[("index","index")].detach().cpu()})
		out.update({"loss": loss})
		
		return out
	

	def _init_W(self, W: Optional[Dict]):
		"""Initialize `self.W`.

		Priority:
		- explicit `W` argument
		- existing `self.W` attribute (possibly set at class level by subclass)
		- default to ones for each key in `BRANCH_KEYS` if available
		- otherwise empty dict
		"""
		if W is not None:
			if isinstance(W, dict):
				self.W = W
			else:
				if isinstance(W, (list, tuple)):
					raise ValueError("Unexpected loss weight W received as tuple or list. Accepted values are either numerical or dict")
				else:
					self.W = {b: W for b in self.BRANCH_KEYS}
		elif getattr(self, "W", None):
			# keep pre-set value (e.g., set at class-level by subclass)
			return
		elif self.BRANCH_KEYS:
			self.W = {b: 1 for b in self.BRANCH_KEYS}
		else:
			self.W = {}

	def _make_qnet(self, **kwargs) -> TensorDictModule:
		raise NotImplementedError("_make_qnet not implemented for _Lit_SimCLR_TT_Twin")
	
	def _make_knet(self, q_net: TensorDictModule, ema_decay=None, **kwargs) -> TensorDictModule:
		# K net has only the unimodal branches

		if ema_decay is not None and ema_decay > 0:
			k_net = AveragedModel(
				q_net,
				multi_avg_fn=get_ema_multi_avg_fn(decay=ema_decay)
			)

		elif self._detach_k_net:
			# do not detach the original q_net, create a copy
			k_net = copy.deepcopy(q_net)
		else:
			k_net = q_net

		# NOTE: can set params due to lazy modules. Detaching is nevertheless handeld in the forward method.
		#if self._detach_k_net:
		#	# WARN: could unfreeze if "train" is ever called on the whole SimCLR instance. 
		#	# Keep the "torch.no_grad" in the forward to be sure. 
		#	for param in k_net.parameters():
		#		param.requires_grad_(False)

		return k_net
	
	@property
	def module(self):
		return self.q_net
	
	@module.setter
	def module(self, value):
		raise NotImplementedError("Setting module is not implemented for LitVis_SimCLR_TT")

	def setup(self, stage):

		self.q_net = self.q_net.to(self.device)
		self.k_net = self.k_net.to(self.device)

		return super().setup(stage)
	
	def forward(self, x: TensorDict):

		x_k = TensorDict(batch_size=x.batch_size, device=x.device)
		x_k["input"] = x["target"]

		if self._detach_k_net:
			x_k = x_k.detach()

		x_k, idx_unshuffle = self._shuffle_batch(x_k) # shuffle for making use of BN

		x = self.q_net(x)
		x_k = self.k_net(x_k)
		x_k = self._unshuffle_batch(x_k, idx_unshuffle) # undo shuffle
		#x[("embedding","zk")] = x_k[("embedding","zq")]
		for k in x_k["embedding"].keys():
			if k[-1] == "q":
				new_k = k[:-1] + "k"
				x[("embedding", new_k)] = x_k[("embedding", k)]

		return x
	
	def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		# intramodal (left-left and right-right) and "intermodal" binocular losses
		metrics_keys = {}
		metrics_losses = {}

		h = x["embedding"]

		for branch, keys in self.BRANCH_KEYS.items():
			if keys[0] in h.keys() and keys[1] in h.keys():
				metrics_losses[branch] = self.loss(h[keys[0]], h[keys[1]])
				metrics_keys[branch] = keys
		
		loss = 0
		for branch, _l in metrics_losses.items():
			loss += self.W[branch] * _l / len(metrics_losses)

		# combine with weights; mirror averaging used by LitVisPPC_SimCLR_TT
		return loss, metrics_losses
	
	def on_before_optimizer_step(self, optimizer):
		if self._is_k_net_ema:
			self._k_net_update()
		
	def _k_net_update(self):
		"""Update the parameters of the k_net if needed"""

		self.k_net.update_parameters(self._q_net_ema_ref)

	
class LitVis_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	BRANCH_KEYS = {"vis": ("zq","zk")}

	def __init__(self, 
				 vis_encoder: nn.Module,
				 projector: nn.Module,
				 loss: _Contrastive_Loss,
				 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
				 optimizer: Type[torch.optim.Optimizer], 
				 detach_k_net: bool = False,
				 dominant_eye: str = "left",
				 **kwargs):

		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
						 vis_encoder=vis_encoder, projector=projector, dominant_eye=dominant_eye,
						  **kwargs)

		self.save_hyperparameters({"dominant_eye": dominant_eye})

	def _make_qnet(self, vis_encoder, projector,module_wrapper=None, dominant_eye="left",  **kwargs) -> TensorDictModule:
		_modules = get_eye_encoder(vis_encoder, projector,module_wrapper=module_wrapper, dominant_eye=dominant_eye, suffix="q")
		return TensorDictSequential(_modules)

class LitPPC_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	"""
	SimCLR for proprioception through time.
	"""

	BRANCH_KEYS = {"ppc": ("zq","zk")}


	def __init__(self,
				 ppc_encoder: nn.Module,
				 projector: nn.Module,
				 loss: _Contrastive_Loss,
				 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
				 optimizer: Type[torch.optim.Optimizer], 
				 detach_k_net: bool = False,
				 ppc_key: str = "qpos",
				 **kwargs):
		
		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net, 
						 ppc_encoder=ppc_encoder, projector=projector,
						 **kwargs)
	
	def _make_qnet(self, ppc_encoder, projector, ppc_key="qpos", **kwargs) -> TensorDictModule:
		return TensorDictSequential(
			get_ppc_encoder(ppc_encoder, projector, module_wrapper=None, ppc_key=ppc_key, suffix="q"),
		)


class LitVisPPC_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	"""
	SimCLR for proprioception + vision through time.
	This module contains a SimCLR "twin" net for each modality (vision and proprioception).
	The loss is computed by aligning the embeddings across both modality and time.
	[z_vis_t x z_ppc_t, z_vis_t+1 x z_ppc_t+1, z_vis_t x z_vis_t+1, z_ppc_t x z_ppc_t+1]

	See Yuan, Xin,et al.,  “Multimodal Contrastive Training for Visual Representation Learning,” 6995–7004, 2021
	for an impementation of a multimodal contrastive loss, using different projection heads for inter and intra
	modal comparison.
	"""

	
	BRANCH_KEYS = {
			"vis": ("zvq","zvk"),
			"ppc": ("zpq","zpk"),
			"inter": ("zvsq","zpsq"),
			"inter_next": ("zvsk","zpsk")
	}

	UNI_KEYS = ["vis", "ppc"]
	MUL_KEYS = ["inter", "inter_next"]

	def __init__(self, 
				loss: _Contrastive_Loss, 
				lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
				optimizer: Type[torch.optim.Optimizer], 
				vis_encoder: nn.Module,
				vis_projector: nn.Module,
				ppc_encoder: nn.Module,
				ppc_projector: nn.Module,
				vis2shared_projector: nn.Module,
				ppc2shared_projector: nn.Module,
				ppc_key: str = "qpos",
				dominant_eye: str = "left",
				detach_k_net = False,
				intramodal_weight: float = 1.0,
				intermodal_weight: float = 1.0,
				**kwargs):
				  
		W = {}
		W.update({b: intramodal_weight for b in self.UNI_KEYS})
		W.update({b: intermodal_weight for b in self.MUL_KEYS})

		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
						 vis_encoder=vis_encoder, vis_projector=vis_projector, dominant_eye=dominant_eye,
						 ppc_encoder=ppc_encoder, ppc_projector=ppc_projector, ppc_key=ppc_key,
						 vis2shared_projector=vis2shared_projector, ppc2shared_projector=ppc2shared_projector,
						 intermodal_weight=intermodal_weight, intramodal_weight=intramodal_weight,
						 W=W,
						 **kwargs)
		
	

	def _make_qnet(self, 
				   vis_encoder, vis_projector, dominant_eye,
				   ppc_encoder, ppc_projector, ppc_key,
				   vis2shared_projector, ppc2shared_projector,
				   module_wrapper=None, **kwargs):
		
		# Since each branch has a different input key, a sequential module will manage routing inputs automatically.
		_modules = OrderedDict()
		# Vision branch + intra modality projector
		_vis_proj = vis_projector if self.W["vis"] != 0 else None
		_modules.update(
			get_eye_encoder(vis_encoder, _vis_proj,
				module_wrapper=module_wrapper, dominant_eye=dominant_eye, h_suffix="vq", z_suffix="vq"),
		)
		# Proprioception branch + intra modality projector
		_ppc_proj = ppc_projector if self.W["ppc"] != 0 else None
		_modules.update(
			get_ppc_encoder(ppc_encoder, _ppc_proj,
				module_wrapper=module_wrapper, ppc_key=ppc_key, h_suffix="pq", z_suffix="pq")
		)
		
		# Vsion-to-proprio inter-modality projector
		if vis2shared_projector is not None and self.W["inter"] != 0 and self.W["inter_next"] != 0:
			_modules.update({
				"vis2shared_projector": TensorDictModule(vis2shared_projector, in_keys=[("embedding", "hvq")], out_keys=[("embedding", "zvsq")]),
			})

		# Proprio-to-vision inter-modality projector
		
		if ppc2shared_projector is not None and self.W["inter"] != 0 and self.W["inter_next"] != 0:
			_modules.update({
				"ppc2shared_projector": TensorDictModule(ppc2shared_projector, in_keys=[("embedding", "hpq")], out_keys=[("embedding", "zpsq")]),
			})   

		return TensorDictSequential(_modules)
	

class LitVisPPC_Cross_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	"""
	SimCLR for proprioception + vision through time, across vision and propriocepion.

	The idea is to merge the embeddings of both modalities and align the projected version of this multimodal signal
	to the projection of the "next" step from the secondary network.
	"""

	# TODO: check that the secondary modality in the multimodal branch is actually used, and that the net
	# does not simply use the same modality as the target one, reverting to the unimodal branch.
	
	BRANCH_KEYS = {
			"vis": ("zvq","zvk"),
			"ppc": ("zpq","zpk"),
			"multi_vis": ("zvsq","zvk"), # TODO: check also performance in which another projection branch is used for "next" unimodal signal
			"multi_ppc": ("zpsq","zpk")
	}

	UNI_KEYS = ["vis", "ppc"]
	MUL_KEYS = ["multi_vis", "multi_ppc"]

	
	def __init__(self, 
			loss: _Contrastive_Loss, 
			lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
			optimizer: Type[torch.optim.Optimizer], 
			vis_encoder: nn.Module,
			vis_projector: nn.Module,
			ppc_encoder: nn.Module,
			ppc_projector: nn.Module,
			multi2vis_projector: nn.Module,
			multi2ppc_projector: nn.Module,
			projector_optimizer: Type[torch.optim.Optimizer] = None,
			ppc_key: str = "qpos",
			dominant_eye: str = "left",
			detach_k_net = False,
			intramodal_weight: float = 1.0,
			intermodal_weight: float = 1.0,
			k_net_ema_decay: Optional[float] = None,
			**kwargs):
				  
		W = {}
		W.update({b: intramodal_weight for b in self.UNI_KEYS})
		W.update({b: intermodal_weight for b in self.MUL_KEYS})

		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
						 vis_encoder=vis_encoder, vis_projector=vis_projector, dominant_eye=dominant_eye,
						 ppc_encoder=ppc_encoder, ppc_projector=ppc_projector, ppc_key=ppc_key,
						 multi2vis_projector=multi2vis_projector, multi2ppc_projector=multi2ppc_projector,
						 intermodal_weight=intermodal_weight, intramodal_weight=intramodal_weight,
						 W=W, k_net_ema_decay=k_net_ema_decay,
						 **kwargs)
		
		
	def _make_qnet(self, 
				   vis_encoder, vis_projector, dominant_eye,
				   ppc_encoder, ppc_projector, ppc_key,
				   multi2vis_projector, multi2ppc_projector,
				   module_wrapper=None, **kwargs):
		
		# Since each branch has a different input key, a sequential module will manage routing inputs automatically.
		_modules = OrderedDict()

		# --- Vision --- #

		# Vision branch + predictor projector
		_vis_proj = vis_projector if self.W["vis"] != 0 else None
		_modules.update(
			get_eye_encoder(vis_encoder, _vis_proj,
				module_wrapper=module_wrapper, dominant_eye=dominant_eye, h_suffix="vq", z_suffix="vq")
		)

		# --- Proprioception --- #

		# Proprioception branch + prediction projector
		_ppc_proj = ppc_projector if self.W["ppc"] != 0 else None
		_modules.update(
			get_ppc_encoder(ppc_encoder, _ppc_proj,
				module_wrapper=module_wrapper, ppc_key=ppc_key, h_suffix="pq", z_suffix="pq")
		)

		# --- Multimodal Concat (q) --- #

		_modules.update({
			"multimodal_concat_q": TensorDictModule(
				lambda vis, ppc : torch.cat((vis, ppc), 1), 
				in_keys=[("embedding", "hvq"), ("embedding", "hpq")],
				out_keys=[("embedding", "hvpq")])
		})
		
		# --- Multimodal Projection (vis) --- #

		# Vsion-to-proprio inter-modality projector
		if multi2vis_projector is not None and self.W["multi_vis"] != 0:
			_modules.update({
				"multi2vis_projector": TensorDictModule(multi2vis_projector, in_keys=[("embedding", "hvpq")], out_keys=[("embedding", "zvsq")]),
			})

		# --- Multimodal Projection (ppc) --- #

		# Proprio-to-vision inter-modality projector
		
		if multi2ppc_projector is not None and self.W["multi_ppc"] != 0:
			_modules.update({
				"multi2ppc_projector": TensorDictModule(multi2ppc_projector, in_keys=[("embedding", "hvpq")], out_keys=[("embedding", "zpsq")]),
			})   

		return TensorDictSequential(_modules)

	def _make_knet(self, q_net: TensorDictModule, ema_decay=None, **kwargs) -> TensorDictModule:
		# K net has only the unimodal branches

		self._q_net_ema_ref = q_net.select_subsequence(out_keys=[("embedding", self.BRANCH_KEYS["vis"][0]),("embedding", self.BRANCH_KEYS["ppc"][0])])

		k_net = self._q_net_ema_ref

		return super()._make_knet(k_net, ema_decay, **kwargs)


class LitVisBinocular_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	"""
	An extension of the vision SimCLR, where each eye is treated as a separate modality, with its own encoder and projector, 
	and the loss is computed by aligning both eyes across time and with each other.
	"""

	BRANCH_KEYS = {
			"left": ("zlq","zlk"),
			"right": ("zrq","zrk"),
			"inter": ("zlsq","zrsq"),
			"inter_next": ("zlsk","zrsk")
	}

	MONO_KEYS = ["left", "right"]
	BINO_KEYS = ["inter", "inter_next"]

	def __init__(self,
			 loss: _Contrastive_Loss,
			 lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR],
			 optimizer: Type[torch.optim.Optimizer],
			 left_vis_encoder: nn.Module,
			 left_projector: nn.Module,
			 right_vis_encoder: nn.Module,
			 right_projector: nn.Module,
			 left2shared_projector: nn.Module = None,
			 right2shared_projector: nn.Module = None,
			 detach_k_net: bool = False,
			 monocular_weight: float = 1.0,
			 binocular_weight: float = 1.0,
			 **kwargs):

		self.W = {}
		self.W.update({b: monocular_weight for b in self.MONO_KEYS})
		self.W.update({b: binocular_weight for b in self.BINO_KEYS})

		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
				 left_vis_encoder=left_vis_encoder, left_projector=left_projector,
				 right_vis_encoder=right_vis_encoder, right_projector=right_projector,
				 left2shared_projector=left2shared_projector, right2shared_projector=right2shared_projector,
				 intramodal_weight=monocular_weight, intermodal_weight=binocular_weight,
				 **kwargs)

	def _make_qnet(self,
				 left_vis_encoder, left_projector,
				 right_vis_encoder, right_projector,
				 left2shared_projector, right2shared_projector,
				 module_wrapper=None, **kwargs):
		"""
		Builds a TensorDictSequential that encodes left and right eyes separately, applies intramodal
		projectors and inter-ocular projectors that map left->right and right->left spaces.
		All produced embedding keys end with 'q' so the twin (k) network will produce corresponding 'k' keys.
		"""
		_modules = OrderedDict()

		_l_proj = left_projector if self.W["left"] != 0 else None
		_r_proj = right_projector if self.W["right"] != 0 else None

		_left = get_eye_encoder(left_vis_encoder, _l_proj, module_wrapper=module_wrapper, dominant_eye="left", h_suffix="lq", z_suffix="lq")
		_right = get_eye_encoder(right_vis_encoder, _r_proj, module_wrapper=module_wrapper, dominant_eye="right", h_suffix="rq", z_suffix="rq")

		_modules.update({f"left_{k}": v for k, v in _left.items()})
		_modules.update({f"right_{k}": v for k, v in _right.items()})

		# Inter-ocular projectors (map left->shared space and right->shared space)
		# These are optional; if None they should not be used by the user, but keep the placeholders for composition
		if left2shared_projector is not None and self.W["inter"] != 0 and self.W["inter_next"] != 0:
			_modules.update({
				"left2shared_projector": TensorDictModule(left2shared_projector, in_keys=[("embedding","hlq")], out_keys=[("embedding","zlsq")]),
			})

		if right2shared_projector is not None  and self.W["inter"] != 0 and self.W["inter_next"] != 0:
			_modules.update({
				"right2shared_projector": TensorDictModule(right2shared_projector, in_keys=[("embedding","hrq")], out_keys=[("embedding","zrsq")]),
			})

		return TensorDictSequential(_modules)

class LitVisPPC_Diff_SimCLR_TT(_Lit_SimCLR_TT_Twin):
	"""
	The same concept of a multimodal SimCLR through time as in LitVisPPC_SimCLR_TT, but instead of trying to push closer
	the representation from different modalities, push together their temporal differences, 
	which should be more directly related to the underlying dynamics and thus easier to align across modalities. 
	"""
	
	def __init__(self, 
				loss: _Contrastive_Loss, 
				lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
				optimizer: Type[torch.optim.Optimizer], 
				vis_encoder: nn.Module,
				vis_projector: nn.Module,
				ppc_encoder: nn.Module,
				ppc_projector: nn.Module,
				visdiff_projector: nn.Module,
				ppcdiff_projector: nn.Module,
				ppc_key: str = "qpos",
				dominant_eye: str = "left",
				detach_k_net = False,
				intramodal_weight: float = 1.0,
				intermodal_weight: float = 1.0,
				**kwargs):
				  
		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
						 vis_encoder=vis_encoder, vis_projector=vis_projector, dominant_eye=dominant_eye,
						 ppc_encoder=ppc_encoder, ppc_projector=ppc_projector, ppc_key=ppc_key,
						 intermodal_weight=intermodal_weight, intramodal_weight=intramodal_weight,
						 **kwargs)

		
		self.intra_w = intramodal_weight
		self.inter_w = intermodal_weight
		self.d_net = self._make_dnet(visdiff_projector, ppcdiff_projector)
		
	def setup(self, stage):
		self.d_net = self.d_net.to(self.device)

		return super().setup(stage)
	
	def forward(self, x: TensorDict):

		x_k = TensorDict(batch_size=x.batch_size, device=x.device)
		x_k["input"] = x["target"]
		x_k, idx_unshuffle = self._shuffle_batch(x_k) # shuffle for making use of BN

		x = self.q_net(x)
		x_k = self.k_net(x_k)
		x_k = self._unshuffle_batch(x_k, idx_unshuffle) # undo shuffle

		for k in x_k["embedding"].keys():
			if k[-1] == "q":
				new_k = k[:-1] + "k"
				x[("embedding", new_k)] = x_k[("embedding", k)]

		# Differential branch
		
		for k in x_k["embedding"].keys():
			if k[-1] == "q" and k[0] == "h":
				new_k = k[:-1] + "d"
				x[("embedding", new_k)] = x_k[("embedding", k)] - x[("embedding", k)]

		x = self.d_net(x)

		return x

	def _make_qnet(self, 
				   vis_encoder, vis_projector, dominant_eye,
				   ppc_encoder, ppc_projector, ppc_key,
				   module_wrapper=None, **kwargs):
		
		# Since each branch has a different input key, a sequential module will manage routing inputs automatically.
		_modules = OrderedDict()
		# Vision branch + intra modality projector
		_modules.update(
			get_eye_encoder(vis_encoder, vis_projector,
				module_wrapper=module_wrapper, dominant_eye=dominant_eye, h_suffix="vq", z_suffix="vq"),
		)
		
		# Proprioception branch + intra modality projector
		_modules.update(
			get_ppc_encoder(ppc_encoder, ppc_projector,
				module_wrapper=module_wrapper, ppc_key=ppc_key, h_suffix="pq", z_suffix="pq")
		)
	   
		return TensorDictSequential(_modules)
	
	def _make_dnet(self, visdiff_projector, ppcdiff_projector):
		_modules = OrderedDict()
		# Vision differential projector
		_modules.update({
			"visdiff_projector": TensorDictModule(visdiff_projector, in_keys=[("embedding", "hvd")], out_keys=[("embedding", "zvd")]),
		})
		 # Proprioception differential projector
		_modules.update({
			"ppcdiff_projector": TensorDictModule(ppcdiff_projector, in_keys=[("embedding", "hpd")], out_keys=[("embedding", "zpd")]),
		})
		return TensorDictSequential(_modules)
		
	def _compute_loss(self, x: TensorDict) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
		# compute each loss component
		_vis_loss = self.loss(x[("embedding", "zvq")], x[("embedding", "zvk")], traj_ids=x["index", "buffer_ids"], time_indices=x["index", "index"])
		_ppc_loss = self.loss(x[("embedding", "zpq")], x[("embedding", "zpk")], traj_ids=x["index", "buffer_ids"], time_indices=x["index", "index"])
		_vis_ppc_diff_loss = self.loss(x[("embedding", "zvd")], x[("embedding", "zpd")])

		metrics = self._compute_metrics(x, keys={
			"vis": ("zvq", "zvk"),
			"ppc": ("zpq", "zpk"),
			"vis_ppc_diff": ("zvd", "zpd"),
		})

		metrics.update({
			"vis_mag_mean": float(torch.linalg.vector_norm(x[("embedding", "zvq")], dim=1).mean().item()),
			"ppc_mag_mean": float(torch.linalg.vector_norm(x[("embedding", "zpq")], dim=1).mean().item()),
			"visdiff_mag_mean": float(torch.linalg.vector_norm(x[("embedding", "zvd")], dim=1).mean().item()),
			"ppcdiff_mag_mean": float(torch.linalg.vector_norm(x[("embedding", "zpd")], dim=1).mean().item()),
		})

		metrics.update({
			"vis_loss": _vis_loss, "ppc_loss": _ppc_loss,
			"vis_ppc_diff_loss": _vis_ppc_diff_loss,
		})

		return (self.intra_w*(_vis_loss + _ppc_loss) + self.inter_w*(_vis_ppc_diff_loss)) / 3, metrics

########################################################

class LitVisPPC_SimCLR_JEPA(_Lit_SimCLR_TT_Twin):
	BRANCH_KEYS = {
			"vis": ("zvq","hvk"),
			"ppc": ("zpq","hpk"),
	}

	FCN_NAME = "predictor"

	def __init__(self, 
			loss: _Contrastive_Loss, 
			lr_scheduler: Type[torch.optim.lr_scheduler.ConstantLR], 
			optimizer: Type[torch.optim.Optimizer], 
			vis_encoder: nn.Module,
			vis_predictor: nn.Module,
			ppc_encoder: nn.Module,
			ppc_predictor: nn.Module,
			ppc_key: str = "qpos",
			dominant_eye: str = "left",
			detach_k_net = False,
			intramodal_weight: float = 1.0,
			intermodal_weight: float = 1.0,
			k_net_ema_decay: Optional[float] = None,
			**kwargs):

		super().__init__(loss=loss, lr_scheduler=lr_scheduler, optimizer=optimizer, detach_k_net=detach_k_net,
						 vis_encoder=vis_encoder, dominant_eye=dominant_eye, 
						 ppc_encoder=ppc_encoder, ppc_key=ppc_key,
						 intermodal_weight=intermodal_weight, intramodal_weight=intramodal_weight,
						 k_net_ema_decay=k_net_ema_decay,
						 **kwargs)

		self.f_net: TensorDictModule = self._make_fnet(vis_predictor, ppc_predictor)
	

	def _make_qnet(self, 
				   vis_encoder, dominant_eye,
				   ppc_encoder, ppc_key,
				   module_wrapper=None, **kwargs):
		
		# Since each branch has a different input key, a sequential module will manage routing inputs automatically.
		_modules = OrderedDict()

		# --- Vision Encoder --- #
		_modules.update(
			get_eye_encoder(vis_encoder, projector=None,
				module_wrapper=module_wrapper, dominant_eye=dominant_eye, suffix="vq")
		)

		# --- Prorioception Encoder --- #
		_modules.update(
			get_ppc_encoder(ppc_encoder, projector=None,
				module_wrapper=module_wrapper, ppc_key=ppc_key, suffix="pq")
		)


		return TensorDictSequential(_modules)

	def _make_knet(self, q_net: TensorDictModule, ema_decay=None, **kwargs) -> TensorDictModule:
		# K net has only the unimodal branches

		self._q_net_ema_ref = q_net.select_subsequence(out_keys=[("embedding", "hvq"),("embedding", "hpq")])

		k_net = self._q_net_ema_ref

		return super()._make_knet(k_net, ema_decay, **kwargs)

	def _make_fnet(self, vis_predictor, ppc_predictor):
		_modules = OrderedDict()
		
		# --- Time Diff --- #

		_modules.update({
			"vis_diff": TensorDictModule(
				lambda vis, ppc : torch.cat((vis, ppc), 1), 
				in_keys=[("embedding", "hvq"), ("embedding", "hvk")],
				out_keys=[("embedding", "hv_diff")])
		})
		_modules.update({
			"ppc_diff": TensorDictModule(
				lambda vis, ppc : torch.cat((vis, ppc), 1), 
				in_keys=[("embedding", "hpq"), ("embedding", "hpk")],
				out_keys=[("embedding", "hp_diff")])
		})

		
		# --- Multimodal Concat --- #

		_modules.update({
			"vis_concat": TensorDictModule(
				lambda vis, ppc : torch.cat((vis, ppc), 1), 
				in_keys=[("embedding", "hvq"), ("embedding", "hp_diff")],
				out_keys=[("embedding", "hvf")])
		})


		_modules.update({
			"ppc_concat": TensorDictModule(
				lambda vis, ppc : torch.cat((vis, ppc), 1), 
				in_keys=[("embedding", "hpq"), ("embedding", "hv_diff")],
				out_keys=[("embedding", "hpf")])
		})
		
		# --- Multimodal Prediction --- #

		# Predict next vision observation
		_modules.update({
			"vis_predictor": TensorDictModule(vis_predictor, in_keys=[("embedding", "hvf")], out_keys=[("embedding", "zvq")]),
		})

		# Predict next proprioceptive observation
		_modules.update({
			"ppc_predictor": TensorDictModule(ppc_predictor, in_keys=[("embedding", "hpf")], out_keys=[("embedding", "zpq")]),
		})

		return TensorDictSequential(_modules)

	def forward(self, x: TensorDict):

		# Get encoding by q_net and k_net
		x = super().forward(x)

		x = self.f_net(x)

		return x
	
	def setup(self, stage):
		self.f_net = self.f_net.to(self.device)

		return super().setup(stage)

	
	@property
	def module(self):
		return TensorDictSequential(
			self.q_net, 
			self.f_net
		)
		#return TensorDictSequential({
		#		"encoder": self.q_net,
		#		"predictor": self.f_net
		#	})

	

################ 
	
def main():
	import matplotlib.pyplot as plt
	from functools import partial
	from babybotreprise.training.nets import VisionEncoder, ProprioEncoder
	from torchrl.modules import MLP

	"""
	module = LitPPCVis_SimCLR_TT(
		vis_encoder=VisionEncoder(
			input_channels=3, embedding_size=32, hidden_channels=[64, 128],
			activation_fn=nn.ReLU,
			conv_block=[
				partial(nn.Conv2d, kernel_size=3, stride=1, padding=1, padding_mode="reflect"),
				partial(nn.Conv2d, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
			]
		),

		ppc_encoder=ProprioEncoder([64, 32], 32, activation_fn=nn.ReLU, normalization=nn.LayerNorm),

		projector=MLP(64, 128, 2, 64, activation_class=nn.ReLU, 
					  norm_class=nn.LayerNorm, 
					  norm_kwargs=dict(normalized_shape=64)),

		loss=SimCLR_TT_Loss(
			batch_size=32,
			temperature=0.5,
			num_negatives=10,
			is_bidirectional=True
		),

		optimizer=torch.optim.Adam
	)
	"""
	module = LitVis_SimCLR_TT(
		vis_encoder=VisionEncoder(
			input_channels=3, embedding_size=64, hidden_channels=[64, 128],
			activation_fn=nn.ReLU,
			conv_block=[
				partial(nn.Conv2d, kernel_size=3, stride=1, padding=1, padding_mode="reflect"),
				partial(nn.Conv2d, kernel_size=3, stride=2, padding=1, padding_mode="reflect"),
			]
		),

		projector=MLP(64, 128, 2, 64, activation_class=nn.ReLU, 
					  norm_class=nn.LayerNorm, 
					  norm_kwargs=dict(normalized_shape=64)),

		loss=SimCLR_TT_Loss(
			batch_size=32,
			temperature=0.5,
			num_negatives=10,
			is_bidirectional=True
		),

		optimizer=torch.optim.Adam,
		lr_scheduler=partial(torch.optim.lr_scheduler.ConstantLR, factor=1),
	)

	data = TensorDict({
		"input" : TensorDict({
			"eye_left":     torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
			"eye_right":    torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
			"qpos":         torch.randn(2, 32, 68).clip(-torch.pi, torch.pi),
		}, batch_size=[2, 32]), 
		"next" : TensorDict({
			"input" : TensorDict({
				"eye_left":     torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
				"eye_right":    torch.randn(2, 32, 3, 64, 16).clip(-1, 1),
				"qpos":         torch.randn(2, 32, 68).clip(-torch.pi, torch.pi),
			}, batch_size=[2, 32])
		}, batch_size=[2, 32])
		},
		batch_size=[2, 32])
	
	#trainer = pl.Trainer(fast_dev_run=3)

	data = module(data)

	print(data)

if __name__ == '__main__':
	main()
