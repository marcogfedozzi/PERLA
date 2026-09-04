import torch
from torch import nn
import torch.nn.functional as F

from functools import partial
from typing import Dict, Optional, List, Tuple, Type
from babybotreprise.training.utils import concat_all_gather

class RegLPIPSLoss(torch.nn.Module):

    def __init__(self, net: str = "vgg", regularization_weight: float = 0.01, regularization_type: Type[torch.nn.Module] = torch.nn.MSELoss):
        super().__init__()
		
        import lpips
        self.reg_t = regularization_type()
        self.reg_w = regularization_weight

        self.lpips = lpips.LPIPS(net=net)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculate the LPIPS loss between the input and target images, add weighted regularization.
        """
        lpips_loss = self.lpips(input, target).mean()

        reg_loss = self.reg_t(input, target)
        return lpips_loss + self.reg_w * reg_loss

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

		#self.structural_negative_mask = self.mask_correlated_samples(batch_size)

	# def _batch_loss_reduction_fn(self, loss: torch.Tensor) -> torch. Tensor:
	# 	"""Given a loss in the shape (B, C, (...)) compute the mean across the batch dimension only."""
	# 
	# 	return torch.mean(loss, dim=0)

		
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

		self.criterion = nn.CrossEntropyLoss(reduction="sum")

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
	def __init__(self, batch_size, reduction="none"):
		super().__init__(-1, batch_size, 1, 1)
		self.reduction = reduction

	def forward(self, input, target):
		return torch.nn.functional.mse_loss(input, target, reduction=self.reduction)

class WrappedWeightedMSELoss(WrappedMSELoss):
	
	def __init__(self, batch_size, weights, reduction="none"):
		super().__init__(batch_size, reduction)
		self.weights = torch.nn.Buffer(torch.tensor(weights))
		self.red_func = lambda x: x

		if self.reduction == "mean": self.red_func = torch.mean
		elif self.reduction == "sum": self.red_func = torch.sum
		
	
	def forward(self, input, target):
		per_dim_se = (input - target)**2
		weighted_se = self.weights.unsqueeze(0) * per_dim_se
		return self.red_func(weighted_se)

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
	