import torch
import torchrl
import torchrl.envs
from typing import Dict, List
from tensordict import TensorDictBase
from tensordict.nn import dispatch
from functools import partial

class ExtractProprioTransform(torchrl.envs.transforms.Transform):
	def __init__(self, out_keys_lengths: List[int],
				 in_keys = None, out_keys = None, 
				 in_keys_inv = None, out_keys_inv = None,
				 ):

		self.out_keys_lengths = out_keys_lengths

		assert len(in_keys) == 1, "ExtractProprioTransform can only split one input key at a time"

		super().__init__(in_keys=in_keys, out_keys=out_keys, in_keys_inv=in_keys_inv, out_keys_inv=out_keys_inv)

		self._tot_l = sum(self.out_keys_lengths)

	@dispatch(source="in_keys", dest="out_keys")
	def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
		in_key = self.in_keys[0]
		obs = tensordict.get(in_key, None)
		if obs is not None:
			assert obs.shape[-1] == self._tot_l, f"Total length of keys {self._tot_l} does not correspond to the len of {in_key}: {obs.shape[-1]}"
			idx = 0
			for l, out_key in zip(self.out_keys_lengths, self.out_keys):
				tensordict.set(out_key, obs[..., idx:idx+l])
				idx+=l

		elif not self.missing_tolerance:
			raise KeyError(f"'{in_key}' not found in tensordict {tensordict}")
	
		return tensordict
	

class ComputeDistanceTransform(torchrl.envs.transforms.Transform):
	def __init__(self, norm = None,
				 in_keys = None, out_keys = None, 
				 in_keys_inv = None, out_keys_inv = None,
				 ):
		
		self._norm = lambda x: x if norm is None else partial(torch.norm, p=norm)
	

		assert len(in_keys) == 2, "ComputeDistanceTransform can only compute the distance between 2 vectors"
		assert len(out_keys) == 1, "ComputeDistanceTransform returns only one value (either scalar or vector)"

		super().__init__(in_keys=in_keys, out_keys=out_keys, in_keys_inv=in_keys_inv, out_keys_inv=out_keys_inv)


	@dispatch(source="in_keys", dest="out_keys")
	def forward(self, tensordict: TensorDictBase) -> TensorDictBase:

		p0 = tensordict.get(self.in_keys[0], None)
		p1 = tensordict.get(self.in_keys[1], None)

		tensordict.set(self.out_keys[0], self._norm(p0 - p1))

		return tensordict
	

