import torch
import torchrl
import torchrl.envs
from typing import Dict, List, Union, Tuple
from tensordict import TensorDictBase
from tensordict.nn import dispatch
from functools import partial
import torchvision.transforms.functional as F
from torchvision.transforms import ColorJitter, GaussianBlur, RandomResizedCrop, InterpolationMode
import torchvision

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
	
class ExtractJointsTransform(torchrl.envs.transforms.Transform):
	def __init__(self, indexes: Dict[str, List[int]],
				 in_keys = None, out_keys = None, 
				 in_keys_inv = None, out_keys_inv = None,):
		"""Keep only the joints corresponding to the provided indexes."""
		self.indexes = indexes

		super().__init__(in_keys=in_keys, out_keys=out_keys, in_keys_inv=in_keys_inv, out_keys_inv=out_keys_inv)

	@dispatch(source="in_keys", dest="out_keys")
	def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
		for in_key, out_key in zip(self.in_keys, self.out_keys):
			obs = tensordict.get(in_key, None)

			if obs is not None:
				for sub_key, idx in self.indexes.items(): # this nested loop allows to specify both "key" and ("next", "key") as in_keys within the same tranform
					if sub_key in in_key:
						tensordict.set(out_key, obs[..., idx])
						break
				
			elif not self.missing_tolerance:
				raise KeyError(f"'{in_key}' not found in tensordict {tensordict}")
	
		return tensordict

class JointAngle2SinCos(torchrl.envs.transforms.Transform):
	"""Transform angles in [sin,cos] representation, doubling the size of the vector"""
			

	@dispatch(source="in_keys", dest="out_keys")
	def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
		for in_key, out_key in zip(self.in_keys, self.out_keys):
			
			obs = tensordict.get(in_key, None)
			out_sin = torch.sin(obs)
			out_cos = torch.cos(obs)
			out = torch.cat([out_sin, out_cos], dim=-1)

			tensordict.set(out_key, out)
	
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
	

class MultiColorJitter(torchrl.envs.transforms.Transform, ColorJitter):
	"""
	An implementation of the ColorJitter that operates on multiple keys at once.

	The same parameters are applied to all keys, resulting in consistent transformations.
	Operations are further optimized when compared to the original 
	"""
	def __init__(
		self, 
		brightness: Union[float, Tuple[float, float]] = 0, 
		contrast: Union[float, Tuple[float, float]] = 0, 
		saturation: Union[float, Tuple[float, float]] = 0,
		hue: Union[float, Tuple[float, float]] = 0,
		per_key_std: float = 0.0,
		in_keys = None, out_keys = None, 
		in_keys_inv = None, out_keys_inv = None,
	):
		
		torchrl.envs.transforms.Transform.__init__(
			self, in_keys=in_keys, out_keys=out_keys, 
			in_keys_inv=in_keys_inv, out_keys_inv=out_keys_inv
		)

		ColorJitter.__init__(
			self, 
			brightness=brightness, 
			contrast=contrast, 
			saturation=saturation,
			hue=hue
		)

		self.foos = []
		self.limits = []

		# Only add the transformation actually used
		# Note: if one factor is None, avoid executing the operation to save computation
		if self.brightness is not None:
			self.foos.append(F.adjust_brightness)
			self.limits.append(self.brightness)

		if self.contrast is not None:
			self.foos.append(F.adjust_contrast)
			self.limits.append(self.contrast)

		if self.saturation is not None:
			self.foos.append(F.adjust_saturation)
			self.limits.append(self.saturation)

		if self.hue is not None:
			self.foos.append(F.adjust_hue)
			self.limits.append(self.hue)

		self.limits = torch.stack([
			torch.as_tensor(limit) for limit in self.limits
		])

		self.foos

		self._Nt = len(self.foos)

		self.per_key_std = per_key_std # how much to vary the sampled values for each key

	def sample_foos(self, num_keys=1):
		ids = torch.randperm(self._Nt)
		limits 	= self.limits[ids]
		values 	= torch.empty(self._Nt).uniform_(0, 1).mul_(limits[:, 1] - limits[:, 0]).add_(limits[:, 0])
		jit_values = torch.randn((num_keys, self._Nt)).mul_(self.per_key_std).add_(values[None, :]).clamp_(limits[None, :, 0], limits[None, :, 1])
		return ids, jit_values
	
	def jitter_value(self, value, limits):
		"""Add random variability to the sampled value
		
		Use to avoid too-strong color consistency across keys.
		"""

		return torch.randn(1).mul_(self.per_key_std).add_(value).clamp_(limits[0], limits[1])


	@dispatch(source="in_keys", dest="out_keys")
	def forward(self, tensordict: TensorDictBase) -> TensorDictBase:

		ids, edit_values = self.sample_foos(len(self.in_keys))
		
		for in_key, out_key, values_key in zip(self.in_keys, self.out_keys, edit_values):
			out = tensordict.get(in_key, None)
			# randomly update value

			for i, value in zip(ids, values_key):
				out = self.foos[i](out, value)

			tensordict.set(out_key, out)

		return tensordict
	

class MultiGaussianBlur(torchrl.envs.transforms.Transform):
	def __init__(
		self, 
		kernel_size: int = 5,
		sigma: float | Tuple[float, float] = (0.1, 2.0), 
		in_keys = None, out_keys = None, 
		in_keys_inv = None, out_keys_inv = None,
	):
		torchrl.envs.transforms.Transform.__init__(
			self, in_keys=in_keys, out_keys=out_keys, 
			in_keys_inv=in_keys_inv, out_keys_inv=out_keys_inv
		)

		self.kernel_size = kernel_size
		self.sigma = sigma

	def get_params(self, sigma_min, sigma_max):
		return torch.empty(1).uniform_(sigma_min, sigma_max).item()
	
	@dispatch(source="in_keys", dest="out_keys")
	def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
		sigma = self.get_params(self.sigma[0], self.sigma[1])

		td_shape = tensordict.batch_size

		tensordict = tensordict.reshape(-1) # if batch_size is 2D (e.g. multiple replay buffers) gaussian_blur complains

		for in_key, out_key in zip(self.in_keys, self.out_keys):
			out = tensordict.get(in_key, None)
			out = F.gaussian_blur(out, self.kernel_size, [sigma, sigma])

			tensordict.set(out_key, out)

		tensordict = tensordict.reshape(td_shape)
		
		return tensordict

class MultiRandomResizedCrop(torchrl.envs.transforms.Transform):
	"""
	An extension of the [RandomResizedCrop](!https://docs.pytorch.org/vision/main/generated/torchvision.transforms.RandomResizedCrop.html)
	torchvision transform, that applies the same crop operation to all input keys.
	"""
	
	def __init__(self, 
		size = None,
		scale=[0.8, 1.0], ratio=[3.0/4.0, 4.0/3.0], 
		interpolation=InterpolationMode.BILINEAR, antialias=True,
		in_keys = None, out_keys = None, 
		in_keys_inv = None, out_keys_inv = None):

		torchrl.envs.transforms.Transform.__init__(
			self, in_keys=in_keys, out_keys=out_keys, 
			in_keys_inv=in_keys_inv, out_keys_inv=out_keys_inv
		)
		_size = size if size is not None else 0
		# Use the size of the input image if none is provided

		# Use component logic instead of multiple inheritance
		self._RRC = RandomResizedCrop(size=_size, scale=scale, ratio=ratio, 
			interpolation=interpolation, antialias=antialias)
		

		self.maybe_get_size = (lambda x: self._RRC.size) if self._RRC.size[0] > 0 else (lambda x: x.shape[-2:]) # assume torch ordering (B,C,H,W)

	
	@dispatch(source="in_keys", dest="out_keys")
	def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
		
		params = None
		
		td_shape = tensordict.batch_size

		tensordict = tensordict.reshape(-1) # if batch_size is 2D (e.g. multiple replay buffers) resized_crop complains
		#with tensordict.view(-1) as tdt:
		# 
		for in_key, out_key in zip(self.in_keys, self.out_keys):

			out = tensordict.get(in_key, None)
			if params is None:
				params = self._RRC.get_params(out, self._RRC.scale, self._RRC.ratio)

			tensordict.set(out_key, F.resized_crop(out, *params, self.maybe_get_size(out), self._RRC.interpolation, antialias=self._RRC.antialias))

		tensordict = tensordict.reshape(td_shape)
		
		return tensordict

class MultiPILResize(torchrl.envs.transforms.Transform):
	"""A simple wrapper to apply resizing to PIL images"""
	def __init__(self, 
		size: int | List[int], interpolation = InterpolationMode.BILINEAR,
		in_keys = None, out_keys = None, 
		in_keys_inv = None, out_keys_inv = None):

		torchrl.envs.transforms.Transform.__init__(
			self, in_keys=in_keys, out_keys=out_keys, 
			in_keys_inv=in_keys_inv, out_keys_inv=out_keys_inv
		)

		self.size = size
		self.interpolation = interpolation

	
	
	@dispatch(source="in_keys", dest="out_keys")
	def forward(self, tensordict: TensorDictBase) -> TensorDictBase:
	
		for in_key, out_key in zip(self.in_keys, self.out_keys):

			out: torch.Tensor = tensordict.get(in_key, None)

			# move channel around			
			tensordict.set(out_key, F.resize(out.permute(0,1,4,2,3), self.size, self.interpolation).permute(0,1,3,4,2))
		
		return tensordict
