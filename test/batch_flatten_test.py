import torch
import tensordict
import torchrl
import torchrl.data
from torchrl.data import TensorDictReplayBuffer, ReplayBufferEnsemble, LazyMemmapStorage, ReplayBuffer
import torchrl.envs
from torchrl.envs.transforms import BatchSizeTransform

from torchrl.data.replay_buffers.utils import pin_memory_output

from tensordict import (
	LazyStackedTensorDict,
	TensorDict,
	TensorDictBase,
)
from tensordict.utils import expand_as_right, expand_right


class WrapperReplayBufferEnsemble(ReplayBufferEnsemble):
	"""
	Wrapper for the ReplayBufferEnsemble to use it as a dataloader
	"""
	
	def batch_sampler(self):
		# Return the batch sampler
		return self.sampler
	
	@pin_memory_output
	def _sample(self, *args, **kwargs):

		sample, info = super(ReplayBufferEnsemble, self)._sample(*args, **kwargs)

		if isinstance(sample, TensorDictBase):
			buffer_ids = info.get(("index", "buffer_ids"))
			info.set(
				("index", "buffer_ids"), expand_right(buffer_ids, info[("index", "index")].shape)
			)
			info.batch_size = info[("index", "index")].shape
			info = info.reshape(sample.batch_size)

			if isinstance(info, LazyStackedTensorDict):
				for _info, _sample in zip(
					info.unbind(info.stack_dim), sample.unbind(info.stack_dim)
				):
					_info.batch_size = _sample.batch_size
				info = torch.stack(info.tensordicts, info.stack_dim)
			else:
				info.batch_size = sample.batch_size
			sample.update(info)

		return sample, info

def main():

	N_BUF = 4

	buffers = [None,] * N_BUF

	for i in range(N_BUF):
		buffers[i] = TensorDictReplayBuffer(storage=LazyMemmapStorage(10),batch_size=10)

		buffers[i].extend(tensordict.TensorDict(
			{
				"image": torch.randn(5, 3, 64, 64),
				"action": torch.randn(5, 4),
				"proprioception": torch.randn(5, 10),
			},
			batch_size=[5],
		))

	print(buffers[0].sample())

	rb = WrapperReplayBufferEnsemble(*buffers, sample_from_all=True, batch_size=2*N_BUF,
							  transform=BatchSizeTransform(reshape_fn=lambda data: data.reshape(2, 4)))

	sample = rb.sample()

	print(sample[("index", "index")], sample[("index", "buffer_ids")])


if __name__ == "__main__":
	main()