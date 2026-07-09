"""Code to test the differences in training vs validation distribution of the dataset
used to train the SSL model."""

import tensordict
import torch
import lightning.pytorch as pl
from lightning.pytorch.loggers import WandbLogger

import babybotreprise as bbr
from babybotreprise.training.autoencoder import _LitAutoencoder

import hydra
from omegaconf import DictConfig

import logging
import numpy as np

@hydra.main(version_base="1.3.2", config_path="../config/training", config_name="default")
def main(cfg: DictConfig):
	bbr.utils.set_logging(cfg.loglevel)
	
	pl.seed_everything(cfg.seed)

	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)

	datamodule: pl.LightningDataModule  = hydra.utils.instantiate(cfg.datamodule, transforms=transforms, 
															   shuffle_scenes=False, randomize_batch_order=False)
	
	datamodule.prepare_data()

	# Counts:
	# Attn
	
	count50 = 0
	count500 = 0
	for scene_name in datamodule.scene_names:
		if "_fs10_" in scene_name:
			count50 += 1
		elif "_fs100_" in scene_name:
			count500 += 1
	
	print(f"10ms: {count50/len(datamodule.scene_names)} | 100ms: {count500/len(datamodule.scene_names)}")

	#return

	datamodule.setup("fit")

	dl = datamodule.train_dataloader()

	#print(datamodule.scene_names)
	
	#print(datamodule.scene_weights)

	batch_size = torch.prod(torch.tensor(datamodule.batch_size)).item()
	"""
	for idx, batch in enumerate(datamodule.train_dataloader(), 0):
		print(idx)
		print(batch[("index", "index")])

		if idx >= len(datamodule.train_dataloader())+ 10:
			break
	return
	"""
	
	input_td: tensordict.TensorDict = next(iter(dl))
	
	#print(len(datamodule.train_dataloader())) # num_trajectories * 3600 (len of a trajectory) / batch_size
	#print(len(datamodule.val_dataloader()))
	#print(batch_size)
	#print(input_td)

	#t_mean = torch.empty(len(datamodule.train_dataloader()*datamodule.batch_size), dtype=torch.float32)
	seen_instants = [set() for _ in range(len(datamodule.scene_names))]
	found = False
	C = 0 #56

	hits = np.zeros(((len(dl)+C), len(datamodule.scene_names)), dtype=int)
	non_hits = np.zeros(((len(dl)+C), len(datamodule.scene_names)), dtype=int)

	dl.reset()
	"""
	for idx, batch in enumerate(dl, 0):
		buffer_idxs = batch[("index", "buffer_ids")]
		
		if idx == len(dl) + C:
			break

		for bidx in range(buffer_idxs.shape[0]):
			scene_idx = buffer_idxs[bidx].item()
			instant_idx = batch[("index", "index")][bidx].item()
			if instant_idx in seen_instants[scene_idx]:
				#logging.warning(f"Instant {instant_idx} from scene {datamodule.scene_names[scene_idx]} already seen!")
				#logging.info(f"{idx} - {scene_idx} - {instant_idx}")
				
				#found = True
				hits[idx, scene_idx] += 1
				
			else:
				non_hits[idx, scene_idx] += 1
				seen_instants[scene_idx].add(instant_idx)

		print(f"--- {idx} ---")
		for sid, sampler in enumerate(dl.sampler):
			print(f"{sid}-sampler run_out? [{sampler.ran_out}]")
		


	for idx, _s in enumerate(seen_instants):
		logging.info(f"{idx} - {len(_s)} instants seen | hits: {hits[:, idx]} non-hits: {non_hits[:, idx]}")

	"""

	
	def _print_td(td: tensordict.TensorDict, name: str):
		print(f"{name} - { {k: v for k, v in td.items()} }")

	def analize_dataset(dataloader, stage: str):
		
		tot_len = len(dataloader)*batch_size
		
		unwrapped = tensordict.TensorDict(
			{k: tensordict.MemoryMappedTensor.empty(tot_len, torch.prod(torch.tensor(input_td[("input", k)].shape[1:]))) \
				for k in input_td["input"].keys()},
				batch_size=[tot_len])

		has_tgt = "target" in  input_td.keys()
			
		if has_tgt:
			diff =tensordict.TensorDict({k: tensordict.MemoryMappedTensor.empty(tot_len) for k in input_td["input"].keys()},
									batch_size=[tot_len])

			sim_func = lambda x, y: torch.mean((x - y) ** 2, dim=-1)

		for idx, batch in enumerate(dataloader, 0):
			if idx >= len(dataloader):
				break

			for k in batch["input"].keys():
				_in = batch[("input", k)].reshape(batch_size, -1)
				unwrapped[k][idx*batch_size:(idx+1)*batch_size] = _in

				if has_tgt:
					_tgt = batch[("target", k)].reshape(batch_size, -1)
					diff[k][idx*batch_size:(idx+1)*batch_size] = sim_func(_in, _tgt)


		print(f"\n=== Statistics for {stage} dataset ===")

		print("Collective general statistics:")
		_print_td(unwrapped.mean(), "Mean")
		_print_td(unwrapped.std(), "Std")
		_print_td(unwrapped.abs().mean(), "Mean of Abs")
		_print_td(unwrapped.abs().std(), "Std of Abs")

		median_per_item = tensordict.TensorDict({k: unwrapped[k].median(dim=1).values for k in unwrapped.keys()}, batch_size=unwrapped.batch_size) # median per item across all features
		_print_td(median_per_item.mean(), "Mean of medians")
		_print_td(median_per_item.std(), "Std of medians")

		if has_tgt:
			print("\nDifference statistics:")
			_print_td(diff.mean(), "Mean")
			_print_td(diff.std(), "Std")
			_print_td(diff.max(), "Max")
			_print_td(diff.min(), "Min")
		
	def _diff_N_timesteps(dataloader, stage: str, num_scenes: int, skip: int):
		# Assume that items are ordered by buffer and scene in a batch
		print(f"\n=== Statistics for {stage} dataset ===")
		sim_func = lambda x, y: torch.mean((x - y) ** 2, dim=-1)
		print(batch_size, num_scenes, skip)
		_diff_batch_size = batch_size // num_scenes - skip
		_size = len(dataloader)*_diff_batch_size
		print(_size)
		
		diff = tensordict.TensorDict({k: tensordict.MemoryMappedTensor.empty(_size) for k in input_td["input"].keys()},
								batch_size=[_size])

		for idx, batch in enumerate(dataloader, 0):
			if idx >= len(dataloader):
				break

			for k in batch["input"].keys():
				_in = batch[("input", k)].reshape(batch_size, -1)
				_sim = 0

				for i in range(num_scenes):
					start_idx = i * (batch_size // num_scenes)
					end_idx = (i + 1) * (batch_size // num_scenes)
					_in_scene = _in[start_idx:end_idx]
					print(batch[("index", "buffer_ids")][start_idx:end_idx])
					print(batch[("index", "index")][start_idx:end_idx])

					# Here you can compute statistics per scene if needed

					_sim += sim_func(_in_scene[:-skip], _in_scene[skip:])

				diff[k][idx*_diff_batch_size:(idx+1)*_diff_batch_size] = _sim / num_scenes
		
	
		print(f"\nDifference statistics [{skip}]:")
		_print_td(diff.mean(), "Mean")
		_print_td(diff.std(), "Std")
		_print_td(diff.max(), "Max")
		_print_td(diff.min(), "Min")
		print("Median:", {k: v.median() for k, v in diff.items()})
		del diff

	
	analize_dataset(datamodule.train_dataloader(), "train")

	analize_dataset(datamodule.val_dataloader(), "val")

	print("============")

	
	#_diff_N_timesteps(datamodule.train_dataloader(), "train", len(datamodule.scene_names), skip=1)
	#_diff_N_timesteps(datamodule.train_dataloader(), "train", len(datamodule.scene_names), skip=10)
	#_diff_N_timesteps(datamodule.train_dataloader(), "train", len(datamodule.scene_names), skip=20)
	#_diff_N_timesteps(datamodule.train_dataloader(), "train", len(datamodule.scene_names), skip=100)

	print("============")
	#_diff_N_timesteps(datamodule.val_dataloader(), "val", len(datamodule.scene_names), skip=1)
	#_diff_N_timesteps(datamodule.val_dataloader(), "val", len(datamodule.scene_names), skip=10)
	#_diff_N_timesteps(datamodule.val_dataloader(), "val", len(datamodule.scene_names), skip=20)
	#_diff_N_timesteps(datamodule.val_dataloader(), "val", len(datamodule.scene_names), skip=100)

if __name__ == "__main__":

	bbr.utils.register_resolvers()

	main()