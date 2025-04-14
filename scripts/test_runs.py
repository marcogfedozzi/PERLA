import hydra.core
import hydra.core.global_hydra
import wandb

import torch
import omegaconf
import babybotreprise as bbr
import hydra
import os
from collections import defaultdict
from functools import partial
import lightning.pytorch as pl
import logging

def get_cfg_from_wandb(api, run_name: str):
	run = api.run(run_name)

	d = dict(run.config)

	for k in d:
		if isinstance(d[k], str):
			d[k] = eval(d[k])

	hydra.core.global_hydra.GlobalHydra.instance().clear() # Clear the global hydra instance to avoid conflicts
	
	with open(os.path.join("/tmp", "config.yaml"), "w") as f:
		cfg = omegaconf.OmegaConf.structured(d)
		omegaconf.OmegaConf.save(cfg, f)

		with hydra.initialize(version_base="1.3.2", config_path=os.path.relpath('/tmp', os.path.dirname(os.path.abspath(__file__))), job_name="config"):
			try:
				cfg = hydra.compose(config_name="config")
			

			except hydra.errors.MissingConfigException as e:
				raise e
			

	with omegaconf.open_dict(cfg):
		cfg.datamodule.datapath = os.path.join(os.getcwd(), "data")
		cfg.trainer.default_root_dir = os.path.join(os.getcwd(), "models")


	module = hydra.utils.instantiate(cfg.module)
	
	transforms  = bbr.training.utils.instantiate_transforms(cfg.transforms)

	logger = bbr.training.utils.instantiate_logger(cfg)
	datamodule = hydra.utils.instantiate(cfg.datamodule, transforms=transforms)

	trainer: pl.Trainer = hydra.utils.instantiate(cfg.trainer, logger=logger, callbacks=[])

	return cfg, datamodule, module, trainer


def epoch_num(name: str):
	return int(name.split("=")[1].split('-')[0])
	

def main():
	bbr.utils.set_logging("info")

	project_name = "vis-cart"
	entity_name = "marco-fedozzi"

	runpath = entity_name+'/'+project_name

	api = wandb.Api()

	#runs = api.runs(runpath, filters={"config.module._target_": "babybotreprise.training.autoencoder.LitBinocularAutoencoder"})
	runs = api.runs(runpath)

	run_groups = defaultdict(partial(defaultdict, list))
	test_losses = defaultdict(partial(defaultdict, list))


	for run in runs:
		cfg, datamodule, module, trainer = get_cfg_from_wandb(api, runpath+'/'+run.id)
		w = cfg.datamodule.scene_params.weights
		_cls = cfg.module._target_.split(".")[-1]
		run_groups[w][_cls].append(run.id)
	
		path = os.path.join(os.getcwd(), "models", project_name, run.id, "checkpoints")

		last = sorted(filter(lambda f: f.is_dir(), os.scandir(path)), key=lambda f: epoch_num(f.name))[-1]

		fullpath = os.path.join(path, last)

		ckptname = sorted(filter(lambda f: f.is_file(), os.scandir(fullpath)), key=lambda f: f.name)[-1]
		ckptpath = os.path.join(fullpath, ckptname)

		datamodule.prepare_data()
		datamodule.setup("test")
		for i, td in enumerate(datamodule.test_dataloader()):
			if i == 3:
				td = td[0]
				break

		try:
			sd = torch.load(ckptpath, weights_only=True)
		except Exception as e:
			sd = torch.load(ckptpath, weights_only=False)

		module.load_state_dict(sd['state_dict'])
		module.freeze()

		with torch.no_grad():
			module.eval()
			module(torch.empty_like(td)) # init lazy modules
			module.train()

		if cfg.compile_model:
			module.module.compile()
		

		with omegaconf.open_dict(cfg):
			cfg.logger.offline = True
			cfg.logger.log_model = False
		
		out = trainer.test(module, datamodule=datamodule)

		test_losses[w][_cls].append(out[0]["test_loss/loss"])

	
	print(test_losses)



if __name__ == "__main__":
	bbr.utils.register_resolvers()

	main()