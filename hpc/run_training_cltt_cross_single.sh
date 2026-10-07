#!/bin/sh

#SBATCH  --job-name=arche-training
#SBATCH  --nodes=1
#SBATCH  --gres=gpu:4
#SBATCH  --ntasks-per-node=4
#SBATCH  --partition=gpuv
#SBATCH  --time=4:00:00
#SBATCH  --mem=20G

WORKDIR=/work/$USER/arche
FASTWORK=/fastwork/$USER/arche # highly volatile memory, data is copied there
DATADIR=/scratch/data # location of the data from *within* the container

mkdir -p $SLURM_SCRATCHDIR/tmpdata
mkdir -p $SLURM_SCRATCHDIR/var/tmp


SEED=0
WEIGHTS="none"
ABLATION=""
VISION="cartesian"

parse_args() {
	while [[ $# -gt 0 ]]; do
		case "$1" in
			-w|--weights)
				WEIGHTS="${2}"
				shift 2
				;;
			-a|--ablate)
				ABLATION="module.multi2vis_projector=null module.multi2ppc_projector=null ~callbacks.eval_multimodal_callback"
				shift 1
				;;
			-v|--vision)
				VISION="${2}"
				shift 2
				;;
			*)
				if [[ $1 =~ ^[0-9]+$ ]]; then
					SEED="${1}"
				fi
				shift
				;;
			\?)
				echo "Usage: $0 [--weights <VALUE>] [--ablate] [SEED]"
				exit 0
				;;
		esac
	done
}

parse_args "$@"
# NOTE: FASTWORK/data is already copied (after de-flattening trajectories) into /tmp ($SLURM_SCRATCHDIR/tmpdata)
# so there is really no gain in copying from FASTWORK/data to SLURM_SCRATCHDIR beforehand
BIND="$WORKDIR/:/home,$FASTWORK/data:$DATADIR,$SLURM_SCRATCHDIR/tmpdata:/tmp,$SLURM_SCRATCHDIR/var/tmp:/var/tmp" # bind scratchdir to container

cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"

srun apptainer exec  -c --nv -H /home --bind $BIND arche-phase0-train.sif \
 python /home/scripts/train.py \
 +hpc=default \
 trainer.num_nodes=1 trainer.devices=4 \
 trainer.min_epochs=200 trainer.max_epochs=200 \
 datamodule.datapath=${DATADIR} \
 logger.project=simclr_tt_visppc_cross \
 loglevel=info \
 datamodule.batch_size=512 \
 variants=large \
 variants/net=simclr_tt_visppc_cross \
 variants/frame_skip=mix \
 datamodule.train_replay_buffer_params.sample_from_all=false \
 +datamodule.train_replay_buffer_params.num_buffer_sampled=128 \
 datamodule/scene_params/weights=${WEIGHTS} \
 seed=${SEED} \
 module.vis_encoder.embedding_size=256 \
 module.ppc_encoder.embedding_size=64 \
 variants/vision=${VISION} \
 ${ABLATION}\
 --config-name simclr_tt
# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK


# data is not removed from $FASTWORK, so that it can be reused by other jobs
# (but could be automatically removed by the system being volatile