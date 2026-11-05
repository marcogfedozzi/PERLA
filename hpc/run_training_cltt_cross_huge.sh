#!/bin/sh

#SBATCH  --job-name=perla-training
#SBATCH	 --nodes=2
#SBATCH  --gres=gpu:4
#SBATCH  --ntasks-per-node=4
#SBATCH  --partition=gpuv
#SBATCH  --time=4:00:00
#SBATCH  --mem=16G

WORKDIR=/work/$USER/perla
FASTWORK=/fastwork/$USER/perla # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container

mkdir -p $SLURM_SCRATCHDIR/tmp
mkdir -p $SLURM_SCRATCHDIR/var/tmp

# export NCCL_DEBUG=INFO
# export TORCH_DISTRIBUTED_DEBUG=DETAIL
# export PYTHONUNBUFFERED=1

SEED=0
WEIGHTS="none"

cp -r $FASTWORK/data $SLURM_SCRATCHDIR  # move files to scratch to avoid accessing shared filesystem

ls $SLURM_SCRATCHDIR/data | wc -l

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -w|--weights)
				WEIGHTS="${2}"
				shift 2
                ;;
            *)
                if [[ $1 =~ ^[0-9]+$ ]]; then
                    SEED="${1}"
                fi
                shift
                ;;
            \?)
                echo "Usage: $0 [--weights] [SEED]"
                exit 0
                ;;
        esac
    done
}

parse_args "$@"

BIND="$WORKDIR/:/home,$SLURM_SCRATCHDIR:$DATADIR,$SLURM_SCRATCHDIR/tmp:/tmp,$SLURM_SCRATCHDIR/var/tmp:/var/tmp,/dev/shm:/dev/shm" # bind scratchdir to container

cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"

srun apptainer exec  -c --nv -H /home --bind $BIND perla-phase0-train.sif \
 python /home/scripts/train.py \
 +hpc=default \
 trainer.num_nodes=2 trainer.devices=4 \
 trainer.min_epochs=100 trainer.max_epochs=100 \
 logger.project=hpc-simclr_tt_cross \
 loglevel=info \
 datamodule.batch_size=512 \
 variants=large variants/net=simclr_tt_visppc_cross \
 variants/frame_skip=mix \
 #datamodule.use_temp_local_datapath=false \
 +datamodule.train_replay_buffer_params.num_buffer_sampled=16 \
 datamodule/scene_params/weights=${WEIGHTS} \
 seed=${SEED} \
 --config-name simclr_tt
 datamodule.train_replay_buffer_params.sample_from_all=false \

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

cp -r $SLURM_SCRATCHDIR/models /$SLURM_SCRATCHDIR/models # copy results in non-volatile memory

# data is not removed from $FASTWORK, so that it can be reused by other jobs
# (but could be automatically removed by the system being volatile)