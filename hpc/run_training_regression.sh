#!/bin/sh

#SBATCH  --job-name=perla-training
#SBATCH	 --nodes=1
#SBATCH  --gres=gpu:1
#SBATCH  --ntasks-per-node=1
#SBATCH  --partition=gpuv
#SBATCH  --time=1:00:00
#SBATCH  --mem=4G

# 5b1f6460, 5089576c, 049827ee, fd1b8d5e, 82611469, 05b474c1

WORKDIR=/work/$USER/perla
FASTWORK=/fastwork/$USER/perla # highly volatile memory, data is copied there
DATADIR=/scratch/data # location of the data from *within* the container
LOCAL_DATA=$FASTWORK/randmove_toyreach_data

mkdir -p $SLURM_SCRATCHDIR/tmpdata
mkdir -p $SLURM_SCRATCHDIR/var/tmp


SEED=0
RUN_ID="none"


parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -r|--run-id)
				RUN_ID="${2}"
				shift 2
                ;;
            *)
                if [[ $1 =~ ^[0-9]+$ ]]; then
                    SEED="${1}"
                fi
                shift
                ;;
            \?)
                echo "Usage: $0 [--run-id] [SEED]"
                exit 0
                ;;
        esac
    done
}

parse_args "$@"
# NOTE: FASTWORK/data is already copied (after de-flattening trajectories) into /tmp ($SLURM_SCRATCHDIR/tmpdata)
# so there is really no gain in copying from FASTWORK/data to SLURM_SCRATCHDIR beforehand
BIND="$WORKDIR/:/home,$LOCAL_DATA:$DATADIR,$SLURM_SCRATCHDIR/tmpdata:/tmp,$SLURM_SCRATCHDIR/var/tmp:/var/tmp" # bind scratchdir to container

cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"

#  module/projector@module.heads.target_head.module=linear datamodule.batch_size=1024 module.run_id=7e2a72cd,38be644c,64a1b510,014eb55f,82bfbd16,db115913
#  module.project_name=simclr_tt_visppc_cross seed=range(0,5) variants=default module=regression_action logger.project=regress-simclr-action-weightedloss 
# variants/regime=default module/loss=wrapped_mse_weighted --config-name train_regression_action

srun apptainer exec  -c --nv -H /home --bind $BIND --env HYDRA_FULL_ERROR=1 perla-phase0-train.sif \
 python /home/scripts/train.py \
 +hpc=default \
 loglevel=info \
 seed=${SEED} \
 logger.project=regress-simclr-action-L \
 \
 trainer.num_nodes=1 trainer.devices=1 \
 \
 variants=default\
 variants/frame_skip=short \
 variants/regime=default \
 \
 datamodule.batch_size=1024 \
 datamodule.datapath=$DATADIR \
 \
 module/projector@module.heads.target_head.module=linear\
 module.run_id=$RUN_ID\
 module.project_name=simclr_tt_visppc_cross\
 module/loss=wrapped_mse_weighted\
 \
 --config-name train_regression_action
# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK


# data is not removed from $FASTWORK, so that it can be reused by other jobs
# (but could be automatically removed by the system being volatile)