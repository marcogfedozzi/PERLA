#!/bin/sh

#SBATCH  --job-name=bbr-collect
#SBATCH  --ntasks=1
#SBATCH  --cpus-per-task=4
#SBATCH  --mem=8G
#SBATCH  --partition=gpuv
#SBATCH  --gres=gpu:1
#SBATCH  --time=4:00:00

WORKDIR=/work/$USER/bbr
FASTWORK=/fastwork/$USER/bbr # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container
SEED="${1}"
USE_FS_LONG="${2}"
MUJOCO_GL=egl
PYOPENGL_PLATFORM=egl

FS_LONG="simulation.frame_skip=100 simulation.n_steps=512 collector.frames_per_batch=64"
FS_LONG_ARGS=""

USE_MOCAP="policy/module/prereaching/target_scheduler=mocap policy/module/prereaching/target_scheduler/weights=none"
USE_MOCAP_ARGS=""

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -l|--fs-long)
				FS_LONG_ARGS="$FS_LONG"
				shift
                ;;
            -m|--use-mocap)
				USE_MOCAP_ARGS="$USE_MOCAP"
				shift
                ;;
            -h|--help)
                echo "Usage: $0 [--fs-long] [--use-mocap] [SEED]"
                exit 0
                ;;
            *)
                if [[ $1 =~ ^[0-9]+$ ]]; then
                    SEED="${1}"
                fi
                shift
                ;;
        esac
    done
}

parse_args "$@"

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR" # bind scratchdir to container

cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"

apptainer exec -c --nv -H /home --bind $BIND  --env "MUJOCO_GL=$MUJOCO_GL,PYOPENGL_PLATFORM=$PYOPENGL_PLATFORM" bbr-phase0-collect.sif python3 scripts/phase0_dataset_creation.py -m  \
 hydra.sweeper.num_samples=50 hydra.sweeper.seed=$SEED \
 $USE_MOCAP_ARGS \
 $FS_LONG_ARGS \
 dataset.path=$DATADIR/data_$SEED \
 --config-name run_collection
 
#policy.module.prereaching.target_scheduler.attn_sched.v1sh.device=cpu\
    

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

