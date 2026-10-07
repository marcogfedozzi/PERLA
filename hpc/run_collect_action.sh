#!/bin/sh

#SBATCH  --job-name=arche-collect-action
#SBATCH  --ntasks=1
#SBATCH  --cpus-per-task=4
#SBATCH  --mem=8G
#SBATCH  --partition=gpuv
#SBATCH  --gres=gpu:1
#SBATCH  --time=4:00:00

WORKDIR=/work/$USER/arche
FASTWORK=/fastwork/$USER/arche # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container
SEED=0
cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR" # bind scratchdir to container

MUJOCO_GL=egl
PYOPENGL_PLATFORM=egl
USE_SINGLE_TOY=""
IS_SINGLE_TOY=""

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -t|--single-toy)
				USE_SINGLE_TOY='env.env.scene_composer.toys_num_range=[1,1]'
                IS_SINGLE_TOY="single_"
				shift
                ;;
            
            -h|--help)
                echo "Usage: $0 [--single-toy] [SEED]"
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

apptainer exec -c --nv -H /home --bind $BIND  --env "MUJOCO_GL=$MUJOCO_GL,PYOPENGL_PLATFORM=$PYOPENGL_PLATFORM" arche-phase0-collect.sif python3 scripts/phase0_dataset_creation.py -m  \
 hydra.sweeper.num_samples=100 hydra.sweeper.seed=$SEED \
 dataset.path=$DATADIR/${IS_SINGLE_TOY}toyreach_data_move_${SEED} \
 ${USE_SINGLE_TOY} \
 --config-name run_collection_action
    

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

