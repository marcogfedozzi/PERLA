#!/bin/sh

#SBATCH  --job-name=bbr-collect
#SBATCH  --ntasks=1
#SBATCH  --cpus-per-task=20
#SBATCH  --mem=8G
#SBATCH  --partition=gpuv
#SBATCH  --gres=gpu:1
#SBATCH  --time=4:00:00

WORKDIR=/work/$USER/bbr
FASTWORK=/fastwork/$USER/bbr # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container
SEED="${1}"
cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR" # bind scratchdir to container

MUJOCO_GL=egl
PYOPENGL_PLATFORM=egl

apptainer exec -c --nv -H /home --bind $BIND  --env "MUJOCO_GL=$MUJOCO_GL,PYOPENGL_PLATFORM=$PYOPENGL_PLATFORM" bbr-phase0-collect.sif python3 scripts/phase0_dataset_creation.py -m  \
 hydra.sweeper.num_samples=100 hydra.sweeper.seed=$SEED \
 dataset.path=$DATADIR/toyreach_data_move_$SEED \
 --config-name run_collection_action
    

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

