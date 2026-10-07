#!/bin/sh
#SBATCH  --job-name=arche-collect-debug
#SBATCH  --ntasks=1
#SBATCH  --cpus-per-task=8
#SBATCH  --mem=8G
#SBATCH  --partition=debug
#SBATCH  --gres=gpu:1
#SBATCH  --time=00:15:00

WORKDIR=/work/$USER/arche
FASTWORK=/fastwork/$USER/arche # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container
SEED=42

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR" # bind scratchdir to container

cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"

apptainer exec -c --nv -H /home --bind $BIND arche-phase0-collect.sif python3 /home/scripts/phase0_dataset_creation.py \
    simulation.seed=114 \
    simulation.n_steps=3600 \
    dataset.path=$DATADIR/data_debug \
    env/env/init_pose=sitting \
    policy.module.prereaching.target_scheduler.period=10 \
    policy/module/prereaching/target_scheduler/weights=attn \
    policy/module/prereaching/noise_params=consistent \
    policy/module/prereaching/field_params=weak \
    policy/module/prereaching/joint_ctrl_params=strong \
    +ds_variants/collection=frame_skip \
    overwrite=true \
    --config-name dataset_cnlzd_lpc
# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

