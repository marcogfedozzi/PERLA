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

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR" # bind scratchdir to container

cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"

apptainer exec -c --nv -H /home --bind $BIND bbr-phase0-collect.sif python3 /home/run/run_collection.py \
 collection.n_samples=50 collection.runseed=$SEED \
 ds_variants/collection=frame_skip \
 dataset.path=$DATADIR/toyreach_data_$SEED \
 --config-name run_collection_action
 
#policy.module.prereaching.target_scheduler.attn_sched.v1sh.device=cpu\
    

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

