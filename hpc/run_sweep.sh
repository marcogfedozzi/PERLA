#!/bin/sh

#SBATCH  --job-name=bbr-sweep
#SBATCH  --ntasks=1
#SBATCH  --cpus-per-task=16
#SBATCH  --mem=8G
#SBATCH  --partition=gpuv
#SBATCH  --gres=gpu:4
#SBATCH  --time=1:00:00
# DEBUG low time

WORKDIR=/work/$USER/bbr
FASTWORK=/fastwork/$USER # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container
SWEEP_ID="${1}"

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR,$FASTWORK/tmp:/tmp,$FASTWORK/var/tmp:/var/tmp" # bind scratchdir to container

mkdir -p $FASTWORK/tmp
mkdir -p $FASTWORK/var/tmp

cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"


apptainer exec -c --nv -H /home --bind $BIND bbr-phase0-train.sif wandb agent $SWEEP_ID

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

#cp -r $FASTWORK/models /$WORKDIR/models # copy results in non-volatile memory

# data is not removed from $FASTWORK, so that it can be reused by other jobs
# (but could be automatically removed by the system being volatile)