#!/bin/sh
#SBATCH  --job-name=bbr-training
#SBATCH  --ntasks=1
#SBATCH  --cpus-per-task=16
#SBATCH  --mem-per-cpu=4G
#SBATCH  --partition=debug
#SBATCH  --gres=gpu:1
#SBATCH  --time=00:15:00


WORKDIR=/work/$USER/bbr
FASTWORK=/fastwork/$USER # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR" # bind scratchdir to container

cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"

apptainer run -c --nv -H /home --bind $BIND bbr-phase0-train.sif +hpc=debug

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

cp -r $FASTWORK/models /$WORKDIR/models # copy results in non-volatile memory

# data is not removed from $FASTWORK, so that it can be reused by other jobs
# (but could be automatically removed by the system being volatile)