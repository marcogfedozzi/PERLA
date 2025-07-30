#!/bin/sh

#SBATCH  --job-name=bbr-collect
#SBATCH  --ntasks=4
#SBATCH  --cpus-per-task=8
#SBATCH  --mem=8G
#SBATCH  --partition=cpu
#SBATCH  --gres=gpu:1
#SBATCH  --time=00:20:00

WORKDIR=/work/$USER/bbr
FASTWORK=/fastwork/$USER # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR" # bind scratchdir to container

cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"

#apptainer run -c --nv -H /home --bind $BIND bbr-phase0-collect.sif -m dataset.path=$DATADIR/data
apptainer exec -c --nv -H /home --bind $BIND bbr-phase0-collect.sif /home/run/run_collection.py dataset.path=$DATADIR/data

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

