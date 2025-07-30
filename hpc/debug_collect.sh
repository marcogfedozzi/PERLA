#!/bin/sh
#SBATCH  --job-name=bbr-collect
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

apptainer run -c --nv -H /home --bind $BIND bbr-phase0-collect.sif dataset.path=$DATADIR/data simulation.n_steps=6000 --config-name dataset_cnlzd_lpc

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

