#!/bin/sh
#PBS -N bbr-training
#PBS -l select=4:ncpus=32:mpiprocs=16:scratch=8gb
#PBS -q cpu
#PBS -M marco.fedozzi@iit.it
#PBS -m abe
#PBS -j oe

WORKDIR=/work/$USER/bbr
FASTWORK=/fastwork/$USER # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR" # bind scratchdir to container

cd $WORKDIR
module load go-1.19.4/apptainer-1.1.8 # the "new singularity"

apptainer run -c --nv -H /home --bind $BIND bbr-phase0-collect.sif -m dataset.path=$DATADIR/data

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

