#!/bin/sh
#PBS -N bbr-training
#PBS -l select=1:ncpus=16:mpiprocs=16:ngpus=4:scratch=8gb
#PBS -q gpu
#PBS -M marco.fedozzi@iit.it
#PBS -m abe
#PBS -j oe

WORKDIR=/work/$USER/bbr
FASTWORK=/fastwork/$USER # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR,$FASTWORK/tmp:/tmp,$FASTWORK/var/tmp:/var/tmp" # bind scratchdir to container

mkdir -p $FASTWORK/tmp
mkdir -p $FASTWORK/var/tmp

cd $WORKDIR
module load go-1.19.4/apptainer-1.1.8 # the "new singularity"

apptainer exec  -c --nv -H /home --bind $BIND bbr-phase0-train.sif \
 fabric run --devices=4  /home/scripts/train.py -m +hpc=default trainer.devices=4 \
 variants=cartesian logger.project=hpc-visonly-big datamodule.scene_params.sp=null --config-name visonly

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

cp -r $FASTWORK/models /$WORKDIR/models # copy results in non-volatile memory

# data is not removed from $FASTWORK, so that it can be reused by other jobs
# (but could be automatically removed by the system being volatile)