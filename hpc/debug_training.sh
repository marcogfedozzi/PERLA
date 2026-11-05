#!/bin/sh
#SBATCH  --job-name=perla-training-debug
#SBATCH	 --nodes=1
#SBATCH  --gres=gpu:1
#SBATCH  --ntasks-per-node=1
#SBATCH  --partition=gpuv
#SBATCH  --time=00:15:00

WORKDIR=/work/$USER/perla
FASTWORK=/fastwork/$USER/perla # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container

mkdir -p $FASTWORK/tmp
mkdir -p $FASTWORK/var/tmp

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR,$FASTWORK/tmp:/tmp,$FASTWORK/var/tmp:/var/tmp" # bind scratchdir to container

cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"


srun apptainer exec  -c --nv -H /home --bind $BIND perla-phase0-train.sif \
 python /home/scripts/train.py +hpc=debug \
 trainer.num_nodes=1 trainer.devices=1 \
 logger.project=hpc-simclr_tt \
 loglevel=debug \
 datamodule.batch_size=128 \
 variants=large variants/net=simclr_tt_visppc \
 --config-name simclr_tt

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

cp -r $FASTWORK/models /$WORKDIR/models # copy results in non-volatile memory

# data is not removed from $FASTWORK, so that it can be reused by other jobs
# (but could be automatically removed by the system being volatile)