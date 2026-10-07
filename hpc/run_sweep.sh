#!/bin/sh

#SBATCH  --job-name=arche-sweep
#SBATCH	 --nodes=1
#SBATCH  --gres=gpu:1
#SBATCH  --ntasks-per-node=1
#SBATCH  --partition=gpuv
#SBATCH  --time=2:00:00
#SBATCH  --mem=16G

WORKDIR=/work/$USER/arche
FASTWORK=/fastwork/$USER/arche # highly volatile memory, data is copied there
DATADIR=/scratch # location of the data from *within* the container

COUNT=""

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -c|--count)
				COUNT="--count ${2}"
				shift 2
                ;;
            -s|--sweep-id)
				SWEEP_ID="${2}"
				shift 2
                ;;
            \?)
                echo "Usage: $0 [--count] [SWEEP_ID]"
                exit 0
                ;;
        esac
    done
}

parse_args "$@"
echo "Starting run wandb agent $SWEEP_ID $COUNT"

BIND="$WORKDIR/:/home,$FASTWORK:$DATADIR,$FASTWORK/tmp:/tmp,$FASTWORK/var/tmp:/var/tmp" # bind scratchdir to container

mkdir -p $FASTWORK/tmp
mkdir -p $FASTWORK/var/tmp

cd $WORKDIR
module load apptainer-1.4.1 # the "new singularity"


srun apptainer exec -c --nv -H /home --bind $BIND arche-phase0-train.sif wandb agent $SWEEP_ID $COUNT

# notice that the container will read/write from files that, from the point of view of the container, are in $DATADIR
# but that for the host are located in $FASTWORK

#cp -r $FASTWORK/models /$WORKDIR/models # copy results in non-volatile memory

# data is not removed from $FASTWORK, so that it can be reused by other jobs
# (but could be automatically removed by the system being volatile)