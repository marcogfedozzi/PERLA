#!/bin/bash

# check if the variable $FRANKLIN_USERNAME is set
if [ -z "$FRANKLIN_USERNAME" ]
then
		echo "Please set the FRANKLIN_USERNAME environment variable with your Franklin username."
		exit 1
fi

FILES_TO_COPY="config src scripts hpc run rm_incomplete_trajectories.sh"
FRANKLIN_NUM=1

# check the command line arguments:
# if -d is passed, then add "data" to FILES_TO_COPY
# if -m is passed, then add "dmbn-train.sif" to FILES_TO_COPY

parse_args() {
    while [[ $# -gt 0 ]]; do
		case "$1" in	
			d )
				FILES_TO_COPY="$FILES_TO_COPY data"
				;;
			t )
				FILES_TO_COPY="$FILES_TO_COPY perla-phase0-train.sif"
				;;
			c )
				FILES_TO_COPY="$FILES_TO_COPY perla-phase0-collect.sif"
				;;
			m )
				FILES_TO_COPY="$FILES_TO_COPY MIMo"
				;;
			k )
				FILES_TO_COPY="$FILES_TO_COPY toys4k room_textures"
				;;
			*)
				if [[ $1 =~ ^[1-2]+$ ]]; then
					FRANKLIN_NUM="${1}"
				fi
				shift
				;;
			\? )
				echo "Usage: utils/copy_to_franklin.sh [options]"
				echo "  -d: copy the data folder"
				echo "  -t: copy the perla-phase0-train.sif file"
				echo "  -c: copy the perla-phase0-collect.sif file"
				echo "  -m: copy the MIMo folder"
				echo "  -k: copy the toys4k and room_textures folders"
				exit 1
				;;
		esac
	done
}

parse_args "$@"

#scp -r $FILES_TO_COPY franklin01:/work/$FRANKLIN_USERNAME/perla
rsync -avz $FILES_TO_COPY $FRANKLIN_USERNAME@fe0${FRANKLIN_NUM}.franklin.iit.local:/work/$FRANKLIN_USERNAME/perla