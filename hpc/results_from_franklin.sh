#!/bin/bash

# check if the variable $FRANKLIN_USERNAME is set
if [ -z "$FRANKLIN_USERNAME" ]
then
	echo "Please set the FRANKLIN_USERNAME environment variable with your Franklin username."
	exit 1
fi

set_file_names () {
	# a function that reads all the trailing command line arguments and adds them to the FILES_TO_COPY array

	# loop over all the arguments
	for arg in "$@"
	do
		if [[ $arg == -* ]]
		then
			# remove the dash from the argument
			FILES_TO_EXCLUDE+=(${arg:1})
		# otherwise, add it to the FILES_TO_COPY array
		else
			FILES_TO_COPY+=($arg)
		fi
	done
}

set_file_names "$@"

# get the location of this bash script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
SAVE_DIR=$SCRIPT_DIR/../models

STR="donwloading files "${FILES_TO_COPY[@]}" from Franklin"

# check if FILES_TO_EXCLUDE is not empty	
if [ ${#FILES_TO_EXCLUDE[@]} -ne 0 ]
then
	# if it is not empty, print the files to exclude
	STR+=" ,ignoring "${FILES_TO_EXCLUDE[@]}
	EXC=--exclude=${FILES_TO_EXCLUDE[@]}
fi

echo $STR" and saving them to $SAVE_DIR"

ssh $FRANKLIN_USERNAME@fe01.franklin.iit.local tar -C /work/$FRANKLIN_USERNAME/bbr/models -cf - ${FILES_TO_COPY[@]} ${EXC} | tar -C $SAVE_DIR -xvf -