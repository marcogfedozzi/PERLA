#!/bin/bash

# check if the variable $FRANKLIN_USERNAME is set
if [ -z "$FRANKLIN_USERNAME" ]
then
		echo "Please set the FRANKLIN_USERNAME environment variable with your Franklin username."
		exit 1
fi

# list all 

DATADIR_ID=0
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
SAVE_DIR=$SCRIPT_DIR/../data

set_data_id () {
    for arg in "$@"
    do
        # check if int, if so, set DATADIR_ID to that value
        if [[ $arg =~ ^[0-9]+$ ]]
        then
            DATADIR_ID=$arg
            break
        fi
    done
}

set_data_id "$@"


rsync -avz franklin01:/fastwork/$FRANKLIN_USERNAME/bbr/data_$DATADIR_ID/* $SAVE_DIR/
