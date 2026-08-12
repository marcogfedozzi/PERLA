#!/bin/bash

# check if the variable $FRANKLIN_USERNAME is set
if [ -z "$FRANKLIN_USERNAME" ]
then
	echo "Please set the FRANKLIN_USERNAME environment variable with your Franklin username."
	exit 1
fi

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
SOURCE_SUBDIR="models"
SAVE_SUBDIR=""

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            -s|--save-dir)
                if [ -n "$2" ] && [[ ! "$2" =~ ^- ]]; then
                    SAVE_SUBDIR="$2"
                    shift 2
                else
                    echo "Error: $1 requires a directory name argument."
                    exit 1
                fi
                ;;
            -d|--source-dir)
                if [ -n "$2" ] && [[ ! "$2" =~ ^- ]]; then
                    SOURCE_SUBDIR="$2"
                    shift 2
                else
                    echo "Error: $1 requires a directory name argument."
                    exit 1
                fi
                ;;
            \?)
                echo "Usage: $0 [--save-dir DIR] [DATA_NUMBER]"
                exit 0
                ;;
            *)
                echo "Unrecognized argument $1"
                exit 0
                ;;
        esac
    done
}

parse_args "$@"

# if SAVE_SUBDIR is not set, assign it the same value as SOURCE_SUBDIR
if [ -z "$SAVE_SUBDIR" ]
then
	SAVE_SUBDIR="$SOURCE_SUBDIR"
fi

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


SAVE_DIR="$SCRIPT_DIR/../$SAVE_SUBDIR"

echo $STR" and saving them to $SAVE_DIR"
rsync -avz "$FRANKLIN_USERNAME@fe01.franklin.iit.local:/work/$FRANKLIN_USERNAME/bbr/${SOURCE_SUBDIR}${DATADIR}/"* "$SAVE_DIR/"