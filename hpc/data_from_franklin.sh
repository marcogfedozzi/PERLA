#!/bin/bash

# check if the variable $FRANKLIN_USERNAME is set
if [ -z "$FRANKLIN_USERNAME" ]
then
		echo "Please set the FRANKLIN_USERNAME environment variable with your Franklin username."
		exit 1
fi

# list all
# DATADIR is empty by default; if the user supplies a number it becomes _<number>
DATADIR=""
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
# default subdirectory name under script_dir/.. (can be overridden via CLI)
SAVE_SUBDIR="data"
SOURCE_SUBDIR="data"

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
            -h|--help)
                echo "Usage: $0 [--save-dir DIR] [DATA_NUMBER]"
                exit 0
                ;;
            *)
                if [[ $1 =~ ^[0-9]+$ ]]; then
                    DATADIR="_$1"
                fi
                shift
                ;;
        esac
    done
}

parse_args "$@"

SAVE_DIR="$SCRIPT_DIR/../$SAVE_SUBDIR"

# use either 'data/' or 'data_<N>/' depending on whether DATADIR is empty
rsync -avz "$FRANKLIN_USERNAME@fe01.franklin.iit.local:/fastwork/$FRANKLIN_USERNAME/arche/${SOURCE_SUBDIR}${DATADIR}/"* "$SAVE_DIR/"
