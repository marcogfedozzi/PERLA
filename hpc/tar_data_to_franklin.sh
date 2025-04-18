#!/bin/bash

# check if the variable $FRANKLIN_USERNAME is set
if [ -z "$FRANKLIN_USERNAME" ]
then
		echo "Please set the FRANKLIN_USERNAME environment variable with your Franklin username."
		exit 1
fi
# Put only the files that match "scenelpc_s*" in the 'data' directory inside $FILES_TO_COPY
FILES_TO_COPY=$(ls data | grep -E 'scenelpc_s[2-5]')
echo "Files to copy: $FILES_TO_COPY"

FILES_TO_EXCLUDE=""
#--exclude=$FILES_TO_EXCLUDE
# Send
tar -C data -cf - $FILES_TO_COPY   |  ssh franklin01 tar -C /fastwork/$FRANKLIN_USERNAME/data -xvf -
# Receive
#ssh <otherhost> tar -C <source> -cf - <file-list> --exclude=<excluded-file-list> | tar -C <destination> -xvf -