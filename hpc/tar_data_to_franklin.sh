#!/bin/bash

# check if the variable $FRANKLIN_USERNAME is set
if [ -z "$FRANKLIN_USERNAME" ]
then
		echo "Please set the FRANKLIN_USERNAME environment variable with your Franklin username."
		exit 1
fi
# Put only the files that match "scenelpc_s*" in the 'data' directory inside $FILES_TO_COPY
#FILES_TO_COPY=$(ls data | grep -E 'scenelpc_s[2-5]')
#echo "Files to copy: $FILES_TO_COPY"

FILES_TO_EXCLUDE=""
#--exclude=$FILES_TO_EXCLUDE
# Send
#tar -C data -cf - $FILES_TO_COPY   |  ssh franklin01 tar -C /fastwork/$FRANKLIN_USERNAME/data -xvf -
# Receive
#ssh <otherhost> tar -C <source> -cf - <file-list> --exclude=<excluded-file-list> | tar -C <destination> -xvf -

FILE_PATTERN="scenelpc_s[0-9]+_"

LOCAL_FILES=$(ls data | grep -E $FILE_PATTERN)
echo "##################"
echo "Local files: $LOCAL_FILES"

# Retrieve the list of files already present on the remote location
REMOTE_FILES=$(ssh franklin01 "ls /fastwork/$FRANKLIN_USERNAME/data | grep -E $FILE_PATTERN")
echo "##################"
echo "Remote files: $REMOTE_FILES"

# Find the files that are missing on the remote location
FILES_TO_COPY=$(comm -23 <(echo "$LOCAL_FILES" | sort) <(echo "$REMOTE_FILES" | sort))
echo "##################"
echo "Files to copy: $FILES_TO_COPY"

# Send only the missing files
if [ -n "$FILES_TO_COPY" ]; then
    tar -C data -cf - $FILES_TO_COPY $FILES_TO_EXCLUDE | ssh franklin01 tar -C /fastwork/$FRANKLIN_USERNAME/data -xvf -
else
    echo "No files to copy. All files are already present on the remote location."
fi