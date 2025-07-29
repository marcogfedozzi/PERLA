#/bin/bash

# Run script

# Read the failed item name
# Repeat until failed_item is not empty
INIT_SEED=100
N_SEEDS=10
SEED=$INIT_SEED
i=0
echo "Starting cleanup process for Toys4k items..."
while true; do

    echo "Current seed: $SEED"
    while true; do
        # Capture the output and extract the object name
        echo "Run # $i "
        output=$(/usr/local/src/robot/cognitiveInteraction/babybot-reprise/.t_env/bin/python /usr/local/src/robot/cognitiveInteraction/babybot-reprise/test/prereaching_test.py simulation.seed=$SEED  2>&1)
        last_line=$(echo "$output" | tail -n 2)
        echo "Last line of output: $last_line"
        #failed_item=$(echo "$last_line" | grep -oP 'Object\s*name\s*=\s*\K[^_]+_[^_,]+' )

        # look for item in the format <name>_<number>_<meshid>


        failed_item=$(echo "$last_line" | grep -oP 'Object\s*name\s*=\s*\K[^_]+.*_[0-9]{3}' )

        # cleanup if error is in a collision shape
        # if [[ "$failed_item" == *_collision* ]]; then
        #     failed_item="${failed_item%%_collision*}"
        # 
        # else
        # 
        # 
        #     if [ -z "$failed_item" ]; then
        #         # if not found it might be that th item is in the format <name>_<number>
        #         failed_item=$(echo "$last_line" | grep -oP 'Object\s*name\s*=\s*\K[^_]+_[^_,]+')
        #     else
        #         # if found trim meshid
        #  
        #  
        #         failed_item=$(echo "$failed_item" | tr -d '[:space:]' | sed 's/_[0-9]\+$//')
        #     fi
        # 
        # fi

        # This sed will remove any trailing underscore followed by one or more digits
        # Example: deer_mose_23_1 -> deer_mose_23


        if [ -z "$failed_item" ]; then
            # if not found it might be that th item is in the format file not found: /path/<name>_<number>/file
            failed_item=$(echo "$last_line" | grep -oP '[^/]+_[0-9]{3}(?=/)')
        fi


        echo "Failed item: $failed_item"

        if [ -z "$failed_item" ]; then
            echo "No failed item: exiting."
            break
            #exit 1
        fi

        # Check if failed_item contains only '/' characters (possibly multiple)
        if [[ "$failed_item" =~ ^/*$ ]]; then
            echo "Failed item contains only '/': exiting."
            break
            #exit 1
        fi


        # remove the failed item from toys4 mjcf


        failed_item_type=$(echo "$failed_item" | tr -d '[:space:]' | sed 's/_[0-9]\+$//')

        echo "Removing $failed_item_type/$failed_item from Toys4k_modified_mjcf"
    #
    #    read -p "Are you sure you want to remove toys4k/$failed_item_type/$failed_item? [y/N] " confirm
    #    if [[ ! "$confirm" =~ ^[Yy]$ ]]; then
    #        echo "Aborted by user."
    #        exit 1
    #    fi
        rm -rf toys4k/"$failed_item_type"/"$failed_item"

        echo "Adding noconv.txt to /home/mfedozzi/Documents/PhD/Toys4k/Toys4k_modified/$failed_item_type/$failed_item"
        touch /home/mfedozzi/Documents/PhD/Toys4k/Toys4k_modified/"$failed_item_type"/"$failed_item"/noconv.txt

        i=$((i + 1))

        # add noconv.txt to toysk4k
    done

    if [ $SEED -ge $((N_SEEDS + INIT_SEED)) ]; then
        echo "Reached the maximum number of iterations: $N_SEEDS. Exiting."
        exit 0
    fi

    SEED=$((SEED + 1))


done