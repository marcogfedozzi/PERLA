#!/bin/bash

CRED_FILE=$PWD/.smbcredentials
if [ -n "$SUDO_USER" ]; then
    TARGET_UID=$(id -u "$SUDO_USER")
    TARGET_GID=$(id -g "$SUDO_USER")
else
    TARGET_UID=$(id -u)
    TARGET_GID=$(id -g)
fi

mount -t cifs -o credentials=$CRED_FILE,uid=$TARGET_UID,gid=$TARGET_GID //10.245.71.15/home/cognitive_interactions/Experiments/2025/Fedozzi/bbr/data_new ./data
mount -t cifs -o credentials=$CRED_FILE,uid=$TARGET_UID,gid=$TARGET_GID //10.245.71.15/home/cognitive_interactions/Experiments/2025/Fedozzi/bbr/data_old ./data_old
mount -t cifs -o credentials=$CRED_FILE,uid=$TARGET_UID,gid=$TARGET_GID //10.245.71.15/home/cognitive_interactions/Experiments/2025/Fedozzi/bbr/plots ./plots
mount -t cifs -o credentials=$CRED_FILE,uid=$TARGET_UID,gid=$TARGET_GID //10.245.71.15/home/cognitive_interactions/Experiments/2025/Fedozzi/bbr/videos ./videos
mount -t cifs -o credentials=$CRED_FILE,uid=$TARGET_UID,gid=$TARGET_GID //10.245.71.15/home/cognitive_interactions/Experiments/2025/Fedozzi/bbr/models ./models
mount -t cifs -o credentials=$CRED_FILE,uid=$TARGET_UID,gid=$TARGET_GID //10.245.71.15/home/cognitive_interactions/Experiments/2025/Fedozzi/bbr/toys4k ./toys4k
mount -t cifs -o credentials=$CRED_FILE,uid=$TARGET_UID,gid=$TARGET_GID //10.245.71.15/home/cognitive_interactions/Experiments/2025/Fedozzi/bbr/room_textures ./room_textures
mount -t cifs -o credentials=$CRED_FILE,uid=$TARGET_UID,gid=$TARGET_GID //10.245.71.15/home/cognitive_interactions/Experiments/2025/Fedozzi/bbr/toyreach_data_old ./toyreach_data_old