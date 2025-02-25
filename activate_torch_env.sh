#!/bin/bash

# NOTE: call 'source activate_env.sh' to run this script
ENV_FILE="environment_torch.yml"
ENV_PATH=".t_env"
ENV_NAME="bbr-torchrl"

# function to create env from ./environment.yml and install it in path ./.env
function create_env() {
    echo "Creating environment from ./$ENV_FILE"
    conda env create --file $ENV_FILE -p ./$ENV_PATH
    echo "env_prompt: \"($ENV_NAME) \"" > ./$ENV_PATH/.condarc
}

function activate_env() {
    conda activate "$PWD"/$ENV_PATH
}

if [ ! -d $ENV_PATH ]; then
    echo "The $ENV_PATH file does not exist in this directory."
    create_env
fi

echo "Activating environment from ./$ENV_FILE"

activate_env
activate_env # HACK double activation to make the .condarc have effect