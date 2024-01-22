#!/bin/bash

# NOTE: call 'source activate_env.sh' to run this script

# function to create env from ./environment.yml and install it in path ./.env
function create_env() {
    echo "Creating environment from ./environment.yml"
    conda env create --file environment.yml -p ./.env
    echo "env_prompt: \"(bbr) \"" > ./.env/.condarc
    #echo "env_prompt: \"({name}) \"" > ./.env/.condarc
    # conda config --set env_prompt "({name}) "
}

function activate_env() {
    conda activate "$PWD"/.env
}

if [ ! -d .env ]; then
    echo "The .env file does not exist in this directory."
    create_env
fi

echo "Activating environment from ./environment.yml"

activate_env
activate_env # HACK double activation to make the .condarc have effect