#!/bin/sh

set -e # Allows to exit script on any error

user_id=$(id -u)
group_id=$(id -g)

requirements_file=requirements.txt

cp ../../$requirements_file $requirements_file

docker build \
    --build-arg REQUIREMENTS_FILE=$requirements_file \
    --build-arg USER_ID=$user_id \
    --build-arg GROUP_ID=$group_id \
    --network="host" \
    -f Dockerfile \
    -t $USER-dclsense-mamu_data_curation-main_tf_cuda:tf2.19.0_torch2.7.0_cuda_from_ubuntu .

# docker build --no-cache
