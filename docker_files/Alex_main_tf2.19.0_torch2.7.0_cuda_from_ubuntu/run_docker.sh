#!/bin/bash

# Allow GUI apps
sudo apt update -y && sudo apt install -y x11-utils
xhost +local:root

# Define some paths
HOST_PROJECT_DIR="$HOME/proyectos/mamu_data_curation"
HOST_FIFTYONE_DB="$HOST_PROJECT_DIR/fiftyonedb"
HOST_GAZECAPTURE_DIR_v3="/mnt/d/GazeCapture"
HOST_GAZECAPTURE_DIR_v4="/mnt/d/GazeCaptureV4"
HOST_GAZECAPTURE_DIR_test="/mnt/d/GazeCapture_test"
HOST_RCLONE_CONFIG="$HOME/.config/rclone"

# Ensure all needed folders exist and are writable
mkdir -p "$HOST_PROJECT_DIR" "$HOST_FIFTYONE_DB"
chmod -R 777 "$HOST_PROJECT_DIR" "$HOST_FIFTYONE_DB"

# Remove old container if it exists
docker rm -f irisbond-dclsense-mamu_data_curation-main_tf_cuda 2>/dev/null || true

# Run Docker
docker run --gpus all --rm -ti \
    --name irisbond-dclsense-mamu_data_curation-main_tf_cuda \
    -e DISPLAY=$DISPLAY \
    -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
    -v "$HOME/.Xauthority:/root/.Xauthority:rw" \
    -v "$HOME/.Xauthority:/home/ubuntu/.Xauthority:rw" \
    -v "$HOST_PROJECT_DIR:/host/mamu_data_curation" \
    -v "$HOST_FIFTYONE_DB:/host/mamu_data_curation/fiftyonedb" \
    -v "$HOST_GAZECAPTURE_DIR_v3:/host/GazeCapture" \
    -v "$HOST_GAZECAPTURE_DIR_v4:/host/GazeCapture_v4" \
    -v "$HOST_GAZECAPTURE_DIR_test:/host/GazeCapture_test" \
    -v "$HOME/.ssh:/home/ubuntu/.ssh" \
    -v "$HOST_RCLONE_CONFIG:/host/config/rclone/" \
    -e RCLONE_CONFIG="/host/config/rclone/rclone.conf" \
    -e FIFTYONE_DATABASE_DIR="/host/mamu_data_curation/fiftyonedb" \
    --ipc=host \
    --net=host \
    --cap-add SYS_ADMIN --device /dev/fuse --security-opt apparmor:unconfined \
    $USER-dclsense-mamu_data_curation-main_tf_cuda:tf2.19.0_torch2.7.0_cuda_from_ubuntu bash
