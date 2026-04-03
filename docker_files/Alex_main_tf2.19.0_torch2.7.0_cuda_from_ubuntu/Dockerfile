FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu24.04
# FROM nvidia/cuda:12.5.1-cudnn-devel-ubuntu22.04

# Fix apt-get stuck
ENV DEBIAN_FRONTEND=noninteractive
# Install Linux packages
# Do NOT use just apt, use apt-get to avoid interactive questions
RUN apt-get update && apt-get install -y --no-install-recommends \
    htop nvtop git-lfs tmux unzip wget curl libcurl4 libgl1 ca-certificates fuse3 \
    libjpeg8-dev libglib2.0-0 openssh-client sudo
    # a version of libssl3 is already included in Ubuntu
# unzip and curl to allow rclone install
# libcurl4 to ensure it is installed for fiftyone mongodb dependency
# ca-certificates to avoid certificates error when doing curl download
# fuse3 to mount Box.com with rclone via FUSE
# libjpeg8-dev To fix error loading shared libraries libjpeg.so.8: https://stackoverflow.com/a/74582087
# libglib2.0-0 ImportError: libgthread-2.0.so.0

# Remove password for sudo users
RUN echo "user ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

RUN wget https://rclone.org/install.sh -O ~/rclone_install.sh
RUN bash ~/rclone_install.sh
RUN rm ~/rclone_install.sh

RUN echo 'export PS1="\[\e]0;\u@\h: \w\a\]${debian_chroot:+($debian_chroot)}\[\033[01;32m\]\u@\h\[\033[00m\]:\[\033[01;34m\]\w\[\033[00m\]\$ "' >> /root/.bashrc

WORKDIR /host

## User id definition
# Define two arguments to be called by the build command
ARG USER_ID
ARG GROUP_ID
# Add a user with the data defined in the arguments
# RUN addgroup --gid $GROUP_ID user
#RUN adduser --disabled-password --gecos '' --uid 1000 --gid $GROUP_ID user

USER 1000

# miniconda install
RUN mkdir -p ~/miniconda3
RUN wget https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O ~/miniconda3/miniconda.sh
RUN bash ~/miniconda3/miniconda.sh -b -u -p ~/miniconda3
RUN rm ~/miniconda3/miniconda.sh

# ~ is /home/user
# ~/miniconda3/bin/conda is the conda executable
# Accept terms of service for conda channels
RUN ~/miniconda3/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
RUN ~/miniconda3/bin/conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r
# Create environment
RUN ~/miniconda3/bin/conda create -n custom -y


# Make RUN commands use the new environment:
SHELL ["/home/ubuntu/miniconda3/bin/conda", "run", "--no-capture-output", "-n", "custom", "/bin/sh", "-c"]

RUN conda install python=3.10 ipykernel -y

# Install python dependencies
RUN python -m pip install --no-cache-dir --upgrade pip

RUN pip install --no-cache-dir torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu118
RUN pip install --no-cache-dir torch_xla==2.7.0

# https://docs.jax.dev/en/latest/installation.html#pip-installation-nvidia-gpu-cuda-installed-locally-harder
RUN pip install --no-cache-dir "jax[cuda12-local]"

# Tensorflow install has preference on choosing cudnn version, 
# so it has to be installed last, so that is cudnn takes precedence
RUN pip install --no-cache-dir 'tensorflow[and-cuda]==2.19.0'

# This is after tensorflow install, to ensure compatibility with jax (cudnn>=9.8)
RUN conda env config vars set LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

ARG REQUIREMENTS_FILE

COPY $REQUIREMENTS_FILE /tmp/

RUN pip install --no-cache-dir onnxruntime-gpu~=1.20.1 notebook -r /tmp/$REQUIREMENTS_FILE

# RUN pip install flatbuffers numpy packaging protobuf sympy
# RUN pip install onnxruntime-gpu~=1.20.1

# clean conda cache
RUN conda clean --all -y

# Configure tmux to use the mouse wheel as scroll in the terminal history
RUN touch ~/.tmux.conf
RUN echo 'setw -g mouse on' >> ~/.tmux.conf

RUN echo 'alias python="/home/ubuntu/miniconda3/envs/custom/bin/python"' >> ~/.bashrc
RUN echo 'alias python3="/home/ubuntu/miniconda3/envs/custom/bin/python3"' >> ~/.bashrc
RUN echo 'alias pip="/home/ubuntu/miniconda3/envs/custom/bin/pip"' >> ~/.bashrc

# RUN echo 'export PATH="/home/user/.local/bin:$PATH"' >> ~/.bashrc

# USER root

# RUN apt-get update && apt-get install -y --no-install-recommends \
#     # libjpeg-dev
#     # libjpeg-turbo-dev
#     # fuse3 
#     # kmod

# USER user

# runs bash in conda environment as the entrypoint
ENTRYPOINT ["/home/ubuntu/miniconda3/bin/conda", "run", "--no-capture-output", "-n", "custom"]
