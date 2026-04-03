# Data curation for Gaze estimation

## Introduction

This repository has code to do data curation for gaze estimation.

The code for data curation is integrated in a [Jupyter Notebook](https://jupyter.org/) to simplify the testing of different data curation steps in an interactive way.

## Why use Jupyter Notebook?

In short, the use of a Jupyter Notebook allows to interact programatically with the FiftyOne app in an interactive way.

The Jupyter Notebook uses an underlying Jupyter kernel, which is a process that runs independently and handles the execution of the code. It allows executing any new code on the fly, via executing new cells in a notebook.

FiftyOne in python runs a process that ends when the executed code ends. Thus, once the session is open and a `session.wait()` is called, the program cannot interact with the FiftyOne interface app until the app is closed. But once the app closes, unless there is already more code in the script, the program will just end. Thus, more code cannot be added after a session has been open without restarting the whole program. 

Jupyter Notebooks allow to start the app, and interact with the FiftyOne app in a cell by cell basis. New cells can be added or removed, and cells can be edited, and can be executed in any order needed (although a sequenced execution is recommended). This code can be used to update the visualization in the FiftyOne app, and the visual app can also be used at any point of the execution of the notebook after it is initiated. They also allow creating interactive plots with which view data and make selections that interact with the FiftyOne visual app.

<!-- ## Prepare the main Python environment (torch and onnxruntime with CUDA enabled)

* Create and activate a Conda environment with Python 3.10 (can be 3.9, or also 3.11 if not using Tensorflow=2.10.*, but 3.12 gives problems), like this:

    ```bash
    conda create -n ge_data_curation python=3.10 -y
    conda activate ge_data_curation
    ```

* Install the following dependencies from Conda, like this:

    *Note: `ipykernel` is the library required for running the Jupyter Notebook, and the installation through Conda is preferred, which is why it is included in the `conda install` commands.*

    * If CUDA is available:

        *Note: the CUDA driver version installed in your system must allow the version of CUDA in the command. The command allows the following versions, as of writing this README: 11.8, 12.1, 12.4.*

        ```bash
        conda install ipykernel pytorch=2.5.1 torchvision torchaudio pytorch-cuda=12.1 -c pytorch -c nvidia -y
        ```

    * Otherwise, for CPU:

        ```bash
        conda install ipykernel pytorch=2.5.1 torchvision torchaudio cpuonly -c pytorch -y
        ```

* Install the rest of dependencies from Pip, like this:

    ```bash
    pip install -r requirements_torch2.5.1_cuda.txt
    ```

* Set environment variable for FiftyOne working cache/database:

    * Run the following command with the absolute path to the repository folder. In Linux **Bash** or **Powershell** it would be this way, assuming the terminal is at the working directory **AND** the environment is activated in the terminal:
    
    ```bash
    conda env config vars set FIFTYONE_DATABASE_DIR="$PWD/fiftyonedb"
    ```

    * Reactivate the environment for the change to take effect:

    ```bash
    conda deactivate
    ```

    ```bash
    conda activate ge_data_curation
    ``` -->

## Prepare the Python environment for training (Tensorflow 2.10.* with GPU):

*Note: the guide for this enviroment is focused on a Linux install. In Windows, Tensorflow=2.10.\* must be configured to work with CUDA. If the steps that follow do not enable CUDA, try ensuring that CUDA and cuDNN libraries are installed and in the PATH variable as in [this guide](https://github.com/HomarJr/tensorflow-2.10-and-cuda-setup?tab=readme-ov-file#cuda-and-cudnn-setup).*

* Create and activate a Conda environment with Python 3.10 (can also be 3.9, but not 3.11 or higher, because of Tensorflow=2.10.*), as follows:

    ```bash
    conda create -n ge_data_curation python=3.10 -y
    conda activate ge_data_curation
    ```

* Install the following dependencies from Conda, like this:

    *Note: `ipykernel` is the library required for running the Jupyter Notebook, and the installation through Conda is preferred, which is why it is included in the `conda install` commands.*

    <!-- * First, install torch for CPU:

        ```bash
        conda install ipykernel pytorch=2.5.1 torchvision torchaudio cpuonly -c pytorch -y
        ``` -->

    * if CUDA is available:
        <!--possible alternative: `conda install cudatoolkit=11.2 cudnn=8.1.0 -c conda-forge -y`, and then install tensorflow from pip, and configure environment variables correctly-->

        <!-- conda install tensorflow-gpu=2.10.0 onnxruntime=*=*cuda* -c conda-forge -y -->
        <!-- conda install tensorflow-gpu=2.10.0 onnxruntime[build=*cuda*] -c conda-forge -y -->
        ```bash
        # No torchaudio since it is not required and gives dependency issues for the conda dependency solver
        conda install ipykernel pytorch-gpu torchvision tensorflow-gpu=2.10.0 onnxruntime=*=*cuda* tf2onnx nvidia/label/cuda-11.8.0::cuda-nvcc -c conda-forge -y
        ```

        * In Linux, if the above command gives a CUDA version error, try the following command:

            ```bash
            CONDA_OVERRIDE_CUDA="11.8" conda install ipykernel pytorch-gpu torchvision tensorflow-gpu=2.10.0 onnxruntime=*=*cuda* tf2onnx nvidia/label/cuda-11.8.0::cuda-nvcc -c conda-forge -y
            ```

        <!-- ```bash
        conda install tensorflow-gpu=2.10.0 -c conda-forge -y
        ``` -->

    * Otherwise, for CPU-only:

        <!-- conda install tensorflow-cpu=2.10.0 -c conda-forge -y -->
        ```bash
        conda install ipykernel pytorch-cpu torchvision tensorflow-cpu=2.10.0 onnxruntime=*=*cpu* tf2onnx -c conda-forge -y
        ```

* Install the rest of dependencies from Pip, like this:

    ```bash
    pip install -r requirements.txt
    ```

* Set environment variable for FiftyOne working cache/database:

    * Run the following command with the absolute path to the repository folder. In Linux **Bash** or **Powershell** it would be this way, assuming the terminal is at the working directory **AND** the environment is activated in the terminal:
    
    ```bash
    conda env config vars set FIFTYONE_DATABASE_DIR="$PWD/fiftyonedb"
    ```

    * Reactivate the environment for the change to take effect:

    ```bash
    conda deactivate
    ```

    ```bash
    conda activate ge_data_curation
    ```

* If the following error appears when performing DVC opperations:

```
ERROR: unexpected error - no such column: "size" - should this be a string literal in single-quotes?
```

Use the solution in this comment by nobutoba:
[dvc add no longer working
#10692](https://github.com/iterative/dvc/issues/10692#issuecomment-2674679552)

```bash
conda install -c conda-forge libsqlite=3.48.0 -y
```


## Alternatively, set up Docker Image

These steps are to be performed in Linux (or a WSL2 configured with Docker in Windows).

* If docker is not set up, you need to install docker ([guide](https://docs.docker.com/engine/install/), click on the appropriate platform).

* If not done, install the NVIDIA Container Toolkit ([guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), skip the experimental packages step) to enable GPU access to the container.

* If not done, add your user to the docker group ([guide](https://docs.docker.com/engine/install/linux-postinstall/#manage-docker-as-a-non-root-user)) to allow running commands as user.

* Ensure that the docker daemon is running:

    ```bash
    docker
    ```

    * If the daemon is not connected, use the following command:

        ```bash
        sudo systemctl start docker
        ```

        Then recheck that the daemon is running. If encountering more problems, check this [guide](https://docs.docker.com/engine/daemon/start/).

* Set the working directory to the one with the Dockerfile:

    ```bash
    cd docker_files/main_tf2.10_cuda
    ```

* Now run the [build.sh](docker_files/main_tf2.10_cuda/build.sh) script (as a user in the docker group):

    ```bash
    sh build.sh
    ```

* Then run the [run.sh](docker_files/main_tf2.10_cuda/run.sh) script (as a user in the docker group) to start the docker container from the previous image:

    ```bash
    sh run.sh
    ```

    This with start a terminal with a bash shell. While that terminal is open, the docker container will keep running, and exiting the terminal will close the docker container.

* Now to connect VSCode to the container, you ensure you have the [Remote Development](https://marketplace.visualstudio.com/items?itemName=ms-vscode-remote.vscode-remote-extensionpack) extension pack by Microsoft (and optionally the [Docker](https://marketplace.visualstudio.com/items?itemName=ms-azuretools.vscode-docker) extension by Microsoft).

    * If using the Remote Development extension, on the top drop-down menu, select Development Containers, then select the corresponding container via hovering with the mouse and selecting the option with the buttons that appear, or with right click. You can attach to the current window (you must have the container shell running on a different terminal in this case) or to another window.

    * If using the Docker extension, find the container, and attach to it using right click. This will attach it to a new window.

## Setup the repository

* Edit the [config.yaml](config.yaml), if needed create it from the [config_template.yaml](config_template.yaml).

* Correctly activate git lfs:

    * Ensure git lfs is installed:

        ```bash
        git lfs install
        ```

    * Ensure git lfs files are downloaded:

        ```bash
        git lfs pull
        ```

* Ensure dvc files are pulled:

    ```bash
    dvc pull
    ```

* Once the dataset_jsons are pulled, they need to be loaded into fiftyone, using [fiftyone_scripts/load_dataset_from_fiftyonedataset_folder_annotations_reldir.py](fiftyone_scripts/load_dataset_from_fiftyonedataset_folder_annotations_reldir.py). The file paths are completed using the `dataset_dir` parameter inside [config.yaml](config.yaml).

* Then, if not already done, the composite images need to be generated, using [`fiftyone_scripts/duplicate_dataset_for_full_images.py`](fiftyone_scripts/create_composite_visualization_images.py). Please check that the samples use the correct dataset folder in `config.yaml`.

* The samples need to be checked.

    * If not working, or not having the same dataset image files, the FiftyOne Dataset can be created again using [fiftyone_scripts/create_fiftyone_dataset.py](fiftyone_scripts/create_fiftyone_dataset.py).

## Setup and run the Jupyter notebook for data curation

* Set the Notebook's working directory, like this:

    * Open VSCode's settings (bottom left gear icon and then settings or configuration in the submenu, or search 'settings' in the command search bar, or press Ctrl+,)

        ![screenshot](readme_images/settings_button.png)

    * Write on the search bar:
        ```
        jupyter.runStartupCommands 
        ```
    * Press the blue "Edit in settings.json" button at the bottom of the "Jupyter: Run Startup Commands" setting.

        ![screenshot](readme_images/run_startup_commands_setting.png)

    * The line for editing the `jupyter.runStartupCommands` field should appear. Change the command to look like this (which means adding the command to the array of commands):

        ```json
        "jupyter.runStartupCommands": ["%cd \"${workspaceFolder}\""],
        ```

    * Save the changes to the file.

* The configuration file [`config.yaml`](config.yaml) must be verified before execution. It has the following fields:

    * `dataset_dir`: the path where the dataset images and annotations can be found.

    * `dataset_name`: the name the dataset will have (cannot have the same name as another dataset already created or persistent in FiftyOne).

    * `fiftyone_dataset_dir`: the path where the saved FiftyOne dataset JSON files can be found.

* Open the [`data_curation.ipynb`](data_curation.ipynb) Jupyter notebook in VSCode and select as its kernel (on the top right side of the VSCode window, see image below) the previously created Conda environment.

    ![screenshot](readme_images/select_kernel.png)

## Troubleshooting the Jupyter Notebook and FiftyOne

Please, before trying anything else, **restart the kernel**. Also ensure you are **not** using Python 3.12. Please use Python 3.10 or 3.9, or 3.11 if not using Tensorflow=2.10.*.

- **The FiftyOne visual app sometimes does not update correctly.**

    When executing a command, there are times when the visualization may not update correctly. When in doubt, reload the internet browser page where it is open.

- **I cannot see the embeddings visualization in the app.**
    
    A new tab must be open INSIDE the FiftyOne view, of the type 'Embeddings'. Then, a box to select a brain key will appear. If it does not appear, reload the internet browser page.

- **How do I color the embeddings visualization?**

    There is a box 'Color by'. This box allows coloring the visualization after different tags or labels, with either discrete or continuous values.

- **The notebook does not respond or stops working.**

    Reload the VSCode window. This will reset the kernel, but running the cells in the *Setup* chapter will reload the FiftyOne session and the dataset. After that, the cells can be resumed where they were left (this is an advantage of setting the FiftyOne dataset as *persistent*).

- **Error: NoSuchProcess.**

    An error of the form: `NoSuchProcess: process no longer exists (pid=XXXX)`.

    You are likely missing the C++ libraries MongoDB requires. Downloading and installing the Microsoft Visual C++ Redistributable from this [page](https://support.microsoft.com/es-es/topic/the-latest-supported-visual-c-downloads-2647da03-1eea-4433-9aff-95f26a218cc0) should resolve the issue. Specifically, you will want to download the `vc_redist.x64.exe` redistributable.

- **Other errors...**

    Please check the official [FiftyOne Troubleshooting website](https://docs.voxel51.com/getting_started/troubleshooting.html).

## DVC setup with Box.com

* In Windows — Box.com official app mount

    * Install the Box Drive app from the [official website](https://www.box.com/es-419/resources/downloads). Or alternatively, using the winget package manager (included in modern versions of Windows):

        ```pwsh
        winget install --exact Box.Box
        ```

    * Find and note the path to use as the local DVC remote folder. Should be `Box\pathtomyfolder`.

* In Linux — Rclone mount

    * Install rclone as explained in the [official website](https://rclone.org/install/).

    * If not done, configure rclone box.com remote, as in the guide: [Box.com for rclone](https://rclone.org/box/). In short, run the following command and follow the explained steps:

        ```bash
        rclone config
        ```

    * Once the remote is set, mount the remote (uses a FUSE mount). Ideally do it inside a tmux. Edit the [rclone_mount.sh](rclone_mount.sh) bash script, and then run it:

        ```bash
        # Do not close this terminal, else drive will unmount
        bash rclone_mount.sh
        ```

        * IF ERROR that the command is rerun and the device appears as still mounted, use:

            ```bash
            # if it does not work, use: fusermount3 -u /path/to/local/mount
            fusermount -u /path/to/local/mount
            ```

        * If other problems, check: [VFS cache mode limitations](https://rclone.org/commands/rclone_mount/#limitations)

* Then set mounted folder as DVC local remote

    * Ensure DVC is initialized. Inside repo folder:

        ```bash
        dvc init
        ```

    * Then, also inside repo folder, with the correct remote path (here the default is used):

        ```bash
        dvc remote add --local --default dvc_remote ~/mnt_rclone_box_dvc_remote
        ```

## Instalar plugin Dashboard para FiftyOne

This plugins allows creating more graphs such as Pie Charts. For further installation details check [the plugin website](https://github.com/voxel51/fiftyone-plugins/tree/main/plugins/dashboard). To install, run the following command in the environment:

```bash
fiftyone plugins download https://github.com/voxel51/fiftyone-plugins --plugin-names @voxel51/dashboard
```

## For pipeline

First, run [fiftyone_scripts/save_dataset_labels_as_fiftyonedataset.py](fiftyone_scripts/save_dataset_labels_as_fiftyonedataset.py).

Then, **DELETE** the tfrecords folder if there is any.

Then run the pipeline with:

```bash
dvc exp run
```

To set it verbose, add the `-v` flag.

To force running without cache, add the `--force` tag. This is useful to ensure that the experiment is rerun entirely:

```bash
dvc exp run --force
```

Existe la alternative `dvc repro dvc.yaml` o `dvc repro --force dvc.yaml`, pero no ejecuta el experimento de la misma manera. Estos comando son útiles cuando el `dvc exp run` da problemas.

Cuando se comprueba que está todo bien, hay que hacer el push al remoto:

```bash
dvc push
```

* Para el test, se está utilizando el script [train_model/evaluate_model_test.py](train_model/evaluate_model_test.py). Hay que indicar en [params.yaml](params.yaml) el path del modelo al cual se le hará el test.

## Para DVC

* Recordar hacer `dvc pull` en setup.

* commit a todo antes de experimento
* Se puede intentar que dvc te commitee los archivos que crea/modifica. Mirar que core.autostage = True en el archivo [.dvc/config](.dvc/config) para facilitar mucho la gestión. Si no lo está, usar el siguiente comando:

    ```bash
    dvc config core.autostage true
    ```

    Pero a pesar de poner esto, parece que no añade automáticamente los .gitignore nuevos o editados que genera en la pipeline. Así que hay que añadirlos a mano. Ni el dvc.lock ni el dvc.yaml. Ni los .dvc cuando actualizas un archivo de salida.

    De hecho no parece que el ajuste cambie nada, al menos si ya tienes otra config local. No he probado a usarlo en la config local.

* exp run más callbacks que repro

WARNING:dvclive:Ignoring `save_dvc_exp` because `dvc repro` is running.
Use `dvc exp run` to save experiment.

* Tras un experimento, es importante

* Para crear un experimento, directamente crearlo. Y lo que pongas en outputs y dependencias no lo añadas al tracking de DVC. Directamente añádelo al dvc.yaml. Lo que está ahí es lo que DVC va a mirar. Igual las inputs sí? Cuidado porque si lo haces puede generar conflictos desagradables.

* Usando rclone puede tardar un rato en empezar en alguna de las fases del push. Unos minutos, es normal. Si no se corta por algún error, luego empieza a moverse la barra de progreso.

* para ver los archivos trackeados por dvc en bonito:
    ``` bash
    dvc list --tree --dvc-only .
    ```

* Para comprobar si el remoto está sincronizado con la caché local:
```bash
dvc status --remote dvc_remote
```

* Evitar guardar cambios durante el experimento, porque DVC pone el repositorio entero en un estado especial, y puede ser que haya fallos por eso. Es posible que no dé problemas, pero de seguro, NO HACER NINGÚN COMMIT MIENTRAS UN EXPERIMENTO SE ESTÁ EJECUTANDO! Eso generará un commit detached donde no toca, porque es donde dvc está ejecutando el experimento.

* Clear cache??
[dvc gc web reference](https://dvc.org/doc/command-reference/gc).

Only remove unused cache files (garbage collect) in workspace local:

```bash
dvc gc --workspace
```

Additionally, in workspace in local and in cloud:

```bash
dvc gc --workspace --cloud
```

* Si has tenido que reiniciar dvc, o da problemas para los datos de los experimentos, primero un `svc pull` y luego `dvc exp run` debería correr el último desde la caché y solucionar los problemas.

* Si tras un experimento no commiteas en el repo de DVC la carpeta dvclive y no commiteas el nuevo `dvclive.dvc` que se genera, justo después de realizar el experimento, los datos y las gráficas se pierden. Hay que tener cuidado.

* Puedes volver a un commit anterior, pero debes hacer `dvc pull` tras cambiar para que se actualice DVC. También asegúrate de haber commiteado lo que estás haciendo y haber hecho `dvc push`.


## <ins>*TBD:*</ins> Curating dataset, and training and validating gaze estimation models with the curated data

A data curation process is described. Incorrect images are filtered out of the dataset, leading to new dataset revisions. A new model is trained and evaluated for each new revision.

* Data curation steps:

    * To do the first filter, a text similarity search based on the [CLIP](https://github.com/openai/CLIP) model was used. The input prompt for the search was `eye`, but the search aimed to find the least similar images to the prompt. This filtered the images that were less similar to an eye, in other words, detection errors. An extra step of performing a similarity search was done, search images similar to one of the images found by CLIP, but using the inference model. This resulted in even more bad images than CLIP detected on its search. The total number of images found was low, so the images where manually selected in this case. Finally 103 samples where removed (from an initial total of 55,598 samples). The resulting dataset was named `DV1.1`. An subsample of the removed images is shown below.

        ![subsample](readme_images/image.png)

    * A filter based on the embeddings visualization was tried, but in this case the visualizations of both the CLIP model and the inference model did not provide relevant information on bad samples beyond what the similarity searches found, regarding the samples that did not represent eyes.

    * So, for the second filter... <!-- TODO terminar MAE filter -->
    MAE filter. MAE conservamos <10° Se quitan 4863 samples. Este será el primer tfrecord.
    * Filtro de uniqueness, representativeness o duplicados??

        **OUTDATED**: For the second filter, the embeddings visualization of the CLIP model was used. Most of the samples removed in the first step were found on a region at a side of the visualization. That side was analyzed, by selecting different regions (clusters) and evaluating them by showing the most unique samples (or, alternatively, the most representative ones). This way, 630 more samples were removed from `DV1.1`. The resulting dataset was named `DV1.2`.

* Train and validation steps:

    * For this project, a new script was created, [`custom_train.py`](pytorch_mpiigaze/custom_train.py). It was modified from the original [`train.py`](pytorch_mpiigaze/train.py) script from the *pytorch_mpiigaze* repository to allow training from images on disk.

    * A model for each different curation stage was trained: one for the full dataset, one for `DV1.1`, and one for `DV1.2`.

    * The models were trained with all the data in their dataset version **except** for user `p00`. The validation used in all cases the `p00` of the `DV1.2` version of the dataset, so that the evaluation is always done against a cleaner dataset.

* Results:

    * *Insert table here*


Falta:

* Uniformidad/Densidad en yaw-pitch. (cuidado con oversmoothing, puede que esté pasando con scipy gaussian_kde con datos multimodales)

* También el tema de los errores en esas zonas y tal. El complemento a mean accuracy (el MAE global y por zonas). Echar un vistazo a las traspas de fairness. Hay una métrica que es min-max.

* Mal etiquetado. (Filtro de MAE?)

* Duplicados?

* Nuevos steps para instalar el nuevo entorno:
``` bash
conda create -n ge_data_curation python=3.10

conda install cuda -c nvidia/label/cuda-11.8.0 -y

pip install torch==2.3.1 torchvision==0.18.1 torchaudio==2.3.1 nvidia-cudnn-cu11~=8.7.0 'numpy<2' --index-url https://download.pytorch.org/whl/cu118

pip install tensorflow[and-cuda]==2.14.0 'numpy<2'

pip install nvidia-nccl-cu11==2.20.5

pip install tensorflow==2.14.0 'numpy<2' -r requirements.txt

conda env config vars set LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

# Si hay problema con dvc exp push
conda env config vars set GIT_SSH_COMMAND="ssh"
```
