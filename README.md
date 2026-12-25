# VLA-playground

## Running the container with GPU support

To run the Docker image with GPU access enabled, use:

```bash
docker run --gpus all -it myimage
```

## To get the pytorch in the docker

To get the pytorch in the docker, build the pytorch docker
```bash
sudo docker build -f pytorch_dockerfile -t pytorch-build .
```

Then extract wheel

```bash
docker create --name tmp pytorch-build
sudo docker cp tmp:/output ./
docker rm tmp
```

Expect something like torch-2.2.0-cp310-cp310-linux_aarch64.whl

To install in system, just use pip

```bash
pip3 install torch-2.2.0-cp310-cp310-linux_aarch64.whl
```

## Points to remember

These are points to remember especially around the environment variables
disable NCCL + MKLDNN (Set them to 0)
Cuda versioin for jetson orin = 8.7


## Setup for torch and torchvision

To setup torch and torchvision on nvidia jetson orin, the steps followed are slightly different. These
libraries arent availiable in the standart apt or pip package management since jetpack has a different
setup. This project runs with jetpack 6, with cuda 12.6. The following are the links for the wheel packages

Torch(2.8.0) : https://pypi.jetson-ai-lab.io/jp6/cu126/torch/2.8.0 <br />
TorchVision(0.23.0): https://pypi.jetson-ai-lab.io/jp6/cu126/torchvision/0.23.0 <br />

## Training the VLA model

`vlaTrain.py` trains `SimpleVLA` (ResNet18 + DistilBERT) to match images with captions on 1000 Flickr8k
images. The first run downloads about 400 MB of data plus the pretrained weights.

Install torch on the Jetson (JetPack 6, Python 3.10):

```bash
pip3 install torch==2.8.0 torchvision==0.23.0 --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
```

Or on an x86 machine with an NVIDIA GPU, inside a virtual environment:

```bash
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
```

Then on either one:

```bash
pip3 install transformers==5.20.2 datasets==5.2.0 pillow==12.3.0 numpy==2.2.6 av==17.1.0 opencv-python-headless==5.1.0.95
```

```bash
python3 vlaTrain.py
```

To train the action head instead, which predicts a robot action from an image and an instruction:

```bash
python3 vlaActionTrain.py
```

This one uses 16 files of LIBERO-Goal (about 1.6 GB to download, and roughly twice that on disk). The loss
is in normalized units: always predicting the average action scores about 1.0, lower is better.
It also scores the start of each held-out episode with the right and with a wrong instruction. The bigger
the difference, the more the model follows the instruction.

All the training scripts print the device they use. If that says `cpu` on the Jetson, the wrong torch wheel is installed. If
memory runs out, lower `batch_size` in the script.

## Training for an SO-101 arm

`so101Train.py` trains `ArmVLA` on demonstrations recorded with LeRobot, using one static camera. It takes
the image, the instruction and the joint positions, and predicts the next second of joint targets.

```bash
python3 so101Train.py
```

By default it uses `youliangtan/so101-table-cleanup` (about 300 MB to download, plus 1.2 GB of decoded
images in `data/`). For your own recordings, change `repo` and `camera` at the top of the script; `repo`
can be a local folder. The trained model is saved to `so101_vla.pt`.

How to read the output:

- **Held-out error** should be well below the "holds still" error, or the model has learned nothing useful.
- **With a wrong instruction** should be clearly higher than the held-out error. If they match, the model is
  ignoring the instruction.

When recording, mix the tasks: keep all the objects on the table, move everything between episodes, and
switch task every episode. If each task is recorded in one go, the scene gives the task away and the model
never needs to read the instruction.

## Highlighting objects in a camera stream

Type what to look for on a web page and it gets boxed in the live stream. This uses Grounding DINO, a
pretrained detector that reads the text with BERT. It isn't one of the models trained here.

List the cameras, then start it with the number of the one to use:

```bash
python3 highlight.py
```

```bash
python3 highlight.py --camera 2
```

Then open http://localhost:8000. The first run downloads about 700 MB.

- Separate several things with commas: `scissors, tape`.
- Plain object names work best. Colors are unreliable: `red marker` may box a blue pen too.
- Too slow? Use `--size 360`. Missing small things? Use `--size 800`.
- To open the page from another computer, add `--host 0.0.0.0`. Anyone on that network can then watch.
