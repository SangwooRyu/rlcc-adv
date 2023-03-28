# rlcc-adv
Advanced version of rlcc

## How to set up Anaconda environment
- Using environment.yml file

```shell
conda env create -f environment.yml
conda activate rlcc
```

- Manual install

```shell
conda create -n rlcc python=3.9
conda activate rlcc
conda install pytorch torchvision torchaudio cpuonly -c pytorch
conda install -c anaconda flask
conda install -c conda-forge flask-restx
conda install -c anaconda flask-cors
conda install -c conda-forge matplotlib
```