# RL-based Congestion Control (RLCC-ADV)

An extended version of [RLCC](https://github.com/SangwooRyu/rlcc)
for reinforcement learning-based congestion control in video conferencing.

## Key Changes

- Support for multiple RL algorithms: PPO, A2C, REINFORCE, DQN, and DQN-HER.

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

## How to Run

### Training

```bash
python server.py --isTrain --algo PPO
```

### Evaluation

```bash
python server.py --algo PPO --modelPath MODEL_PATH
```

Available algorithms: `PPO`, `A2C`, `REINFORCE`, `DQN`, `DQN-HER`.

## Related Repositories

- [RLCC](https://github.com/SangwooRyu/rlcc)
- [RLCC-NOMS](https://github.com/SangwooRyu/rlcc-noms)
