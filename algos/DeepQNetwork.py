# Code from https://github.com/hemilpanchiwala/Hindsight-Experience-Replay/blob/main/DeepQNetwork.py

import torch
from torch import nn


class DeepQNetwork(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(DeepQNetwork, self).__init__()

        # Same network structure as ActorCritic
        # But only remove softmax at the end to use epsilon greedy later

        # base
        # self.network = nn.Sequential(
        #     nn.Linear(state_dim, 64),
        #     nn.Tanh(),
        #     nn.Linear(64, 32),
        #     nn.Tanh(),
        #     nn.Linear(32, action_dim)
        # )

        # deep
        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, action_dim)
        )

    def forward(self, state):
        actions = self.network(state)

        return actions
