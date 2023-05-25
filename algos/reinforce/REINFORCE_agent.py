#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sys
import torch
import numpy as np
import time
from torch import nn
from torch.distributions import Categorical

from .REINFORCE_const import *

# Ref: https://github.com/geekyutao/PyTorch-REINFORCE/blob/master/REINFORCE.py

class PolicyNet(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(PolicyNet, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 32),
            nn.Tanh(),
            nn.Linear(32, action_dim),
            nn.Softmax(dim=-1)			# For discrete actions, we use softmax policy
        )

    def forward(self, state):
        action_probs = self.network(state)
        dist = Categorical(action_probs)
        action = dist.sample()
        action_logprob = dist.log_prob(action)

        return action, action_logprob

class REINFORCE:
    def __init__(self, state_dim, action_dim, model_path):
        self.lr = LR
        self.betas = BETAS
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model_path = model_path
        
        self.device = "cpu"

        self.policy = PolicyNet(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=LR, betas=self.betas)

        if model_path:
            self.policy.load_state_dict(torch.load(model_path))
            print(f"--- model loaded from {model_path}")
    
    def select_action(self, state, storage, is_train):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        action, action_logprobs = self.policy.forward(state)
        if is_train:
            storage.logprobs.append(action_logprobs)
            storage.states.append(state)
            storage.actions.append(action)
        return action.item()

    def update(self, storage, state, losses, timestamp):
        storage.compute_returns(0, GAMMA)

        ## UPDATE ##
        logprobs = torch.tensor(storage.logprobs).to(self.device)
        returns = torch.tensor(storage.returns).to(self.device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-5)

        self.optimizer.zero_grad()
        mean_loss = 0
        for i in range(len(returns)):
            reward = returns[i]
            loss = -logprobs[i] * reward
            mean_loss += loss
        mean_loss = mean_loss / len(returns)
        mean_loss.requires_grad_(True)
        mean_loss.backward()
        self.optimizer.step()
        ## UPDATE_END ##

        storage.clear_storage()
        print(f"--------------------\n"
            f"Network updated: loss: {mean_loss}\n"
            f"--------------------\n")
        sys.stdout.flush()

        losses.append([timestamp, mean_loss.item()])

        return


    def save_model(self, data_path):
        torch.save(self.policy.state_dict(), '{}REINFORCE_{}.pth'.format(data_path, time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())))
    