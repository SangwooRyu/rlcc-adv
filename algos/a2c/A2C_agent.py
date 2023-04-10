#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import torch
import numpy as np
import time
from torch import nn

from ..ActorCritic import ActorCritic
from .A2C_const import *

class A2C:
    def __init__(self, state_dim, action_dim, model_path):
        self.lr = LR
        self.betas = BETAS
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model_path = model_path
        
        self.device = "cpu"

        self.policy = ActorCritic(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.policy.parameters(), lr=LR, betas=self.betas)

        if model_path:
            self.policy.load_state_dict(torch.load(model_path))
            print(f"--- model loaded from {model_path}")
    
    def select_action(self, state, storage, is_train):
        state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
        action, action_logprobs, value = self.policy.forward(state)
        if is_train:
            storage.logprobs.append(action_logprobs)
            storage.values.append(value)
            storage.states.append(state)
            storage.actions.append(action)
        return action.item()

    def get_value(self, state):
        return self.policy.critic(state)

    def update(self, storage):
        states = torch.squeeze(torch.stack(storage.states).to(self.device), 1).detach()
        actions = torch.squeeze(torch.stack(storage.actions).to(self.device), 1).detach()
        returns = torch.tensor(storage.returns).to(self.device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-5)

        logprobs, state_values, dist_entropy = self.policy.evaluate(states, actions)
        advantages = returns - state_values.detach()
        value_loss = advantages.pow(2).mean()
        policy_loss = -(advantages * logprobs).mean()
        loss = policy_loss + value_loss
        print(policy_loss, value_loss, loss)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return policy_loss.detach(), value_loss.detach() 
        

    def save_model(self, data_path):
        torch.save(self.policy.state_dict(), '{}a2c_{}.pth'.format(data_path, time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())))
    