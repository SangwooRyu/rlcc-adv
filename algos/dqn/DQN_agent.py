#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Ref from https://github.com/hemilpanchiwala/Hindsight-Experience-Replay/blob/main/dqn_without_her/DQNAgent.py

import sys
import torch
import numpy as np
import time
from torch import nn

from ..DeepQNetwork import DeepQNetwork
from .DQN_const import *

class DQN:
    def __init__(self, state_dim, action_dim, model_path):
        self.lr = LR
        self.epsilon = EPSILON
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model_path = model_path

        self.device = "cpu"

        self.q_eval = DeepQNetwork(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.q_eval.parameters(), lr=LR, betas=self.betas)
        self.loss = nn.MSELoss()

        if model_path:
            self.q_eval.load_state_dict(torch.load(model_path))
            print(f"--- model loaded from {model_path}")

        self.q_next = DeepQNetwork(state_dim, action_dim).to(self.device)
        self.q_next.load_state_dict(self.q_eval.state_dict())

    def select_action(self, state, storage, is_train):
        if np.random.random() > self.epsilon:
            state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
            actions = self.q_eval.forward(state)
            action = torch.argmax(actions).item()
        else:
            action = np.random.choice(self.action_dim)
        
        if is_train:
            storage.states.append(state)
            storage.actions.append(action)
        
        return action

    def replace_target_network(self, storage):
        if storage.update_count % self.replace_network_count == 0:
            self.q_next.load_state_dict(self.q_eval.state_dict())

    def get_sample_experience(self, storage):
        state, action, reward, next_state = storage.get_random_experience()
        
        t_state = state
        t_action = torch.tensor(action).to(self.device)
        t_reward = torch.tensor(reward).to(self.device)
        t_next_state = next_state

        return t_state, t_action, t_reward, t_next_state

    def decrement_epsilon(self):
        self.epsilon = self.epsilon - DEC_EPSILON if self.epsilon > MIN_EPSILON else MIN_EPSILON

    def update(self, storage, state, losses, timestamp):
        self.optimizer.zero_grad()
        self.replace_target_network(storage)

        state, action, reward, next_state = self.get_sample_experience()

        q_pred = self.q_eval.forward(state)
        q_next = self.q_next.forward(next_state)

        print(q_pred, q_next)
        # q_next[done] = 0.0
        q_target = reward + GAMMA * q_next

        loss = self.loss(q_target, q_pred).to(self.device)
        loss.backward()

        self.optimizer.step()
        self.decrement_epsilon()
        storage.update_count += 1

        # storage.clear_storage()
        print(f"--------------------\n"
            f"Network updated: loss: {loss}\n"
            f"--------------------\n")
        sys.stdout.flush()

        losses.append([timestamp, loss.item()])

        return

    def save_model(self, data_path):
        torch.save(self.q_eval.state_dict(), '{}ppo_{}.pth'.format(data_path, time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())))