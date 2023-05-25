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
from .ExperienceReplayMemory import ExperienceReplayMemory

class DQN:
    def __init__(self, state_dim, action_dim, model_path):
        self.lr = LR
        self.betas = BETAS
        self.epsilon = EPSILON
        self.batch_size = BATCH_SIZE
        self.replace_network_count = REPLACE_NETWORK_COUNT

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.model_path = model_path

        self.device = "cpu"

        self.q_eval = DeepQNetwork(state_dim, action_dim).to(self.device)
        self.optimizer = torch.optim.Adam(self.q_eval.parameters(), lr=LR, betas=self.betas)
        self.loss = nn.MSELoss()

        self.learn_steps_count = 0

        if model_path:
            self.q_eval.load_state_dict(torch.load(model_path))
            print(f"--- model loaded from {model_path}")

        self.q_next = DeepQNetwork(state_dim, action_dim).to(self.device)
        self.q_next.load_state_dict(self.q_eval.state_dict())

        self.experience_replay_memory = ExperienceReplayMemory(MEMORY_SIZE, state_dim)

    def store_experience(self, storage, idx):
        self.experience_replay_memory.add_experience(state=storage.states[idx], action=storage.actions[idx],
                                                    reward=storage.rewards[idx], next_state=storage.states[idx + 1])

    def select_action(self, state, storage, is_train):
        if np.random.random() > self.epsilon or not is_train:
            state = torch.FloatTensor(state.reshape(1, -1)).to(self.device)
            actions = self.q_eval.forward(state)
            action = torch.argmax(actions).item()
        else:
            action = np.random.choice(self.action_dim)
        
        if is_train:
            storage.states.append(state)
            storage.actions.append(action)
        
        return action

    def replace_target_network(self):
        if self.learn_steps_count % self.replace_network_count == 0:
            self.q_next.load_state_dict(self.q_eval.state_dict())

    def get_sample_experience(self):
        state, action, reward, next_state = self.experience_replay_memory.get_random_experience(self.batch_size)
        
        t_state = torch.tensor(state).to(self.device)
        t_action = torch.tensor(action).to(self.device)
        t_reward = torch.tensor(reward).to(self.device)
        t_next_state = torch.tensor(next_state).to(self.device)

        return t_state, t_action, t_reward, t_next_state

    def decrement_epsilon(self):
        self.epsilon = self.epsilon - DEC_EPSILON if self.epsilon > MIN_EPSILON else MIN_EPSILON

    def update(self, losses, timestamp, end_of_episode):
        if self.experience_replay_memory.counter < self.batch_size:
            return

        self.optimizer.zero_grad()
        self.replace_target_network()

        state, action, reward, next_state = self.get_sample_experience()
        batches = np.arange(self.batch_size)

        q_pred = self.q_eval.forward(state)[batches, action]
        q_next = self.q_next.forward(next_state).max(dim=1)[0]

        q_target = reward + GAMMA * q_next

        loss = self.loss(q_target, q_pred).to(self.device)
        loss.backward()

        self.optimizer.step()
        self.decrement_epsilon()
        self.learn_steps_count += 1

        if end_of_episode:
            print(f"--------------------\n"
                f"Network updated: loss: {loss}\n"
                f"*Updates network every observation but prints loss only every UPDATE_INTERVAL\n"
                f"--------------------\n")
            sys.stdout.flush()
            losses.append([timestamp, loss.item()])

        return

    def save_model(self, data_path):
        torch.save(self.q_eval.state_dict(), '{}dqn_{}.pth'.format(data_path, time.strftime("%Y_%m_%d_%H_%M_%S", time.localtime())))

    def print_const(self, fp):
        fp.write("\nAlgorithm hyperparameter: ")
        fp.write(f"\nMEMORY_SIZE: {MEMORY_SIZE}")
        fp.write(f"\nBATCH_SIZE: {BATCH_SIZE}")
        fp.write(f"\nEPSILON: {EPSILON}")
        fp.write(f"\nDEC_EPSILON: {DEC_EPSILON}")
        fp.write(f"\nMIN_EPSILON: {MIN_EPSILON}")
        fp.write(f"\nREPLACE_NETWORK_COUNT: {REPLACE_NETWORK_COUNT}")
        fp.write(f"\nLR: {LR}")