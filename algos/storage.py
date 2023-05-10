#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import torch


class Storage:
    def __init__(self):
        self.actions = []
        self.values = []
        self.states = []
        self.logprobs = []
        self.rewards = []
        self.returns = []

        self.update_count = 0

    def compute_returns(self, next_value, gamma):
        # compute returns for advantages
        returns = np.zeros(len(self.rewards)+1)
        returns[-1] = next_value
        for i in reversed(range(len(self.rewards))):
            returns[i] = returns[i+1] * gamma  + self.rewards[i]
            self.returns.append(torch.tensor([returns[i]]))
        self.returns.reverse()

    def get_random_experience(self):
        rand_index = np.random.choice(len(self.states) - 1)

        rand_state = self.states[rand_index]
        rand_action = self.actions[rand_index]
        rand_reward = self.rewards[rand_index]
        rand_next_state = self.states[rand_index + 1]

        return rand_state, rand_action, rand_reward, rand_next_state

    def clear_storage(self):
        self.actions.clear()
        self.values.clear()
        self.states.clear()
        self.logprobs.clear()
        self.rewards.clear()
        self.returns.clear()

        self.update_count = 0