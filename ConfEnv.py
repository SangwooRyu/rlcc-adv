# This environment is not affiliated with pettingZoo or gym
# I made this to managing participants, observations

import functools
import copy
import numpy as np
import const

class ConfEnv():
    def __init__(self):
        # 0 is (180p, 7.5fps) and 18 is (720p, 30fps)
        self.layerType = [0, 1, 2, 8, 9, 10, 16, 17, 18]
        self.numObservationType = 4
        self.historySize = 5

        self.agent = None
        self.observations = {}

        self.connectionManager = None

    @functools.lru_cache(maxsize=None)
    def action_space(self):
        return self.layerType

    @functools.lru_cache(maxsize=None)
    def observation_space(self):
        return [0] * self.numObservationType * self.historySize

    def setAgent(self, agent):
        self.agent = agent
        return

    def setConnectionManager(self, cm):
        self.connectionManager = cm
        return

    def isParticipantExist(pid):
        if pid in self.observations:
            return True
        else:
            return False
    
    def addNewParticipant(pid):
        self.participants.append(pid)
        self.observations[pid] = {}

    def updateObservation(pid, oppoPid, obsType, obsVal):
        if oppo_pid not in self.observations[pid]:
            self.observations[pid][oppoPid] = {}
            for typ in const.OBSERVATIONS:
                self.observations[pid][oppoPid][typ] = [0.0, 0.0, 0.0, 0.0, 0.0]

        if obsType == "prev_throughput":
            self.observations[pid][oppoPid][obsType] = copy.deepcopy(self.observations[pid][oppoPid]['throughput'])
        else:
            self.observations[pid][oppoPid][obsType].insert(0, obsVal)
            self.observations[pid][oppoPid][obsType].pop()

    def getObservation(pid, oppoPid):
        return self.observations[pid][oppoPid]