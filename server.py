from flask import Flask, request
from flask_restx import Api, Resource
from flask_cors import CORS

import os
import math
import time
import ssl
import argparse
import threading
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import const
from ConfEnv import ConfEnv
from ConfAgent import Agent
from ConnectionManager import ConnectionManager

# Global variables
app = Flask(__name__)
CORS(app)
api = Api(app)
env = None
sem = threading.Semaphore()

def calculateReward(data):
    fluctuationPenalty = np.sum(np.abs(np.array(data['throughput']) - np.array(data['prev_throughput'])))
    reward = const.QOE_PARAM[0] * sum(data['throughput']) - \
            const.QOE_PARAM[1] * sum(data['packetLoss']) - \
            const.QOE_PARAM[2] * math.log10(abs(sum(data['delay'])) + 1) - \
            const.QOE_PARAM[3] * fluctuationPenalty
    return reward

@api.route('/predict')
class Predicter(Resource):
    def post(self):
        # Lock
        sem.acquire()
        
        curTime = time.time()
        data = request.json
        myPid = list(data.keys())[0] # participant Id of the caller
        oppoList = list(data[myPid].keys()) # target opponents of the caller
        dividedBW = (data[myPid]['Summary']['Available_BW'] / 1000000) / (len(oppoList) - 1) # in Mbps

        if data[myPid]['Summary']['Available_BW'] == LONG_MAX: # if available bw not specified
            dividedBW = 5.0

        if not env.isParticipantExist(myPid):
            env.addNewParticipant(myPid)

        # Save observations in env
        for p in oppoList:
            if p == "Summary":
                continue
            
            env.updateObservation(myPid, p, 'delay', data[myPid][p]['round_trip_time_ms'])
            env.updateObservation(myPid, p, 'bandwidth', dividedBW)
            env.updateObservation(myPid, p, 'jitter', data[myPid][p]['jitter_ms'])
            env.updateObservation(myPid, p, 'packetLoss', 0 if data[myPid][p]['pkt_received'] == 0 else (data[myPid][p]['pkt_lost'] / (data[myPid][p]['pkt_received'] + data[myPid][p]['pkt_lost'])))
            env.updateObservation(myPid, p, 'prev_throughput', 0)
            targetIdx = 0
            if 'Allocations' in data[myPid][p]:
                if 'target' in data[myPid][p]['Allocations']:
                    targetIdx = data[myPid][p]['Allocations']['target']['target_quality'] 

            if 'layers' in data[myPid][p]:
                while targetIdx > 0:
                    if str(targetIdx) in data[myPid][p]["layers"]:
                        break
                    else:
                        targetIdx -= 1
                if str(targetIdx) in data[myPid][p]['layers']:
                    env.updateObservation(myPid, p, 'throughput', data[myPid][p]['layers'][str(target_idx)]['bitrate'] / 1000000)
                else:
                    env.updateObservation(myPid, p, 'throughput', 0.0)
            else:
                env.updateObservation(myPid, p, 'throughput', 0.0)

        # Infer target layer idx and return
        returnObj = {}
        for p in oppoList:
            if p == "Summary":
                continue
            reward = calculateReward(env.getObservation(myPid, p))
            newState_ = env.getObservation(myPid, p)['packetLoss'] + \
                        env.getObservation(myPid, p)['delay'] + \
                        env.getObservation(myPid, p)['jitter'] + \
                        env.getObservation(myPid, p)['bandwidth']
            newState = np.array(newState_)

            # Inference here with new state
            nextActionIdx = 0
            returnObj[p] = nextActionIdx

        # Release
        sem.release()
        return returnObj

@api.route('/connect')
class Connecter(Resource):
    def get(self):
        userIp = request.remote_addr
        pid = request.args.get('pid')
        print(f'IP Address {userIp} and participant ID {pid} mapped!')
        env.connectionManager.setConnection(userIp, pid)

        return {
            'code': 200
        }

@api.route('/test')
class Hello(Resource):
    def get(self):
        return {
            'isWorking': True,
        }

parser = argparse.ArgumentParser(description='RLCC Server')
parser.add_argument('--isTrain', default=False, action=argparse.BooleanOptionalAction)
args = parser.parse_args()

if __name__ == "__main__":    
    """ALGO PARAMS"""
    device = "cpu"

    env = ConfEnv()
    
    """ LEARNER SETUP """
    agent = Agent(env=env, isTrain=args.isTrain).to(device)
    env.setAgent(agent)
    optimizer = optim.Adam(agent.parameters(), lr=0.001, eps=1e-5)

    cm = ConnectionManager()
    env.setConnectionManager(cm)

    ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS)
    ssl_context.load_cert_chain(certfile='./cert/cert.crt', keyfile='./cert/cert.key')

    app.run(debug=True, host='0.0.0.0', port=9005, ssl_context=ssl_context)