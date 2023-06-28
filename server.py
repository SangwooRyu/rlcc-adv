from flask import Flask, request
from flask_restx import Api, Resource
from flask_cors import CORS

import os
import math
import time
import ssl
import signal
import sys
import argparse
import threading
import numpy as np
import json
from datetime import datetime

import scienceplots
import matplotlib.pyplot as plt
plt.style.use(['science','ieee', 'no-latex'])
plt.rcParams.update({'font.size': 12})

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

import const
from ConfEnv import ConfEnv

from algos.storage import Storage
from algos.ppo.PPO_agent import PPO
from algos.a2c.A2C_agent import A2C
from algos.reinforce.REINFORCE_agent import REINFORCE
from algos.dqn.DQN_agent import DQN
from algos.dqn.DQN_HER_agent import DQNwithHER

# Global variables
app = Flask(__name__)
CORS(app)
api = Api(app)
env = None
lock = threading.Lock()

log_fp = None

storages = {}
timeSteps = {}
goals = {}
isFirstRewards = {}
losses = {}
stats = {}
cumRewards = []

parser = argparse.ArgumentParser(description='RLCC Server')
parser.add_argument('--isTrain', default=False, action=argparse.BooleanOptionalAction)
parser.add_argument('--algo', default='PPO')
parser.add_argument('--modelPath', default='')
args = parser.parse_args()

def sigint_handler(sig, frame):
    global losses

    print("Terminating...")
    if args.isTrain:
        print("Saving model...")
        env.agent.save_model("./model/")

    log_fp = open('run_log.txt', 'a')
    log_fp.write("\n###### END ######\n")
    log_fp.close()

    sys.exit(0)

def clip(value, min_val, max_val):
    return max(min(max_val, value), min_val)

def calculateNormDelay(value):
    value = clip(value, const.MIN_RTT_MS, const.MAX_RTT_MS)
    return (value - const.MIN_RTT_MS) / (const.MAX_RTT_MS - const.MIN_RTT_MS)

def calculateReward(data):
    fluctuationPenalty = np.sum(np.abs(np.array(data['throughput']) - np.array(data['prev_throughput'])))
    reward = const.QOE_PARAM[0] * sum(data['throughput']) - \
            const.QOE_PARAM[2] * sum(data['delay']) - \
            const.QOE_PARAM[3] * fluctuationPenalty
    return reward

@api.route('/predict')
class Predicter(Resource):
    def post(self):
        # Lock
        if args.isTrain: lock.acquire()

        global storages, timeSteps, isFirstRewards, losses, stats, cumRewards
        
        curTime = time.time()
        data = request.json
        myPid = list(data.keys())[0] # participant Id of the caller
        oppoList = list(data[myPid].keys()) # target opponents of the caller
        dividedBW = (data[myPid]['Summary']['Available_BW'] / 1000000) / (len(oppoList) - 1) # in Mbps

        if data[myPid]['Summary']['Available_BW'] == const.LONG_MAX: # if available bw not specified
            dividedBW = 5.0

        if not env.isParticipantExist(myPid):
            env.addNewParticipant(myPid)

        if myPid not in storages:
            storages[myPid] = {}

        if myPid not in timeSteps:
            timeSteps[myPid] = {}

        if myPid not in goals:
            goals[myPid] = {}

        if myPid not in isFirstRewards:
            isFirstRewards[myPid] = {}

        if myPid not in losses:
            losses[myPid] = {}

        if not args.isTrain and myPid not in stats:
            stats[myPid] = {}

        # Save observations in env
        for p in oppoList:
            if p == "Summary":
                continue

            if p not in storages[myPid]:
                storages[myPid][p] = Storage()

            if p not in timeSteps[myPid]:
                timeSteps[myPid][p] = 0

            if p not in goals[myPid]:
                goals[myPid][p] = env.getRandomGoal()

            if p not in isFirstRewards[myPid]:
                isFirstRewards[myPid][p] = True
            
            if p not in losses[myPid]:
                losses[myPid][p] = []

            env.updateObservation(myPid, p, 'delay', calculateNormDelay(data[myPid][p]['round_trip_time_ms']))
            env.updateObservation(myPid, p, 'bandwidth', dividedBW)
            env.updateObservation(myPid, p, 'jitter', clip(data[myPid][p]['jitter_ms'], const.MIN_JITTER_MS, const.MAX_JITTER_MS))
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
                    env.updateObservation(myPid, p, 'throughput', data[myPid][p]['layers'][str(targetIdx)]['bitrate'] / 1000000)
                else:
                    env.updateObservation(myPid, p, 'throughput', 0.0)
            else:
                env.updateObservation(myPid, p, 'throughput', 0.0)

            if not args.isTrain:
                if p not in stats[myPid]:
                    stats[myPid][p] = []
                stats[myPid][p].append([curTime, env.getObservation(myPid, p)['throughput'][0], env.getObservation(myPid, p)['packetLoss'][0], env.getObservation(myPid, p)['delay'][0], env.getObservation(myPid, p)['jitter'][0], env.getObservation(myPid, p)['bandwidth'][0], targetIdx])

        # Infer target layer idx and return
        returnObj = {}

        if args.algo == 'ORIGINAL':
            # Do something
            returnObj['useRL'] = 0
            for p in oppoList:
                if p == "Summary":
                    continue
                returnObj[p] = -1

        else:
            returnObj['useRL'] = 1
            for p in oppoList:
                if p == "Summary":
                    continue

                # state_ = env.getObservation(myPid, p)['packetLoss'] + \
                state_ = env.getObservation(myPid, p)['delay'] + \
                            env.getObservation(myPid, p)['jitter'] + \
                            env.getObservation(myPid, p)['bandwidth']
                state = torch.Tensor(state_)

                if args.isTrain:
                    if args.algo == 'DQN' or args.algo == 'DQN-HER':
                        if args.algo == 'DQN-HER':
                            actionIdx = env.agent.select_action(state, storages[myPid][p], args.isTrain, goals[myPid][p])
                        else:
                            actionIdx = env.agent.select_action(state, storages[myPid][p], args.isTrain)
                        returnObj[p] = actionIdx

                        if not isFirstRewards[myPid][p]:
                            reward = calculateReward(env.getObservation(myPid, p))
                            storages[myPid][p].rewards.append(reward)
                        else:
                            isFirstRewards[myPid][p] = False

                        timeSteps[myPid][p] += 1

                        # Use this as a max episode length
                        endOfEpisode = timeSteps[myPid][p] >= const.UPDATE_INTERVAL

                        if len(storages[myPid][p].states) > 1:
                            targetIdx = len(storages[myPid][p].states) - 2
                            if args.algo == 'DQN-HER':
                                env.agent.store_experience(storages[myPid][p], goals[myPid][p], targetIdx)
                            else:
                                env.agent.store_experience(storages[myPid][p], targetIdx)
                            env.agent.update(losses[myPid][p], curTime, endOfEpisode)

                        if endOfEpisode:
                            if args.algo == 'DQN-HER' and len(storages[myPid][p].states) > 1:
                                newGoal = state.clone().detach()
                                epLen = len(storages[myPid][p].states) - 1 # reward is shorter than states
                                for i in range(epLen):
                                    env.agent.store_experience(storages[myPid][p], newGoal, i)
                                    env.agent.update(losses[myPid][p], curTime, True if i == epLen - 1 else False)

                            storages[myPid][p].clear_storage()
                            timeSteps[myPid][p] = 0
                            isFirstRewards[myPid][p] = True

                    else:
                        actionIdx = env.agent.select_action(state, storages[myPid][p], args.isTrain)
                        returnObj[p] = actionIdx

                        if not isFirstRewards[myPid][p]:
                            reward = calculateReward(env.getObservation(myPid, p))
                            storages[myPid][p].rewards.append(reward)
                        else:
                            isFirstRewards[myPid][p] = False

                        if timeSteps[myPid][p] < const.UPDATE_INTERVAL:
                            timeSteps[myPid][p] += 1
                        else:
                            storages[myPid][p].actions.pop()
                            storages[myPid][p].states.pop()
                            storages[myPid][p].logprobs.pop()
                            
                            inter_reward = env.agent.update(storages[myPid][p], state, losses[myPid][p], curTime)
                            cumRewards.append(inter_reward)

                            timeSteps[myPid][p] = 0
                            isFirstRewards[myPid][p] = True
                        
                else:
                    with torch.no_grad():
                        if args.algo == 'DQN-HER':
                            goals[myPid][p] = env.getRandomGoal()
                            actionIdx = env.agent.select_action(state, storages[myPid][p], args.isTrain, goals[myPid][p])
                        else:
                            actionIdx = env.agent.select_action(state, storages[myPid][p], args.isTrain)
                        returnObj[p] = actionIdx
                        # print(f"Participant {myPid} to {p} choose {actionIdx}")

        # Release
        if args.isTrain: lock.release()
        return returnObj

@api.route('/save')
class Collector(Resource):
    def get(self):
        global losses, stats, cumRewards

        timestr = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_fp = open('run_log.txt', 'a')
        log_fp.write(f"\nSave model/stats at {timestr}")
        log_fp.close()
        
        if args.isTrain:
            print("Saving model...")
            env.agent.save_model("./model/")

            lock.acquire()
            print("Saving losses..")
            json_obj = json.dumps(losses)
            lock.release()

            filename_ = f"result_loss_{timestr}_{args.algo}.json"
            resfile = open(f'./result/{filename_}', "w")
            resfile.write(json_obj)
            resfile.close()

            if len(cumRewards) != 0:
                lock.acquire()
                print("Saving cumulative reward curve..")
                count_arr = range(len(cumRewards))
                figure, ax = plt.subplots(figsize=(10, 8))
                line, = ax.plot(count_arr, cumRewards, label='Average Reward')
                ax.set_xlim(0, len(count_arr) + 10)
                ax.set_ylim(min(cumRewards) - 50, max(cumRewards) + 50)
                plt.xlabel("Number of Updates")
                plt.ylabel("Average Reward")
                plt.savefig(f'./result/plot/result_reward_curve_{timestr}.png', dpi=300, format='png')
                plt.clf()
                lock.release()

        else:
            lock.acquire()
            print("Saving stats..")
            json_obj = json.dumps(stats)
            lock.release()

            filename_ = f"result_stats_{timestr}_{args.algo}.json"
            resfile = open(f'./result/{filename_}', "w")
            resfile.write(json_obj)
            resfile.close()
        
        return {
            'code': 200
        }


@api.route('/test')
class Hello(Resource):
    def get(self):
        return {
            'isWorking': True,
        }

if __name__ == "__main__":    
    """ALGO PARAMS"""
    device = "cpu"

    env = ConfEnv()
    
    """ LEARNER SETUP """
    if args.algo == 'PPO':
        agent = PPO(const.STATE_DIM, const.ACTION_DIM, args.modelPath)
    elif args.algo == 'A2C':
        agent = A2C(const.STATE_DIM, const.ACTION_DIM, args.modelPath)
    elif args.algo == 'REINFORCE':
        agent = REINFORCE(const.STATE_DIM, const.ACTION_DIM, args.modelPath)
    elif args.algo == 'DQN':
        agent = DQN(const.STATE_DIM, const.ACTION_DIM, args.modelPath)
    elif args.algo == 'DQN-HER':
        agent = DQNwithHER(const.STATE_DIM, const.ACTION_DIM, args.modelPath)
    elif args.algo == 'ORIGINAL':
        agent = None
    else:
        print('Invalid Algorithm! Terminating..')
        sys.exit(1)

    env.setAgent(agent)

    signal.signal(signal.SIGINT, sigint_handler)

    ssl_context = ssl.SSLContext(ssl.PROTOCOL_TLS)
    ssl_context.load_cert_chain(certfile='./cert/cert.crt', keyfile='./cert/cert.key')

    start_time = datetime.now()
    start_timestr = start_time.strftime("%Y%m%d-%H%M%S")
    log_fp = open('run_log.txt', 'a')
    log_fp.write("\n###### RUN ######")
    log_fp.write(f"\nStart Time: {start_timestr}")
    log_fp.write(f"\nALGORITHM: {args.algo}")
    log_fp.write(f"\nRUN MODE: {'TRAIN' if args.isTrain else 'TEST'}")
    log_fp.write(f"\nPRETRAINED: {args.modelPath if args.modelPath else 'NO'}")
    log_fp.write("\nCurrent config: ")
    log_fp.write(f"\nUPDATE_INTERVAL: {const.UPDATE_INTERVAL}")
    log_fp.write(f"\nQOE_PARAM: {const.QOE_PARAM}")
    if args.algo == 'DQN':
        agent.print_const(log_fp)
    log_fp.close()


    app.run(debug=True, host='0.0.0.0', port=9005, ssl_context=ssl_context, use_reloader=False)