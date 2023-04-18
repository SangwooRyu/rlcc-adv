import argparse
import copy
import os
import warnings
import time
import json
import numpy as np
import pandas as pd
import scienceplots
import os
import matplotlib.pyplot as plt
plt.style.use(['science','ieee', 'no-latex'])
plt.rcParams.update({'font.size': 12})

scriptDir = os.path.dirname(os.path.realpath(__file__))

def load_data(data_path):
    with open(data_path, "r") as data_json:
        data = json.load(data_json)

    recvRates = np.array([])
    lossRates = np.array([])
    rtts = np.array([])
    jitters = np.array([])

    for p1 in data:
        for p2 in data[p1]:
            for [timestamp, recvRate, lossRate, rtt, jitter] in data[p1][p2]:
                # remove abnormal point. There are few of them in both RL and GCC samples,
                # does not affect result but make the histogram much harder to look
                # TODO: figure out why there are abnormal stats
                if recvRate > 2.5 or rtt > 0.5:
                    continue
                recvRates = np.append(recvRates, recvRate)
                lossRates = np.append(lossRates, lossRate)
                rtts = np.append(rtts, rtt)
                jitters = np.append(jitters, jitter)

    print(f"{data_path}:")
    print(f"-- Average Receving rate: {np.mean(recvRates)}")
    print(f"-- Average Loss rate: {np.mean(lossRates)}")
    print(f"-- Average RTT: {np.mean(rtts)}")
    print(f"-- Average Jitter: {np.mean(jitters)}")

    recvRate_cnt, recvRate_bin_cnt = np.histogram(recvRates, bins=500)
    recvRate_pdf = recvRate_cnt / sum(recvRate_cnt)
    recvRate_cdf = np.cumsum(recvRate_pdf)

    lossRate_cnt, lossRate_bin_cnt = np.histogram(lossRates, bins=500)
    lossRate_pdf = lossRate_cnt / sum(lossRate_cnt)
    lossRate_cdf = np.cumsum(lossRate_pdf)

    rtt_cnt, rtt_bin_cnt = np.histogram(rtts, bins=500)
    rtt_pdf = rtt_cnt / sum(rtt_cnt)
    rtt_cdf = np.cumsum(rtt_pdf)

    jitter_cnt, jitter_bin_cnt = np.histogram(jitters, bins=500)
    jitter_pdf = jitter_cnt / sum(jitter_cnt)
    jitter_cdf = np.cumsum(jitter_pdf)

    return [recvRate_bin_cnt, recvRate_cdf, lossRate_bin_cnt, lossRate_cdf, rtt_bin_cnt, rtt_cdf, jitter_bin_cnt, jitter_cdf]

def plot_cdf_4(ppo_bin_cnt, ppo_cdf, a2c_bin_cnt, a2c_cdf, reinforce_bin_cnt, reinforce_cdf, x_name, file_name, ylim = None):
    plt.plot(ppo_bin_cnt[1:], ppo_cdf, label="PPO")
    plt.plot(a2c_bin_cnt[1:], a2c_cdf, label="A2C")
    plt.plot(reinforce_bin_cnt[1:], reinforce_cdf, label="REINFORCE")
    plt.xlabel(x_name)
    if ylim:
        plt.ylim(*ylim)
    plt.legend()

    timestr = time.strftime("%Y%m%d-%H%M%S")
    plt.savefig(f'{scriptDir}/output/{file_name}_CDF.png', format='png')
    plt.clf()

if __name__ == "__main__":
    env = 'stable'
    file_ppo = f"./result/PPO-{env}.json"
    file_a2c = f"./result/A2C-{env}.json"
    file_reinforce = f"./result/REINFORCE-{env}.json"

    data = {}

    data['ppo'] = load_data(file_ppo)
    data['a2c'] = load_data(file_a2c)
    data['reinforce'] = load_data(file_reinforce)


    plot_cdf_4(data['ppo'][0], data['ppo'][1],data['a2c'][0], data['a2c'][1], data['reinforce'][0], data['reinforce'][1],
        "Throughput (Mbps)", f'receive_rate')
    plot_cdf_4(data['ppo'][2], data['ppo'][3],data['a2c'][2], data['a2c'][3], data['reinforce'][2], data['reinforce'][3],
        "Lost Rate (%)", f'lost_rate', ylim=(0.9, 1))
    plot_cdf_4(data['ppo'][4], data['ppo'][5],data['a2c'][4], data['a2c'][5], data['reinforce'][4], data['reinforce'][5],
        "Rtt (ms)", f'rtt_rate')
    plot_cdf_4(data['ppo'][6], data['ppo'][7],data['a2c'][6], data['a2c'][7], data['reinforce'][6], data['reinforce'][7],
        "Jitter (ms)", f'jitter_rate')