import argparse
import copy
import os
import warnings
import time
import json
import numpy as np
import itertools
import scienceplots
import matplotlib.pyplot as plt
plt.style.use(['science','ieee', 'no-latex'])

scriptDir = os.path.dirname(os.path.realpath(__file__))

def get_summary(data_path):
    with open(data_path, "r") as data_json:
        data = json.load(data_json)

    sumRecvRate = 0
    sumLossRate = 0
    sumRtt = 0
    sumJitter = 0
    num_stat = 0

    sample_cnt = 0

    for p1 in data:
        for p2 in data[p1]:
            for [timestamp, recvRate, lossRate, rtt, jitter, available_bw, layer_idx] in data[p1][p2]:
                sumRecvRate += recvRate
                sumLossRate += lossRate
                sumRtt += rtt
                sumJitter += jitter
                num_stat += 1

    return sumRecvRate/num_stat, sumLossRate*100/num_stat, sumRtt/num_stat, sumJitter/num_stat


if __name__ == '__main__':
    DIR_PATH = './result'
    files = sorted(os.listdir(DIR_PATH))
    print(f"Filename: [recvRate(Mbps), lossRate(%), rtt(s), jitter(ms)]")
    for file in files:
        if os.path.isdir(f"{DIR_PATH}/{file}"):
            continue
        avg_stats = get_summary(f"{DIR_PATH}/{file}")
        print(f"{file}:\t {[round(avg_stat, 6) for avg_stat in avg_stats]}")