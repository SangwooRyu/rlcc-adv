# This file includes constants

LONG_MAX = 9223372036854775807

LAYER_TYPE = [0, 1, 2, 8, 9, 10, 16, 17, 18]
NUM_OBSERVATION_TYPE = 4
HISTORY_SIZE = 5
UPDATE_INTERVAL = 1000
GAMMA = 0.98

STATE_DIM = NUM_OBSERVATION_TYPE * NUM_OBSERVATION_TYPE
ACTION_DIM = 1

QOE_PARAM = [80, 30, 10, 20]

OBSERVATIONS = [
    'delay',
    'bandwidth',
    'throughput',
    'jitter',
    'packetLoss'
]

LOG_OBSERVATION = [
    'timestamp',
    'delay',
    'bandwidth',
    'throughput',
    'jitter',
    'packetLoss',
    'QoE',
    'selectedLayerIdx'
]