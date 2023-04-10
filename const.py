# This file includes constants

LONG_MAX = 9223372036854775807

LAYER_TYPE = [0, 1, 2, 8, 9, 10, 16, 17, 18]
NUM_OBSERVATION_TYPE = 4
HISTORY_SIZE = 5
UPDATE_INTERVAL = 1000
GAMMA = 0.98

STATE_DIM = NUM_OBSERVATION_TYPE * HISTORY_SIZE
ACTION_DIM = len(LAYER_TYPE)

MAX_RTT_MS = 1000
MIN_RTT_MS = 0

MAX_JITTER_MS = 20
MIN_JITTER_MS = 1

QOE_PARAM = [50, 50, 10, 30]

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