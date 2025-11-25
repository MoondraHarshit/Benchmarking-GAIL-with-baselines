# === FILE: utils.py ===
"""
Common utilities used by the modular RL suite.
"""
import os
import time
import csv
import json
from collections import namedtuple
import numpy as np
import torch

Transition = namedtuple('Transition', ['state', 'action', 'logp', 'reward', 'done', 'value'])

RND_EPS = 0.25 #Used for producing Noise in Expert Data, i.e., 0.25: 25% of actions are randomly altered
N_DATA = 200

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def save_json(path, obj):
    with open(path, 'w') as f:
        json.dump(obj, f, indent=2)


def save_csv(path, header, rows):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def load_expert_csv(path, obs_dim):
    import csv
    import numpy as np
    
    states = []
    actions = []
    
    # Read CSV
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            s = [float(row[f's{i}']) for i in range(obs_dim)]
            states.append(s)
            actions.append(int(row['action']))

    # Convert to numpy
    states_np = np.array(states, dtype=np.float32)[:N_DATA]
    actions_np = np.array(actions, dtype=np.int64)[:N_DATA]

    # Randomly perturb K% of the actions
    idxs = np.arange(len(actions_np))
    alter_len = int(RND_EPS * len(actions_np))

    change_idx = np.random.permutation(idxs)[:alter_len]

    min_action, max_action = actions_np.min(), actions_np.max()
    actions_np[change_idx] = np.random.randint(min_action, max_action + 1, size=alter_len)

    return states_np, actions_np
