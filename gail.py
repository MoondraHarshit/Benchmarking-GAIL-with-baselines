import os
import time
import csv
import json
from collections import namedtuple
import numpy as np
import torch
from utils import *

# === FILE: gail.py ===
"""
GAIL implementation using a simple discriminator (binary classifier on (s,a)).
Assumes discrete actions.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import trange
from utils import ensure_dir, save_csv


class Discriminator(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.input_dim = obs_dim + act_dim
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        ) # Apply Kaiming initialization
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity='tanh')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, s, a):
        # a: long indices or one-hot
        if isinstance(a, torch.LongTensor) or (isinstance(a, torch.Tensor) and a.dtype == torch.int64):
            a_oh = F.one_hot(a.view(-1), num_classes=(self.input_dim - s.shape[1])).to(dtype=torch.float32)
        else:
            a_oh = a
        x = torch.cat([s, a_oh.to(dtype=torch.float32)], dim=-1)
        logits = self.net(x).squeeze(-1)
        return logits




def compute_gail_reward(discriminator, states, actions, device):
    discriminator.eval()
    with torch.no_grad():
        s_t = torch.as_tensor(states, dtype=torch.float32, device=device)
        a_t = torch.as_tensor(actions, dtype=torch.long, device=device)
        logits = discriminator(s_t, a_t)
        probs = torch.sigmoid(logits).clamp(1e-8, 1.0 - 1e-8)
        r = -torch.log(1.0 - probs + 1e-8)
        return r.cpu().numpy()


def train_gail(env, agent, expert_csv, disc_lr=3e-4, gail_epochs=4, gail_batch=64, gail_lambda=0.1, normalize=True, timesteps_per_batch=2048, max_updates=100, max_episode_len=500, save_dir='gail_run', seed=0):
    ensure_dir(save_dir)
    np.random.seed(seed)
    torch.manual_seed(seed)

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.n
    disc = Discriminator(obs_dim, act_dim).to(agent.device)
    disc_opt = optim.Adam(disc.parameters(), lr=disc_lr)

    exp_states, exp_actions = load_expert_csv(expert_csv, obs_dim)

    print(f'Loaded {len(exp_actions)} expert transitions for GAIL')

    all_rewards = []
    losses = []
    avg_rewards = []

    for update in trange(max_updates, desc='GAIL'):
        # collect policy rollouts
        transitions = []
        steps = 0
        ep_rewards = []
        while steps < timesteps_per_batch:
            obs = env.reset()
            state = obs[0] if isinstance(obs, tuple) else obs
            done = False
            ep_r = 0.0
            ep_len = 0
            while not done and steps < timesteps_per_batch:
                a, logp, val = agent.act(state)
                nxt = env.step(a)
                if len(nxt) == 5:
                    s2, r, term, trunc, info = nxt
                    done = term or trunc
                else:
                    s2, r, done, info = nxt
                transitions.append(Transition(state.copy(), a, logp, float(r), bool(done), val))
                state = s2
                ep_r += r
                ep_len += 1
                steps += 1
                if ep_len >= max_episode_len:
                    break
            ep_rewards.append(ep_r)

        # train discriminator
        policy_states = np.array([t.state for t in transitions], dtype=np.float32)
        policy_actions = np.array([t.action for t in transitions], dtype=np.int64)

        num_expert = len(exp_actions)
        num_policy = len(policy_actions)
        bsize = gail_batch
        n_batches = max(1, max(num_expert, num_policy) // bsize)
        loss_fn = nn.BCEWithLogitsLoss()

        for _ in range(gail_epochs):
            idx_e = np.random.permutation(num_expert)
            idx_p = np.random.permutation(num_policy)
            for b in range(n_batches):
                if num_expert >= bsize:
                    e_idx = idx_e[b*bsize:(b+1)*bsize]
                else:
                    e_idx = np.random.randint(0, num_expert, size=bsize)
                if num_policy >= bsize:
                    p_idx = idx_p[b*bsize:(b+1)*bsize]
                else:
                    p_idx = np.random.randint(0, num_policy, size=bsize)

                e_s = torch.as_tensor(exp_states[e_idx], dtype=torch.float32, device=agent.device)
                e_a = torch.as_tensor(exp_actions[e_idx], dtype=torch.long, device=agent.device)
                p_s = torch.as_tensor(policy_states[p_idx], dtype=torch.float32, device=agent.device)
                p_a = torch.as_tensor(policy_actions[p_idx], dtype=torch.long, device=agent.device)

                e_logits = disc(e_s, e_a)
                p_logits = disc(p_s, p_a)
                e_labels = torch.ones_like(e_logits)
                p_labels = torch.zeros_like(p_logits)
                loss = loss_fn(e_logits, e_labels) + loss_fn(p_logits, p_labels)
                disc_opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(disc.parameters(), 0.5)
                disc_opt.step()

        # compute GAIL rewards and mix, mixing was an idea taken from external source but I have not utilized it in my project report and set lam = 0, it can be a good exercise to see what it does with GAIL, so we can compare pure GAIL.
        r_gail = compute_gail_reward(disc, policy_states, policy_actions, agent.device)
        if normalize:
            r_gail = (r_gail - r_gail.mean()) / (r_gail.std() + 1e-8)
        lam = gail_lambda
        mixed = [lam * transitions[i].reward + (1.0 - lam) * float(r_gail[i]) for i in range(len(transitions))] 
        transitions = [Transition(t.state, t.action, t.logp, mixed[i], t.done, t.value) for i, t in enumerate(transitions)]

        # compute last value
        if transitions[-1].done:
            last_val = 0.0
        else:
            st = torch.as_tensor(transitions[-1].state, dtype=torch.float32, device=agent.device).unsqueeze(0)
            with torch.no_grad():
                _, last_val = agent.model(st)
                last_val = float(last_val.item())

        advs, rets = __import__('ppo').compute_gae(transitions, last_val, agent.gamma, agent.lam)
        batch = {
            'states': np.array([t.state for t in transitions], dtype=np.float32),
            'actions': np.array([t.action for t in transitions], dtype=np.int32),
            'logp': np.array([t.logp for t in transitions], dtype=np.float32),
            'returns': rets.astype(np.float32),
            'advantages': advs.astype(np.float32),
        }
        batch['advantages'] = (batch['advantages'] - batch['advantages'].mean()) / (batch['advantages'].std() + 1e-8)
        stats = agent.update(batch)

        losses.append(stats['policy_loss'])
        all_rewards.extend(ep_rewards)
        avg_rewards.append(np.mean(all_rewards[-100:]) if len(all_rewards) > 0 else 0.0)

        if (update + 1) % 10 == 0 or update == max_updates - 1:
            agent.save(os.path.join(save_dir, f'gail_agent_update{update+1}.pth'))
            torch.save({'disc': disc.state_dict()}, os.path.join(save_dir, f'disc_update{update+1}.pth'))

    # save small samples
    header = [f's{i}' for i in range(obs_dim)] + ['action']
    rows = []
    for i in range(min(200, len(policy_states))):
        rows.append(list(policy_states[i]) + [int(policy_actions[i])])
    save_csv(os.path.join(save_dir, 'policy_sample.csv'), header, rows)

    return {'all_rewards': all_rewards, 'losses': losses, 'avg_rewards': avg_rewards}
