import os
import time
import csv
import json
from collections import namedtuple
import numpy as np
import torch

# === FILE: ppo.py ===
"""
PPO implementation (discrete action) with training loop that can be used to
produce an expert or to evaluate policies. This is intentionally simple and
compatible with gymnasium envs.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from tqdm import trange
from utils import Transition, ensure_dir, save_csv


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.policy_head = nn.Linear(hidden, act_dim)
        self.value_head = nn.Linear(hidden, 1) # Apply Kaiming initialization
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity='tanh')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.net(x)
        logits = self.policy_head(x)
        value = self.value_head(x).squeeze(-1)
        return logits, value


class PPOAgent:
    def __init__(self, obs_dim, act_dim, device, lr=3e-4, clip_eps=0.2, vf_coef=0.5, entropy_coef=0.01, gamma=0.99, lam=0.95, optim_epochs=10, minibatch_size=64):
        self.device = device
        self.model = ActorCritic(obs_dim, act_dim).to(device)
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)
        self.clip_eps = clip_eps
        self.vf_coef = vf_coef
        self.entropy_coef = entropy_coef
        self.gamma = gamma
        self.lam = lam
        self.optim_epochs = optim_epochs
        self.minibatch_size = minibatch_size

    def act(self, state):
        st = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        logits, val = self.model(st)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        a = dist.sample()
        return int(a.item()), float(dist.log_prob(a).item()), float(val.item())

    def get_logprob_and_value(self, states, actions):
        logits, values = self.model(states)
        probs = torch.softmax(logits, dim=-1)
        dist = torch.distributions.Categorical(probs)
        logp = dist.log_prob(actions)
        entropy = dist.entropy().mean()
        return logp, values, entropy

    def update(self, batch):
        states = torch.as_tensor(batch['states'], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(batch['actions'], dtype=torch.long, device=self.device)
        logp_old = torch.as_tensor(batch['logp'], dtype=torch.float32, device=self.device)
        returns = torch.as_tensor(batch['returns'], dtype=torch.float32, device=self.device)
        advantages = torch.as_tensor(batch['advantages'], dtype=torch.float32, device=self.device)

        dataset_size = states.shape[0]
        idxs = np.arange(dataset_size)

        total_pl = 0.0
        total_vl = 0.0
        total_ent = 0.0

        for _ in range(self.optim_epochs):
            np.random.shuffle(idxs)
            for start in range(0, dataset_size, self.minibatch_size):
                mb = idxs[start:start+self.minibatch_size]
                mb_states = states[mb]
                mb_actions = actions[mb]
                mb_logp_old = logp_old[mb]
                mb_returns = returns[mb]
                mb_adv = advantages[mb]

                mb_logp, mb_values, entropy = self.get_logprob_and_value(mb_states, mb_actions)
                ratio = torch.exp(mb_logp - mb_logp_old)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1.0 - self.clip_eps, 1.0 + self.clip_eps) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = (mb_returns - mb_values).pow(2).mean()
                loss = policy_loss + self.vf_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 0.5)
                self.optimizer.step()

                total_pl += policy_loss.item()
                total_vl += value_loss.item()
                total_ent += entropy.item()

        return {'policy_loss': total_pl, 'value_loss': total_vl, 'entropy': total_ent}

    def save(self, path):
        torch.save({'model': self.model.state_dict(), 'optim': self.optimizer.state_dict()}, path)

    def load(self, path, map_location=None):
        data = torch.load(path, map_location=map_location)
        self.model.load_state_dict(data['model'])


# Training helper used to produce expert demos or to train an algorithm
def compute_gae(transitions, last_value, gamma, lam):
    rewards = np.array([t.reward for t in transitions], dtype=np.float32)
    values = np.array([t.value for t in transitions] + [last_value], dtype=np.float32)
    dones = np.array([t.done for t in transitions], dtype=np.float32)
    deltas = rewards + gamma * values[1:] * (1 - dones) - values[:-1]
    advs = np.zeros_like(rewards, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(len(rewards))):
        gae = deltas[t] + gamma * lam * (1 - dones[t]) * gae
        advs[t] = gae
    returns = advs + values[:-1]
    return advs, returns


def train_ppo(env, agent: PPOAgent, timesteps_per_batch, max_updates, max_episode_len, save_dir, seed=0):
    ensure_dir(save_dir)
    np.random.seed(seed)
    torch.manual_seed(seed)
    all_episode_rewards = []
    avg_rewards = []
    losses = []

    for update in trange(max_updates, desc='PPO'):
        transitions = []
        steps = 0
        ep_rewards = []
        while steps < timesteps_per_batch:
            obs = env.reset()
            if isinstance(obs, tuple):
                state = obs[0]
            else:
                state = obs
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

        # last value
        if len(transitions) == 0:
            break
        if transitions[-1].done:
            last_val = 0.0
        else:
            st = torch.as_tensor(transitions[-1].state, dtype=torch.float32, device=agent.device).unsqueeze(0)
            with torch.no_grad():
                _, last_val = agent.model(st)
                last_val = float(last_val.item())

        advs, rets = compute_gae(transitions, last_val, agent.gamma, agent.lam)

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

        all_episode_rewards.extend(ep_rewards)
        avg_rewards.append(np.mean(all_episode_rewards[-100:]) if len(all_episode_rewards) > 0 else 0.0)

        # save checkpoint every 10 updates
        if (update + 1) % 10 == 0 or update == max_updates - 1:
            ckpt = f"{save_dir}/ppo_ckpt_update{update+1}.pth"
            agent.save(ckpt)
            # dump a small csv of recent transitions for inspection
            header = ['t'] + [f's{i}' for i in range(len(transitions[0].state))] + ['action', 'reward']
            rows = []
            for i, t in enumerate(transitions[:200]):
                rows.append([i] + list(t.state) + [t.action, t.reward])
            save_csv(os.path.join(save_dir, f'transitions_update{update+1}.csv'), header, rows)

    return {'all_episode_rewards': all_episode_rewards, 'losses': losses, 'avg_rewards': avg_rewards}

