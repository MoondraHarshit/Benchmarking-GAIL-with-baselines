# === UPDATED FILE: bc.py ===
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from utils import ensure_dir, save_csv, load_expert_csv
import os


class BCPolicy(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, act_dim),
        ) # Apply Kaiming initialization
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_uniform_(m.weight, nonlinearity='tanh')
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)


def evaluate_policy(env, model, device, episodes=5):
    rewards = []
    for _ in range(episodes):
        obs = env.reset()
        state = obs[0] if isinstance(obs, tuple) else obs
        done, ep_reward, steps = False, 0, 0

        while not done:
            with torch.no_grad():
                logits = model(torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0))
                action = int(torch.argmax(logits, dim=-1).item())

            nxt = env.step(action)
            if len(nxt) == 5:
                s2, r, term, trunc, info = nxt
                done = term or trunc
            else:
                s2, r, done, info = nxt

            ep_reward += r
            state = s2
            steps += 1
            if steps >= 1000:
                break

        rewards.append(ep_reward)

    return rewards


def train_bc(env, expert_csv, obs_dim, act_dim, device,
             epochs=20, batch_size=64, lr=1e-3, save_dir='bc_run'):

    ensure_dir(save_dir)

    states, actions = load_expert_csv(expert_csv, obs_dim)
    
    dataset_size = len(actions)

    model = BCPolicy(obs_dim, act_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    stats = {
        'losses': [],
        'all_episode_rewards': [],
        'avg_rewards': []
    }

    for ep in range(epochs):
        idxs = np.random.permutation(dataset_size)
        total_loss = 0.0

        for start in range(0, dataset_size, batch_size):
            b = idxs[start:start + batch_size]
            xb = torch.as_tensor(states[b], dtype=torch.float32, device=device)
            yb = torch.as_tensor(actions[b], dtype=torch.long, device=device)
            logits = model(xb)
            loss = loss_fn(logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.item()) * len(b)

        mean_loss = total_loss / dataset_size
        stats['losses'].append(mean_loss)

        # ----------------
        # Evaluation
        # ----------------
        ep_rewards = evaluate_policy(env, model, device, episodes=5)
        stats['all_episode_rewards'].append(ep_rewards)
        stats['avg_rewards'].append(float(np.mean(ep_rewards)))

    torch.save({'model': model.state_dict()}, os.path.join(save_dir, 'bc_model.pth'))

    # save sample
    rows = [list(states[i]) + [int(actions[i])] for i in range(min(200, dataset_size))]
    header = [f's{i}' for i in range(obs_dim)] + ['action']
    save_csv(os.path.join(save_dir, 'expert_sample.csv'), header, rows)

    return {'model': model, 'stats': stats}
