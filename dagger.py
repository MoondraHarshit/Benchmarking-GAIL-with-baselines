# === UPDATED FILE: dagger.py ===
import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from utils import ensure_dir, save_csv, RND_EPS

class DAggerPolicy(nn.Module):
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
    """Returns list of episode rewards."""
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


def train_dagger(env, expert_fn, obs_dim, act_dim, device,
                 iterations=10, rollout_episodes=5, bc_epochs=5,
                 batch_size=64, lr=1e-3, save_dir='dagger_run', seed=0):

    ensure_dir(save_dir)
    np.random.seed(seed)
    torch.manual_seed(seed)

    X, Y = [], []

    model = DAggerPolicy(obs_dim, act_dim).to(device)
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    stats = {
        'train_loss': [],
        'all_episode_rewards': [],
        'avg_rewards': []
    }

    for it in range(iterations):

        # ------------------------------------
        # Aggregate dataset with current policy
        # ------------------------------------
        for ep in range(rollout_episodes):
            obs = env.reset()
            state = obs[0] if isinstance(obs, tuple) else obs
            done = False
            ep_len = 0

            while not done:
                X.append(state.copy())

                # learner action
                with torch.no_grad():
                    logits = model(torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0))
                    a_pred = int(torch.argmax(logits, dim=-1).item())

                # expert label
                a_expert = expert_fn(state)


                if np.random.random() < RND_EPS:
                    a_expert = int(env.action_space.sample())

                Y.append(a_expert)

                nxt = env.step(a_pred)
                if len(nxt) == 5:
                    s2, r, term, trunc, info = nxt
                    done = term or trunc
                else:
                    s2, r, done, info = nxt

                state = s2
                ep_len += 1
                if ep_len >= 1000:
                    break

        # ------------------------
        # Train BC on aggregated data
        # ------------------------
        X_arr = np.array(X, dtype=np.float32)
        Y_arr = np.array(Y, dtype=np.int64)
        N = len(Y_arr)

        for ep in range(bc_epochs):
            idxs = np.random.permutation(N)
            batch_loss = 0.
            batch_len = 0
            for start in range(0, N, batch_size):
                b = idxs[start:start + batch_size]
                xb = torch.as_tensor(X_arr[b], dtype=torch.float32, device=device)
                yb = torch.as_tensor(Y_arr[b], dtype=torch.long, device=device)
                logits = model(xb)
                loss = loss_fn(logits, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()

                batch_loss += loss.item()
                batch_len += 1


            stats['train_loss'].append(batch_loss / max(batch_len, 1))

        # ------------------------
        # Evaluation
        # ------------------------
        ep_rewards = evaluate_policy(env, model, device, episodes=5)
        stats['all_episode_rewards'].append(ep_rewards)
        stats['avg_rewards'].append(float(np.mean(ep_rewards)))

        # save model
        torch.save({'model': model.state_dict()},
                   os.path.join(save_dir, f'dagger_iter{it+1}.pth'))

    # Save dataset
    header = [f's{i}' for i in range(obs_dim)] + ['action']
    rows = [list(X[i]) + [int(Y[i])] for i in range(len(Y))]
    save_csv(os.path.join(save_dir, 'dagger_agg_dataset.csv'), header, rows)

    return {'model': model, 'stats': stats}
