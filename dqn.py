import torch
import torch.nn as nn
import copy
from torch import optim
import torch.nn.functional as F
import random

# -------------------------------------------------------------------
# Q-Network
# -------------------------------------------------------------------
class QNetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_sizes=(128,128), activation=F.relu):
        super().__init__()
        self.activation = activation
        layers = []
        input_dim = obs_dim
        for h in hidden_sizes:
            layers.append(nn.Linear(input_dim, h))
            input_dim = h
        layers.append(nn.Linear(input_dim, action_dim))
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.activation(x)
        return x
    

class DQNAgent:
    def __init__(self, obs_dim, action_dim, device='cpu', **kwargs):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.device = torch.device(device)

        self.gamma = kwargs.get('gamma', 0.99)
        self.lr = kwargs.get('lr', 1e-3)
        self.batch_size = kwargs.get('batch_size', 64)
        self.target_update_freq = kwargs.get('target_update_freq', 1000)
        self.eps_start = kwargs.get('eps_start', 1.0)
        self.eps_end = kwargs.get('eps_end', 0.05)
        self.eps_decay_steps = kwargs.get('eps_decay_steps', 50000)
        self.double_dqn = kwargs.get('double_dqn', True)
        self.clip_grad = kwargs.get('clip_grad', None)

        self.policy_net = QNetwork(obs_dim, action_dim).to(self.device)
        self.target_net = copy.deepcopy(self.policy_net).to(self.device)
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=self.lr)
        self.steps_done = 0

    def epsilon(self):
        return self.eps_end + (self.eps_start - self.eps_end) * \
               max(0.0, (1 - min(self.steps_done, self.eps_decay_steps) / float(self.eps_decay_steps)))

    def select_action(self, state, eval_mode=False):
        eps_threshold = self.epsilon()
        if eval_mode or random.random() > eps_threshold:
            with torch.no_grad():
                state_v = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(self.device)
                qvals = self.policy_net(state_v)
                return int(torch.argmax(qvals, dim=1).item())
        else:
            return random.randrange(self.action_dim)

    def learn(self, replay_buffer):
        if len(replay_buffer) < self.batch_size:
            return None
        states, actions, rewards, next_states, dones = replay_buffer.sample(self.batch_size)
        states, actions = states.to(self.device), actions.to(self.device)
        rewards, next_states, dones = rewards.to(self.device), next_states.to(self.device), dones.to(self.device)

        q_values = self.policy_net(states).gather(1, actions)

        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                next_q = self.target_net(next_states).gather(1, next_actions)
            else:
                next_q = self.target_net(next_states).max(1, keepdim=True)[0]

            target_q = rewards + (1 - dones) * (self.gamma * next_q)

        loss = F.mse_loss(q_values, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        if self.clip_grad:
            nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.clip_grad)
        self.optimizer.step()
        return loss.item()

    def update_target(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def save(self, path):
        data = {
            'policy_state_dict': self.policy_net.state_dict(),
            'target_state_dict': self.target_net.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'steps_done': self.steps_done,
        }
        torch.save(data, path)

    def load(self, path, map_location=None):
        data = torch.load(path, map_location=map_location)
        self.policy_net.load_state_dict(data['policy_state_dict'])
        self.target_net.load_state_dict(data.get('target_state_dict', data['policy_state_dict']))
        self.optimizer.load_state_dict(data.get('optimizer_state_dict', self.optimizer.state_dict()))
        self.steps_done = int(data.get('steps_done', 0))

