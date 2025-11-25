import torch
import torch.nn as nn
import copy
from torch import optim
import torch.nn.functional as F
import random
import gymnasium as gym
import numpy as np
import os
import time

# --- Configuration ---
# NOTE: Acrobot is a difficult environment and may require more timesteps (e.g., 500,000)
# to achieve high performance. This setup is for demonstration/quick runs.
ENV_NAME = 'Acrobot-v1'
PATH_TO_SAVE_DQN = 'dnq_final_ckpt.pth'
TOTAL_TIMESTEPS = 50000
REPLAY_CAPACITY = 10000
START_STEPS = 1000 # Collect random data before learning
LOG_FREQ = 1000 # Log progress every 1,000 steps

# ======================================================
# Q-Network Definition
# ======================================================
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

# ======================================================
# DQN Agent Definition
# ======================================================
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
                # state is typically a numpy array here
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


# ======================================================
# Replay Buffer Definition
# ======================================================
class ReplayBuffer:
    def __init__(self, capacity):
        self.capacity = capacity
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        """Saves a transition, ensuring state/next_state are NumPy arrays."""
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        
        # Store as NumPy arrays to avoid the slow list-of-arrays conversion warning
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        
        # Convert list of tuples into tuples of NumPy arrays, then convert to tensors
        states, actions, rewards, next_states, dones = zip(*batch)
        
        # Concatenate NumPy arrays for faster tensor conversion
        states_t = torch.tensor(np.array(states), dtype=torch.float32)
        actions_t = torch.tensor(actions, dtype=torch.long).unsqueeze(1)
        rewards_t = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        next_states_t = torch.tensor(np.array(next_states), dtype=torch.float32)
        dones_t = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)
        
        return states_t, actions_t, rewards_t, next_states_t, dones_t

    def __len__(self):
        return len(self.buffer)


# ======================================================
# Training Function
# ======================================================
def train_and_save_dqn():
    # Setup environment, dimensions, and buffer
    env = gym.make(ENV_NAME)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n
    
    agent = DQNAgent(obs_dim, action_dim, device='cpu', 
                     gamma=0.99, lr=1e-3, batch_size=64, 
                     target_update_freq=500, eps_decay_steps=50000)
    
    replay_buffer = ReplayBuffer(REPLAY_CAPACITY)
    
    print("="*60)
    print(f"Starting DQN training on {ENV_NAME} for {TOTAL_TIMESTEPS} steps.")
    print(f"Model will be saved to: {PATH_TO_SAVE_DQN}")
    print("="*60)
    
    # --- Training Loop ---
    obs, _ = env.reset()
    episode_reward = 0.0
    loss = 0.0 # Initialize loss for logging
    episode_count = 0
    
    for t in range(1, TOTAL_TIMESTEPS + 1):
        # 1. Select Action
        if t < START_STEPS:
            action = env.action_space.sample()
        else:
            agent.steps_done = t
            action = agent.select_action(obs)
            
        # 2. Interact with Environment
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        # Acrobot uses negative rewards, so we encourage the agent to end the episode quickly.
        episode_reward += reward

        # 3. Store Transition in Replay Buffer
        # obs and next_obs are NumPy arrays from gym
        replay_buffer.push(obs, action, reward, next_obs, done)
        
        obs = next_obs

        # 4. Learn from Buffer (only after collecting enough initial data)
        if t >= START_STEPS:
            current_loss = agent.learn(replay_buffer)
            if current_loss is not None:
                loss = current_loss
            
            # 5. Update Target Network
            if t % agent.target_update_freq == 0:
                agent.update_target()
        
        # --- PROGRESS LOGGING ---
        if t % LOG_FREQ == 0 and t >= START_STEPS:
            print(f"  [Progress] Step {t}/{TOTAL_TIMESTEPS} | Avg Loss (last batch): {loss:.4f} | Epsilon: {agent.epsilon():.3f} | Buffer Size: {len(replay_buffer)}")

        # 6. Episode Reset (and logging)
        if done:
            episode_count += 1
            if t >= START_STEPS:
                 # Log detailed summary at episode end
                print(f"--- Episode {episode_count} Finished @ Step {t} ---")
                print(f"  Total Reward: {episode_reward:.2f}")
                print(f"  Epsilon: {agent.epsilon():.3f}")
                print("-" * 35)

            # Reset for next episode
            obs, _ = env.reset()
            episode_reward = 0.0

    env.close()
    
    # --- Save Final Model ---
    agent.save(PATH_TO_SAVE_DQN)
    print("\n" + "="*50)
    print(f"SUCCESS: Training complete. Final model saved to: {os.path.abspath(PATH_TO_SAVE_DQN)}")
    print("="*50)

if __name__ == '__main__':
    # Fix the random seed for reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    train_and_save_dqn()