"""
CartPole DQN - Deep Q-Network

Alternative algorithm for discrete action spaces.
DQN learns a Q-function Q(s,a) that estimates the value of taking action a in state s.

Key concepts:
- Experience replay: Store and sample past transitions
- Target network: Stabilize learning with a slowly-updating target
- Epsilon-greedy exploration: Balance exploration vs exploitation

This is simpler than PPO but works well for discrete action problems like CartPole.
"""

import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
import matplotlib.pyplot as plt


class DQNNetwork(nn.Module):
    """Simple Q-network that maps states to Q-values for each action."""

    def __init__(self, obs_dim, action_dim, hidden_dim=128):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x):
        """Returns Q-values for each action."""
        return self.network(x)


class ReplayBuffer:
    """Experience replay buffer for storing and sampling transitions."""

    def __init__(self, capacity=10000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        """Add a transition to the buffer."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """Sample a batch of transitions."""
        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, dones = zip(*batch)

        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


def train_dqn(
    env_name="CartPole-v1",
    total_timesteps=50000,
    buffer_size=10000,
    batch_size=64,
    lr=1e-3,
    gamma=0.99,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay=0.995,
    target_update_freq=500,
    learning_starts=1000,
    seed=42,
):
    """
    Train DQN agent on CartPole.

    Args:
        env_name: Gymnasium environment name
        total_timesteps: Total training steps
        buffer_size: Replay buffer capacity
        batch_size: Minibatch size for SGD
        lr: Learning rate
        gamma: Discount factor
        epsilon_start: Initial exploration rate
        epsilon_end: Final exploration rate
        epsilon_decay: Epsilon decay rate per episode
        target_update_freq: Steps between target network updates
        learning_starts: Steps before starting training
        seed: Random seed
    """

    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Create environment
    env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Create networks
    q_network = DQNNetwork(obs_dim, action_dim)
    target_network = DQNNetwork(obs_dim, action_dim)
    target_network.load_state_dict(q_network.state_dict())

    optimizer = optim.Adam(q_network.parameters(), lr=lr)

    # Replay buffer
    replay_buffer = ReplayBuffer(buffer_size)

    # Tracking
    episode_rewards = []
    episode_lengths = []
    losses = []

    epsilon = epsilon_start
    global_step = 0
    episode_reward = 0
    episode_length = 0

    obs, _ = env.reset(seed=seed)

    print(f"Training DQN on {env_name}")
    print(f"Observation dim: {obs_dim}, Action dim: {action_dim}")
    print("-" * 60)

    while global_step < total_timesteps:
        global_step += 1

        # Epsilon-greedy action selection
        if random.random() < epsilon:
            action = env.action_space.sample()  # Explore
        else:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                q_values = q_network(obs_tensor)
                action = q_values.argmax(dim=1).item()  # Exploit

        # Step environment
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Store transition
        replay_buffer.push(obs, action, reward, next_obs, done)

        obs = next_obs
        episode_reward += reward
        episode_length += 1

        # Train if enough samples
        if global_step > learning_starts and len(replay_buffer) >= batch_size:
            # Sample batch
            states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

            states = torch.FloatTensor(states)
            actions = torch.LongTensor(actions)
            rewards = torch.FloatTensor(rewards)
            next_states = torch.FloatTensor(next_states)
            dones = torch.FloatTensor(dones)

            # Compute current Q values
            current_q_values = q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

            # Compute target Q values
            with torch.no_grad():
                next_q_values = target_network(next_states).max(dim=1)[0]
                target_q_values = rewards + gamma * next_q_values * (1 - dones)

            # Loss (MSE between current and target Q values)
            loss = nn.MSELoss()(current_q_values, target_q_values)

            # Optimize
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(q_network.parameters(), 10.0)
            optimizer.step()

            losses.append(loss.item())

        # Update target network
        if global_step % target_update_freq == 0:
            target_network.load_state_dict(q_network.state_dict())

        # Episode end
        if done:
            episode_rewards.append(episode_reward)
            episode_lengths.append(episode_length)

            # Decay epsilon
            epsilon = max(epsilon_end, epsilon * epsilon_decay)

            # Logging
            if len(episode_rewards) % 10 == 0:
                mean_reward = np.mean(episode_rewards[-10:])
                mean_loss = np.mean(losses[-100:]) if losses else 0
                print(f"Step {global_step:6d} | Episodes: {len(episode_rewards):4d} | "
                      f"Reward: {mean_reward:7.2f} | Epsilon: {epsilon:.3f} | Loss: {mean_loss:.4f}")

            obs, _ = env.reset()
            episode_reward = 0
            episode_length = 0

    env.close()

    return q_network, episode_rewards, episode_lengths, losses


def evaluate_agent(q_network, env_name="CartPole-v1", num_episodes=10, render=False):
    """Evaluate trained agent."""
    env = gym.make(env_name, render_mode="human" if render else None)

    episode_rewards = []

    for ep in range(num_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False

        while not done:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                q_values = q_network(obs_tensor)
                action = q_values.argmax(dim=1).item()

            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward

        episode_rewards.append(episode_reward)
        print(f"Episode {ep + 1}: {episode_reward:.1f}")

    env.close()

    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    print(f"\nMean reward: {mean_reward:.2f} ± {std_reward:.2f}")

    return episode_rewards


def plot_training_curves(episode_rewards, losses, save_path="cartpole_dqn_training.png"):
    """Plot training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Rewards
    window = 10
    if len(episode_rewards) >= window:
        smoothed_rewards = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        axes[0].plot(smoothed_rewards, label=f'Smoothed (window={window})', linewidth=2)

    axes[0].plot(episode_rewards, alpha=0.3, label='Raw')
    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Episode Reward')
    axes[0].set_title('Training Progress')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Loss
    if len(losses) > 0:
        window_loss = 100
        if len(losses) >= window_loss:
            smoothed_loss = np.convolve(losses, np.ones(window_loss)/window_loss, mode='valid')
            axes[1].plot(smoothed_loss, linewidth=2)
        else:
            axes[1].plot(losses)

        axes[1].set_xlabel('Training Step')
        axes[1].set_ylabel('TD Loss')
        axes[1].set_title('Training Loss')
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nTraining curves saved to {save_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("CartPole DQN - Deep Q-Network")
    print("=" * 60)

    # Train agent
    q_network, episode_rewards, episode_lengths, losses = train_dqn(
        total_timesteps=50000,
        learning_starts=1000,
    )

    print("\n" + "=" * 60)
    print("Training complete! Evaluating agent...")
    print("=" * 60)

    # Evaluate
    eval_rewards = evaluate_agent(q_network, num_episodes=10)

    # Plot results
    plot_training_curves(episode_rewards, losses)

    # Save model
    torch.save(q_network.state_dict(), "cartpole_dqn_agent.pt")
    print("\nModel saved to cartpole_dqn_agent.pt")

    print("\n" + "=" * 60)
    print("DQN vs PPO:")
    print("- DQN: Simpler, works well for discrete actions")
    print("- PPO: More general, works for continuous actions too")
    print("- Both are good starting points!")
    print("=" * 60)
