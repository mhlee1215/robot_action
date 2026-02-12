"""
MountainCar - Understanding Sparse Rewards and Exploration

This environment teaches important RL concepts:
- Sparse rewards: Only get reward when reaching the goal
- Long-term planning: Need to build momentum by going backwards first
- Why naive greedy policies fail

Key challenge:
The car doesn't have enough power to climb directly up the hill.
It must learn to swing back and forth to build momentum.

This demonstrates exploration vs exploitation tradeoff.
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
    """Q-network for MountainCar."""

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
        return self.network(x)


class ReplayBuffer:
    """Experience replay buffer."""

    def __init__(self, capacity=50000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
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


def train_mountaincar_dqn(
    total_timesteps=100000,
    buffer_size=50000,
    batch_size=128,
    lr=1e-3,
    gamma=0.99,
    epsilon_start=1.0,
    epsilon_end=0.01,
    epsilon_decay_steps=50000,  # Linear decay over steps
    target_update_freq=1000,
    learning_starts=1000,
    seed=42,
):
    """
    Train DQN on MountainCar-v0.

    Note: Uses linear epsilon decay instead of exponential because
    MountainCar needs sustained exploration to discover the solution.
    """

    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Create environment
    env = gym.make("MountainCar-v0")
    obs_dim = env.observation_space.shape[0]  # 2: position, velocity
    action_dim = env.action_space.n  # 3: left, neutral, right

    # Networks
    q_network = DQNNetwork(obs_dim, action_dim)
    target_network = DQNNetwork(obs_dim, action_dim)
    target_network.load_state_dict(q_network.state_dict())

    optimizer = optim.Adam(q_network.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_size)

    # Tracking
    episode_rewards = []
    episode_lengths = []
    successful_episodes = 0
    losses = []

    epsilon = epsilon_start
    global_step = 0
    episode_reward = 0
    episode_length = 0

    obs, _ = env.reset(seed=seed)

    print("Training DQN on MountainCar-v0")
    print("Challenge: Sparse rewards - only get reward when reaching goal!")
    print(f"Observation dim: {obs_dim} (position, velocity)")
    print(f"Action dim: {action_dim} (left, neutral, right)")
    print("-" * 60)

    while global_step < total_timesteps:
        global_step += 1

        # Linear epsilon decay (better for sparse rewards)
        epsilon = max(
            epsilon_end,
            epsilon_start - (epsilon_start - epsilon_end) * (global_step / epsilon_decay_steps)
        )

        # Epsilon-greedy action
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                q_values = q_network(obs_tensor)
                action = q_values.argmax(dim=1).item()

        # Step
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        # Reward shaping: Small bonus for height (helps exploration)
        # Original reward is -1 per step until goal
        # We add a small bonus based on position to encourage climbing
        position = next_obs[0]
        shaped_reward = reward + abs(position + 0.5) * 0.1  # Bonus for being higher

        replay_buffer.push(obs, action, shaped_reward, next_obs, done)

        obs = next_obs
        episode_reward += reward  # Track original reward
        episode_length += 1

        # Train
        if global_step > learning_starts and len(replay_buffer) >= batch_size:
            states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)

            states = torch.FloatTensor(states)
            actions = torch.LongTensor(actions)
            rewards = torch.FloatTensor(rewards)
            next_states = torch.FloatTensor(next_states)
            dones = torch.FloatTensor(dones)

            current_q = q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                next_q = target_network(next_states).max(dim=1)[0]
                target_q = rewards + gamma * next_q * (1 - dones)

            loss = nn.MSELoss()(current_q, target_q)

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

            # Check if successful (reached goal)
            if position >= 0.5:
                successful_episodes += 1

            # Logging
            if len(episode_rewards) % 10 == 0:
                mean_reward = np.mean(episode_rewards[-10:])
                mean_length = np.mean(episode_lengths[-10:])
                success_rate = successful_episodes / len(episode_rewards) * 100
                mean_loss = np.mean(losses[-100:]) if losses else 0

                print(f"Step {global_step:6d} | Episodes: {len(episode_rewards):4d} | "
                      f"Reward: {mean_reward:7.1f} | Length: {mean_length:6.1f} | "
                      f"Success: {success_rate:5.1f}% | ε: {epsilon:.3f}")

            obs, _ = env.reset()
            episode_reward = 0
            episode_length = 0

    env.close()

    print(f"\nFinal success rate: {successful_episodes / len(episode_rewards) * 100:.1f}%")

    return q_network, episode_rewards, episode_lengths, losses


def evaluate_agent(q_network, num_episodes=10, render=False):
    """Evaluate trained agent on MountainCar."""
    env = gym.make("MountainCar-v0", render_mode="human" if render else None)

    episode_rewards = []
    episode_lengths = []
    successes = 0

    for ep in range(num_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        episode_length = 0
        done = False

        while not done:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                q_values = q_network(obs_tensor)
                action = q_values.argmax(dim=1).item()

            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            episode_length += 1

        episode_rewards.append(episode_reward)
        episode_lengths.append(episode_length)

        if obs[0] >= 0.5:
            successes += 1
            print(f"Episode {ep + 1}: SUCCESS in {episode_length} steps")
        else:
            print(f"Episode {ep + 1}: Failed ({episode_length} steps)")

    env.close()

    print(f"\nSuccess rate: {successes}/{num_episodes}")
    print(f"Mean reward: {np.mean(episode_rewards):.2f}")
    print(f"Mean length: {np.mean(episode_lengths):.1f}")

    return episode_rewards


def visualize_policy(q_network, save_path="mountaincar_policy.png"):
    """Visualize the learned policy in position-velocity space."""

    # Create grid
    positions = np.linspace(-1.2, 0.6, 50)
    velocities = np.linspace(-0.07, 0.07, 50)

    action_map = np.zeros((len(velocities), len(positions)))
    value_map = np.zeros((len(velocities), len(positions)))

    for i, vel in enumerate(velocities):
        for j, pos in enumerate(positions):
            state = torch.FloatTensor([[pos, vel]])
            with torch.no_grad():
                q_values = q_network(state)
                action = q_values.argmax().item()
                value = q_values.max().item()

            action_map[i, j] = action
            value_map[i, j] = value

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Action map
    im1 = axes[0].imshow(action_map, extent=[-1.2, 0.6, -0.07, 0.07],
                         origin='lower', aspect='auto', cmap='viridis')
    axes[0].set_xlabel('Position')
    axes[0].set_ylabel('Velocity')
    axes[0].set_title('Learned Policy (0=Left, 1=Neutral, 2=Right)')
    axes[0].axvline(x=0.5, color='red', linestyle='--', label='Goal')
    axes[0].legend()
    plt.colorbar(im1, ax=axes[0], label='Action')

    # Value map
    im2 = axes[1].imshow(value_map, extent=[-1.2, 0.6, -0.07, 0.07],
                         origin='lower', aspect='auto', cmap='hot')
    axes[1].set_xlabel('Position')
    axes[1].set_ylabel('Velocity')
    axes[1].set_title('State Value Function')
    axes[1].axvline(x=0.5, color='cyan', linestyle='--', label='Goal')
    axes[1].legend()
    plt.colorbar(im2, ax=axes[1], label='Value')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nPolicy visualization saved to {save_path}")


def plot_training_curves(episode_rewards, episode_lengths, save_path="mountaincar_training.png"):
    """Plot training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Rewards
    window = 10
    if len(episode_rewards) >= window:
        smoothed = np.convolve(episode_rewards, np.ones(window)/window, mode='valid')
        axes[0].plot(smoothed, linewidth=2)
    else:
        axes[0].plot(episode_rewards)

    axes[0].set_xlabel('Episode')
    axes[0].set_ylabel('Episode Reward')
    axes[0].set_title('Training Progress (Sparse Rewards!)')
    axes[0].grid(True, alpha=0.3)
    axes[0].axhline(y=-110, color='r', linestyle='--', label='Success threshold')
    axes[0].legend()

    # Episode length
    if len(episode_lengths) >= window:
        smoothed = np.convolve(episode_lengths, np.ones(window)/window, mode='valid')
        axes[1].plot(smoothed, linewidth=2)
    else:
        axes[1].plot(episode_lengths)

    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Episode Length')
    axes[1].set_title('Steps to Completion')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Training curves saved to {save_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("MountainCar - Sparse Rewards Challenge")
    print("=" * 60)
    print("\nKey learning points:")
    print("1. Sparse rewards make learning harder")
    print("2. Need good exploration strategy")
    print("3. Reward shaping can help (but changes the problem)")
    print("4. Why greedy policies fail: need to go backwards first!")
    print("=" * 60)

    # Train
    q_network, episode_rewards, episode_lengths, losses = train_mountaincar_dqn(
        total_timesteps=100000,
        epsilon_decay_steps=50000,
    )

    print("\n" + "=" * 60)
    print("Training complete! Evaluating...")
    print("=" * 60)

    # Evaluate
    eval_rewards = evaluate_agent(q_network, num_episodes=10)

    # Visualize
    plot_training_curves(episode_rewards, episode_lengths)
    visualize_policy(q_network)

    # Save
    torch.save(q_network.state_dict(), "mountaincar_dqn_agent.pt")
    print("\nModel saved to mountaincar_dqn_agent.pt")

    print("\n" + "=" * 60)
    print("Takeaways:")
    print("- MountainCar is harder than CartPole due to sparse rewards")
    print("- Exploration is critical!")
    print("- Try removing reward shaping to see how much harder it gets")
    print("- Next: Try PPO or LunarLander for more complex tasks")
    print("=" * 60)
