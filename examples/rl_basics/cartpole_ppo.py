"""
CartPole PPO - The "MNIST of RL"

This is a minimal PPO implementation for CartPole-v1 following CleanRL philosophy:
- One file, minimal abstractions
- Code mirrors the equations
- Easy to debug and modify

Environment:
- State space: 4D (position, velocity, angle, angular velocity)
- Action space: 2 (left / right)
- Goal: Balance pole for 500 steps

Based on the RL beginner guide, this is the recommended first RL environment.
"""

import gymnasium as gym
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.distributions import Categorical
import matplotlib.pyplot as plt


class PPOAgent(nn.Module):
    """Simple PPO agent with actor-critic architecture."""

    def __init__(self, obs_dim, action_dim, hidden_dim=64):
        super().__init__()

        # Shared features
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )

        # Actor head (policy)
        self.actor = nn.Linear(hidden_dim, action_dim)

        # Critic head (value function)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        """Forward pass returns both action logits and value estimate."""
        features = self.shared(x)
        action_logits = self.actor(features)
        value = self.critic(features)
        return action_logits, value

    def get_action(self, obs, deterministic=False):
        """Sample action from policy."""
        logits, value = self.forward(obs)
        dist = Categorical(logits=logits)

        if deterministic:
            action = torch.argmax(logits, dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, value, entropy


def compute_gae(rewards, values, dones, gamma=0.99, gae_lambda=0.95):
    """
    Compute Generalized Advantage Estimation (GAE).

    GAE balances bias-variance tradeoff in advantage estimation.
    """
    advantages = []
    gae = 0

    # Work backwards from the end of the episode
    for t in reversed(range(len(rewards))):
        if t == len(rewards) - 1:
            next_value = 0
        else:
            next_value = values[t + 1]

        # TD error: δ_t = r_t + γ * V(s_{t+1}) - V(s_t)
        delta = rewards[t] + gamma * next_value * (1 - dones[t]) - values[t]

        # GAE: A_t = δ_t + γ * λ * A_{t+1}
        gae = delta + gamma * gae_lambda * (1 - dones[t]) * gae
        advantages.insert(0, gae)

    advantages = torch.tensor(advantages, dtype=torch.float32)
    returns = advantages + torch.tensor(values, dtype=torch.float32)

    return advantages, returns


def train_ppo(
    env_name="CartPole-v1",
    total_timesteps=50000,
    steps_per_rollout=2048,
    num_epochs=10,
    batch_size=64,
    lr=3e-4,
    gamma=0.99,
    gae_lambda=0.95,
    clip_epsilon=0.2,
    value_coef=0.5,
    entropy_coef=0.01,
    seed=42,
):
    """
    Train PPO agent on CartPole.

    Args:
        env_name: Gymnasium environment name
        total_timesteps: Total training steps
        steps_per_rollout: Steps to collect before each update
        num_epochs: Number of optimization epochs per rollout
        batch_size: Minibatch size for SGD
        lr: Learning rate
        gamma: Discount factor
        gae_lambda: GAE lambda parameter
        clip_epsilon: PPO clipping parameter
        value_coef: Value loss coefficient
        entropy_coef: Entropy bonus coefficient
        seed: Random seed
    """

    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create environment
    env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    # Create agent
    agent = PPOAgent(obs_dim, action_dim)
    optimizer = optim.Adam(agent.parameters(), lr=lr)

    # Tracking
    episode_rewards = []
    episode_lengths = []
    global_step = 0

    obs, _ = env.reset(seed=seed)
    episode_reward = 0
    episode_length = 0

    print(f"Training PPO on {env_name}")
    print(f"Observation dim: {obs_dim}, Action dim: {action_dim}")
    print("-" * 60)

    while global_step < total_timesteps:
        # Collect rollout
        rollout_obs = []
        rollout_actions = []
        rollout_log_probs = []
        rollout_values = []
        rollout_rewards = []
        rollout_dones = []

        for _ in range(steps_per_rollout):
            global_step += 1

            # Get action from policy
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                action, log_prob, value, _ = agent.get_action(obs_tensor)

            action = action.item()

            # Store transition
            rollout_obs.append(obs)
            rollout_actions.append(action)
            rollout_log_probs.append(log_prob.item())
            rollout_values.append(value.item())

            # Step environment
            obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            rollout_rewards.append(reward)
            rollout_dones.append(done)

            episode_reward += reward
            episode_length += 1

            if done:
                episode_rewards.append(episode_reward)
                episode_lengths.append(episode_length)

                obs, _ = env.reset()
                episode_reward = 0
                episode_length = 0

            if global_step >= total_timesteps:
                break

        # Compute advantages and returns
        advantages, returns = compute_gae(
            rollout_rewards, rollout_values, rollout_dones, gamma, gae_lambda
        )

        # Normalize advantages (helps stability)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # Convert to tensors
        rollout_obs = torch.FloatTensor(np.array(rollout_obs))
        rollout_actions = torch.LongTensor(rollout_actions)
        rollout_log_probs = torch.FloatTensor(rollout_log_probs)

        # PPO update
        for epoch in range(num_epochs):
            # Shuffle data
            indices = torch.randperm(len(rollout_obs))

            for start in range(0, len(rollout_obs), batch_size):
                end = start + batch_size
                batch_indices = indices[start:end]

                batch_obs = rollout_obs[batch_indices]
                batch_actions = rollout_actions[batch_indices]
                batch_old_log_probs = rollout_log_probs[batch_indices]
                batch_advantages = advantages[batch_indices]
                batch_returns = returns[batch_indices]

                # Forward pass
                logits, values = agent(batch_obs)
                dist = Categorical(logits=logits)

                new_log_probs = dist.log_prob(batch_actions)
                entropy = dist.entropy().mean()

                # PPO policy loss with clipping
                ratio = torch.exp(new_log_probs - batch_old_log_probs)
                surr1 = ratio * batch_advantages
                surr2 = torch.clamp(ratio, 1 - clip_epsilon, 1 + clip_epsilon) * batch_advantages
                policy_loss = -torch.min(surr1, surr2).mean()

                # Value loss (MSE)
                value_loss = ((values.squeeze() - batch_returns) ** 2).mean()

                # Total loss
                loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

                # Optimize
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        # Logging
        if len(episode_rewards) > 0:
            mean_reward = np.mean(episode_rewards[-10:])
            mean_length = np.mean(episode_lengths[-10:])
            print(f"Step {global_step:6d} | Episodes: {len(episode_rewards):4d} | "
                  f"Reward: {mean_reward:7.2f} | Length: {mean_length:6.1f}")

    env.close()

    return agent, episode_rewards, episode_lengths


def evaluate_agent(agent, env_name="CartPole-v1", num_episodes=10, render=False):
    """Evaluate trained agent."""
    env = gym.make(env_name, render_mode="human" if render else None)

    episode_rewards = []

    for ep in range(num_episodes):
        obs, _ = env.reset()
        episode_reward = 0
        done = False

        while not done:
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            with torch.no_grad():
                action, _, _, _ = agent.get_action(obs_tensor, deterministic=True)

            obs, reward, terminated, truncated, _ = env.step(action.item())
            done = terminated or truncated
            episode_reward += reward

        episode_rewards.append(episode_reward)
        print(f"Episode {ep + 1}: {episode_reward:.1f}")

    env.close()

    mean_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    print(f"\nMean reward: {mean_reward:.2f} ± {std_reward:.2f}")

    return episode_rewards


def plot_training_curves(episode_rewards, episode_lengths, save_path="cartpole_ppo_training.png"):
    """Plot training curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Smooth curves with moving average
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

    if len(episode_lengths) >= window:
        smoothed_lengths = np.convolve(episode_lengths, np.ones(window)/window, mode='valid')
        axes[1].plot(smoothed_lengths, linewidth=2)
    else:
        axes[1].plot(episode_lengths)

    axes[1].set_xlabel('Episode')
    axes[1].set_ylabel('Episode Length')
    axes[1].set_title('Episode Length Over Time')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\nTraining curves saved to {save_path}")


if __name__ == "__main__":
    print("=" * 60)
    print("CartPole PPO - The 'MNIST of RL'")
    print("=" * 60)

    # Train agent
    agent, episode_rewards, episode_lengths = train_ppo(
        total_timesteps=50000,
        steps_per_rollout=2048,
    )

    print("\n" + "=" * 60)
    print("Training complete! Evaluating agent...")
    print("=" * 60)

    # Evaluate
    eval_rewards = evaluate_agent(agent, num_episodes=10)

    # Plot results
    plot_training_curves(episode_rewards, episode_lengths)

    # Save model
    torch.save(agent.state_dict(), "cartpole_ppo_agent.pt")
    print("\nModel saved to cartpole_ppo_agent.pt")

    print("\n" + "=" * 60)
    print("Next steps:")
    print("1. Try modifying hyperparameters (lr, clip_epsilon, etc.)")
    print("2. Experiment with different network architectures")
    print("3. Move to LunarLander or MountainCar for harder challenges")
    print("=" * 60)
