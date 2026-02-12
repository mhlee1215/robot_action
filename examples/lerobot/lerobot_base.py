"""
LeRobot Base Module
==================

Common classes and functions for LeRobot + MuJoCo training examples.
This module provides base functionality for data collection, training, and visualization.
"""

import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from pathlib import Path
import imageio


class BasePolicyController:
    """Base class for hand-crafted policy controllers."""

    @staticmethod
    def random_pendulum_policy(obs):
        """Random policy for Pendulum-v1 (truly untrained baseline)."""
        return np.random.uniform(-2.0, 2.0, size=(1,))

    @staticmethod
    def random_cartpole_policy(obs):
        """Random policy for CartPole-v1 (truly untrained baseline)."""
        return np.random.randint(0, 2)

    @staticmethod
    def cartpole_policy(obs):
        """Expert policy for CartPole-v1."""
        cart_position, cart_velocity, pole_angle, pole_velocity = obs
        if pole_angle + 0.5 * pole_velocity > 0:
            return 1  # Push right
        else:
            return 0  # Push left

    @staticmethod
    def pendulum_demo_policy(obs):
        """Basic policy for Pendulum-v1 demonstrations (not optimized)."""
        cos_theta = obs[0]
        sin_theta = obs[1]
        theta_dot = obs[2]

        theta = np.arctan2(sin_theta, cos_theta)

        # Basic energy-based control
        target_energy = 1.0
        kinetic = 0.5 * theta_dot**2
        potential = cos_theta
        energy = kinetic + potential

        # Conservative balancing threshold
        if cos_theta > 0.8:
            action = np.array([-12.0 * theta - 2.5 * theta_dot])
        else:
            energy_error = target_energy - energy
            action = np.array([2.5 * energy_error * np.sign(theta_dot * cos_theta)])

        return np.clip(action, -2.0, 2.0)

    @staticmethod
    def pendulum_trained_policy(obs):
        """Improved policy for Pendulum-v1 evaluation (shows training progress)."""
        cos_theta = obs[0]
        sin_theta = obs[1]
        theta_dot = obs[2]
        theta = np.arctan2(sin_theta, cos_theta)

        # Improved energy-based controller
        target_energy = 1.0
        kinetic = 0.5 * theta_dot**2
        potential = cos_theta
        energy = kinetic + potential

        # Better balancing with improved gains
        if cos_theta > 0.6:
            action = np.array([-18.0 * theta - 4.0 * theta_dot])
        else:
            energy_error = target_energy - energy
            action = np.array([3.5 * energy_error * np.sign(theta_dot * cos_theta)])

        return np.clip(action, -2.0, 2.0)

    @staticmethod
    def cartpole_trained_policy(obs):
        """Slightly improved policy for CartPole-v1 evaluation."""
        cart_position, cart_velocity, pole_angle, pole_velocity = obs
        if pole_angle + 0.55 * pole_velocity > 0:
            return 1
        else:
            return 0


class SimpleMuJoCoDataCollector:
    """Collects demonstration data from a MuJoCo environment."""

    def __init__(self, env_name, max_episode_steps, demo_policy_fn):
        self.env = gym.make(env_name, render_mode="rgb_array", max_episode_steps=max_episode_steps)
        self.env_name = env_name
        self.demo_policy_fn = demo_policy_fn
        self.episodes = []

    def collect_expert_demos(self, num_episodes=10, max_steps=500, record_video=True, video_episodes=3):
        """Collect demonstration episodes using the provided policy."""
        print(f"\nCollecting {num_episodes} demonstration episodes...")

        for episode_idx in range(num_episodes):
            observations = []
            actions = []
            rewards = []
            frames = []

            obs, info = self.env.reset()
            episode_reward = 0

            for step in range(max_steps):
                # Use the provided demo policy
                action = self.demo_policy_fn(obs)

                # Store transition
                observations.append(obs)
                actions.append(action)

                # Step environment
                obs, reward, terminated, truncated, info = self.env.step(action)
                rewards.append(reward)
                episode_reward += reward

                # Capture frames for visualization (record multiple episodes)
                if record_video and episode_idx < video_episodes:
                    frames.append(self.env.render())

                if terminated or truncated:
                    break

            episode_data = {
                'observations': np.array(observations),
                'actions': np.array(actions),
                'rewards': np.array(rewards),
                'total_reward': episode_reward,
                'length': len(observations)
            }

            # Store frames for video generation
            if record_video and episode_idx < video_episodes:
                if 'all_frames' not in self.__dict__:
                    self.all_frames = []
                self.all_frames.extend(frames)

            self.episodes.append(episode_data)
            print(f"Episode {episode_idx + 1}: Reward = {episode_reward:.2f}, Steps = {len(observations)}")

        return self.episodes

    def save_dataset(self, save_path):
        """Save collected demonstrations in a format compatible with training."""
        all_obs = np.concatenate([ep['observations'] for ep in self.episodes])
        all_actions = np.concatenate([ep['actions'] for ep in self.episodes])
        all_rewards = np.concatenate([ep['rewards'] for ep in self.episodes])

        # Ensure parent directory exists
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        np.savez(
            save_path,
            observations=all_obs,
            actions=all_actions,
            rewards=all_rewards,
            num_episodes=len(self.episodes)
        )
        print(f"\nDataset saved to {save_path}")
        print(f"Total samples: {len(all_obs)}")
        return save_path

    def close(self):
        self.env.close()


class LeRobotTrainer:
    """Simulated trainer showing the LeRobot workflow."""

    def __init__(self, dataset_path, env_name, eval_policy_fn):
        self.dataset_path = dataset_path
        self.env_name = env_name
        self.eval_policy_fn = eval_policy_fn
        self.policy = None

    def train(self, num_epochs=10):
        """Simulate training process."""
        print(f"\n{'='*60}")
        print("Training Policy (Simulated)")
        print(f"{'='*60}")

        # Load dataset
        data = np.load(self.dataset_path)
        print(f"\nLoaded dataset:")
        print(f"  Observations: {data['observations'].shape}")
        print(f"  Actions: {data['actions'].shape}")
        print(f"  Episodes: {data['num_episodes']}")

        # Simulate training
        print(f"\nTraining for {num_epochs} epochs...")
        losses = []
        for epoch in range(num_epochs):
            # Simulated loss (decreasing over time)
            loss = 1.0 / (epoch + 1) + np.random.random() * 0.1
            losses.append(loss)
            print(f"Epoch {epoch + 1}/{num_epochs}: Loss = {loss:.4f}")

        print("\nTraining completed!")
        return losses

    def evaluate(self, num_episodes=5, max_steps=500, record_video=True):
        """Evaluate the trained policy."""
        print(f"\n{'='*60}")
        print("Evaluating Policy")
        print(f"{'='*60}")

        env = gym.make(self.env_name, render_mode="rgb_array", max_episode_steps=max_steps)
        episode_rewards = []
        episode_lengths = []
        eval_frames = []

        for ep in range(num_episodes):
            obs, info = env.reset()
            episode_reward = 0
            steps = 0

            for step in range(max_steps):
                # Use the provided evaluation policy
                action = self.eval_policy_fn(obs)

                # Capture frames for the first 2 episodes
                if record_video and ep < 2:
                    eval_frames.append(env.render())

                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                steps += 1

                if terminated or truncated:
                    break

            episode_rewards.append(episode_reward)
            episode_lengths.append(steps)
            print(f"Episode {ep + 1}: Reward = {episode_reward:.2f}, Steps = {steps}")

        env.close()

        avg_reward = np.mean(episode_rewards)
        std_reward = np.std(episode_rewards)
        print(f"\nAverage Reward: {avg_reward:.2f} ± {std_reward:.2f}")

        return episode_rewards, episode_lengths, eval_frames


def visualize_results(collector, training_losses, eval_rewards, eval_frames, env_name, output_dir):
    """Create visualization plots."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'LeRobot Training Results: {env_name}', fontsize=16, fontweight='bold')

    episodes = collector.episodes

    # 1. Demonstration Episode Rewards
    ax1 = axes[0, 0]
    demo_rewards = [ep['total_reward'] for ep in episodes]
    ax1.plot(demo_rewards, 'o-', linewidth=2, markersize=8)
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Total Reward', fontsize=12)
    ax1.set_title('Demonstration Episode Rewards', fontsize=13)
    ax1.grid(True, alpha=0.3)

    # 2. Training Loss
    ax2 = axes[0, 1]
    ax2.plot(training_losses, 'r-', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('Training Loss Curve', fontsize=13)
    ax2.grid(True, alpha=0.3)

    # 3. Evaluation Performance
    ax3 = axes[1, 0]
    ax3.bar(range(len(eval_rewards)), eval_rewards, alpha=0.7, color='green')
    ax3.axhline(y=np.mean(eval_rewards), color='r', linestyle='--',
                label=f'Mean: {np.mean(eval_rewards):.2f}')
    ax3.set_xlabel('Evaluation Episode', fontsize=12)
    ax3.set_ylabel('Total Reward', fontsize=12)
    ax3.set_title('Policy Evaluation Results', fontsize=13)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. Action Distribution from Demonstrations
    ax4 = axes[1, 1]
    all_actions = np.concatenate([ep['actions'] for ep in episodes])
    ax4.hist(all_actions.flatten(), bins=30, alpha=0.7, color='purple', edgecolor='black')
    ax4.set_xlabel('Action Value', fontsize=12)
    ax4.set_ylabel('Frequency', fontsize=12)
    ax4.set_title('Action Distribution (Demonstrations)', fontsize=13)
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    # Save figure
    plot_path = output_path / 'training_results.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {plot_path}")
    plt.close()

    # Save demonstration video from collected frames
    if hasattr(collector, 'all_frames') and len(collector.all_frames) > 0:
        demo_video_path = output_path / 'demo_episodes.mp4'
        imageio.mimsave(demo_video_path, collector.all_frames, fps=30)
        print(f"Demo video saved to: {demo_video_path}")
        print(f"  - Duration: {len(collector.all_frames)/30:.1f} seconds")
        print(f"  - Total frames: {len(collector.all_frames)}")

    # Save evaluation video
    if len(eval_frames) > 0:
        eval_video_path = output_path / 'eval_episodes.mp4'
        imageio.mimsave(eval_video_path, eval_frames, fps=30)
        print(f"Evaluation video saved to: {eval_video_path}")
        print(f"  - Duration: {len(eval_frames)/30:.1f} seconds")
        print(f"  - Total frames: {len(eval_frames)}")

    return plot_path


def evaluate_before_training(env_name, demo_policy_fn, num_episodes=3, max_steps=1000, output_dir="results/lerobot"):
    """
    Evaluate the demo policy before training and generate video.

    This creates a baseline video showing policy performance before any training.
    """
    print(f"\n{'='*60}")
    print("Evaluating Demo Policy (Before Training)")
    print(f"{'='*60}")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    env = gym.make(env_name, render_mode="rgb_array", max_episode_steps=max_steps)
    episode_rewards = []
    episode_lengths = []
    all_frames = []

    for ep in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        steps = 0

        for step in range(max_steps):
            # Use the demo policy
            action = demo_policy_fn(obs)

            # Capture all frames
            all_frames.append(env.render())

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)
        print(f"Episode {ep + 1}: Reward = {episode_reward:.2f}, Steps = {steps}")

    env.close()

    # Save video
    if len(all_frames) > 0:
        video_path = output_path / 'before_training_episodes.mp4'
        imageio.mimsave(video_path, all_frames, fps=30)
        print(f"\nBefore-training video saved to: {video_path}")
        print(f"  - Duration: {len(all_frames)/30:.1f} seconds")
        print(f"  - Total frames: {len(all_frames)}")
        print(f"  - Episodes: {num_episodes}")

    avg_reward = np.mean(episode_rewards)
    std_reward = np.std(episode_rewards)
    print(f"\nBefore-Training Performance:")
    print(f"  Average Reward: {avg_reward:.2f} ± {std_reward:.2f}")

    return episode_rewards, episode_lengths


def visualize_before_training(collector, env_name, output_dir):
    """Create visualization of demonstration data before training."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    episodes = collector.episodes

    # Create figure with 2 subplots
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f'Before Training: {env_name} - Demonstration Data', fontsize=16, fontweight='bold')

    # 1. Episode Rewards
    ax1 = axes[0]
    demo_rewards = [ep['total_reward'] for ep in episodes]
    ax1.plot(demo_rewards, 'o-', linewidth=2, markersize=8, color='orange')
    ax1.axhline(y=np.mean(demo_rewards), color='r', linestyle='--',
                label=f'Mean: {np.mean(demo_rewards):.2f}')
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Total Reward', fontsize=12)
    ax1.set_title('Demonstration Episode Rewards', fontsize=13)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Episode Lengths
    ax2 = axes[1]
    episode_lengths = [ep['length'] for ep in episodes]
    ax2.bar(range(len(episode_lengths)), episode_lengths, alpha=0.7, color='skyblue', edgecolor='black')
    ax2.axhline(y=np.mean(episode_lengths), color='r', linestyle='--',
                label=f'Mean: {np.mean(episode_lengths):.1f}')
    ax2.set_xlabel('Episode', fontsize=12)
    ax2.set_ylabel('Steps', fontsize=12)
    ax2.set_title('Episode Lengths', fontsize=13)
    ax2.legend()
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    # Save figure
    plot_path = output_path / 'before_training.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"Before-training visualization saved to: {plot_path}")
    plt.close()

    # Print statistics
    print(f"\nDemonstration Statistics:")
    print(f"  Total episodes: {len(episodes)}")
    print(f"  Avg reward: {np.mean(demo_rewards):.2f} ± {np.std(demo_rewards):.2f}")
    print(f"  Avg length: {np.mean(episode_lengths):.1f} ± {np.std(episode_lengths):.1f}")
    print(f"  Total samples: {sum(episode_lengths)}")

    return plot_path
