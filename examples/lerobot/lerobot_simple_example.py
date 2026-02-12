"""
Simple LeRobot Example
======================

This example demonstrates basic usage of LeRobot (Hugging Face's robotics library).

LeRobot provides:
- Pre-trained robot policies from Hugging Face Hub
- Easy-to-use environment wrappers
- Dataset management for robot learning
- Training utilities for imitation learning and RL

This script shows:
1. Creating a simple environment
2. Using LeRobot's policy interface
3. Recording and visualizing robot behavior
"""

import numpy as np
import gymnasium as gym
from pathlib import Path


def create_simple_environment():
    """Create a simple Gymnasium environment for testing."""
    # Use a simple continuous control environment
    env = gym.make("Pendulum-v1", render_mode="rgb_array")
    print(f"Environment created: {env.spec.id}")
    print(f"Observation space: {env.observation_space}")
    print(f"Action space: {env.action_space}")
    return env


def run_random_policy(env, num_episodes=3, max_steps=200):
    """Run a random policy in the environment."""
    print(f"\nRunning random policy for {num_episodes} episodes...")

    episode_rewards = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0

        for step in range(max_steps):
            # Random action
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        print(f"Episode {episode + 1}: Reward = {episode_reward:.2f}, Steps = {step + 1}")

    return episode_rewards


def demonstrate_lerobot_workflow():
    """Demonstrate LeRobot's workflow without actual model loading."""
    print("\n" + "="*60)
    print("LeRobot Workflow Demonstration")
    print("="*60)

    # Step 1: Environment setup
    print("\n1. Environment Setup")
    env = create_simple_environment()

    # Step 2: Run baseline (random policy)
    print("\n2. Baseline Performance (Random Policy)")
    random_rewards = run_random_policy(env, num_episodes=3)
    avg_random_reward = np.mean(random_rewards)
    print(f"\nAverage random policy reward: {avg_random_reward:.2f}")

    # Step 3: Explain LeRobot components
    print("\n3. LeRobot Components Overview")
    print("-" * 60)
    print("""
LeRobot provides several key components:

a) Pre-trained Policies:
   - Load models from Hugging Face Hub
   - Example: lerobot/aloha_sim_insertion_scripted

b) Datasets:
   - Access robot demonstration datasets
   - Format: LeRobotDataset with observations, actions, rewards

c) Training:
   - Imitation Learning (ACT, Diffusion Policy)
   - Reinforcement Learning integration

d) Environment Wrappers:
   - Standardized interface for robot environments
   - Compatible with Gymnasium API
    """)

    # Step 4: Code example for LeRobot usage
    print("\n4. Example Code for Loading a LeRobot Policy")
    print("-" * 60)
    example_code = '''
# Install: pip install lerobot

from lerobot.common.policies.act.modeling_act import ACTPolicy
from huggingface_hub import hf_hub_download

# Load a pre-trained policy from Hugging Face Hub
policy = ACTPolicy.from_pretrained("lerobot/aloha_sim_insertion_scripted")

# Use policy for inference
observation = env.reset()[0]
action = policy.select_action(observation)

# Execute action
next_obs, reward, terminated, truncated, info = env.step(action)
    '''
    print(example_code)

    # Step 5: Dataset example
    print("\n5. Example Code for Using LeRobot Datasets")
    print("-" * 60)
    dataset_code = '''
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

# Load a dataset from Hugging Face Hub
dataset = LeRobotDataset("lerobot/pusht")

# Access episodes and steps
print(f"Number of episodes: {dataset.num_episodes}")
print(f"Total steps: {len(dataset)}")

# Get a sample
sample = dataset[0]
print(f"Observation keys: {sample['observation'].keys()}")
print(f"Action shape: {sample['action'].shape}")
    '''
    print(dataset_code)

    env.close()
    print("\n" + "="*60)
    print("Demo completed successfully!")
    print("="*60)


def create_installation_guide():
    """Create an installation guide for LeRobot."""
    guide = """
LeRobot Installation Guide
==========================

1. Install LeRobot (when network is available):

   uv sync

   Or with pip:
   pip install lerobot

2. Download pre-trained models (optional):

   from huggingface_hub import snapshot_download
   snapshot_download("lerobot/aloha_sim_insertion_scripted")

3. Verify installation:

   python -c "import lerobot; print(lerobot.__version__)"

4. Available Pre-trained Policies on Hugging Face Hub:

   - lerobot/aloha_sim_insertion_scripted
   - lerobot/aloha_sim_transfer_cube_scripted
   - lerobot/pusht
   - lerobot/xarm_pickup_medium

   Browse more at: https://huggingface.co/lerobot

5. Next Steps:

   - Explore LeRobot tutorials: https://github.com/huggingface/lerobot
   - Try training your own policy on custom data
   - Integrate with your MuJoCo environments
    """

    guide_path = Path(__file__).parent / "LEROBOT_GUIDE.md"
    guide_path.write_text(guide)
    print(f"\nInstallation guide saved to: {guide_path}")


if __name__ == "__main__":
    print("LeRobot Simple Example")
    print("=" * 60)

    try:
        # Run the demonstration
        demonstrate_lerobot_workflow()

        # Create installation guide
        create_installation_guide()

        print("\nNote: This is a demonstration script that works without LeRobot installed.")
        print("To use actual LeRobot policies, install with: uv sync")

    except Exception as e:
        print(f"\nError: {e}")
        print("\nIf you see import errors, make sure LeRobot is installed:")
        print("  uv sync")
