"""
Example: Basic hand-object interaction using custom environment.

This script demonstrates:
- Creating a custom MuJoCo environment for hand manipulation
- Running a simple control policy
- Recording and saving videos
"""

import numpy as np
from my_mujoco.environment import HandObjectEnv
import imageio


def simple_policy(obs):
    """
    Simple policy for testing (random actions).

    Args:
        obs: Current observation

    Returns:
        Action to take
    """
    # Replace this with your actual policy
    return np.random.uniform(-0.1, 0.1, 20)  # Adjust size based on your model


def run_episode(env, num_steps=200, render=True):
    """
    Run a single episode in the environment.

    Args:
        env: HandObjectEnv instance
        num_steps: Number of steps to run
        render: Whether to render frames

    Returns:
        Total reward and frames (if render=True)
    """
    obs = env.reset()
    total_reward = 0.0
    frames = []

    for step in range(num_steps):
        # Get action from policy
        action = simple_policy(obs)

        # Take step
        obs, reward, done, info = env.step(action)
        total_reward += reward

        # Render if requested
        if render:
            frame = env.render()
            frames.append(frame)

        if done:
            break

    return total_reward, frames if render else None


def main():
    """Main function to run hand-object interaction example."""
    # TODO: Replace with path to your MuJoCo XML model
    model_path = "models/hand_object.xml"

    print("Creating environment...")
    try:
        env = HandObjectEnv(model_path, action_repeat=2)
    except Exception as e:
        print(f"Error loading model: {e}")
        print(f"Please create a MuJoCo XML model at {model_path}")
        return

    print("Running episode...")
    total_reward, frames = run_episode(env, num_steps=200, render=True)

    print(f"Episode completed. Total reward: {total_reward:.2f}")

    # Save video
    if frames:
        print("Saving video...")
        imageio.mimsave('episode.mp4', frames, fps=30)
        print("Saved to episode.mp4")


if __name__ == "__main__":
    main()
