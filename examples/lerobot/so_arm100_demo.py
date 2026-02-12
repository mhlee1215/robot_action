"""
SO-ARM100 Demo Script
====================

Demonstrates the SO-ARM100 robot arm with different control strategies and tasks.

Features:
- Random policy baseline
- Simple reaching controller
- Pick-and-place demonstration
- Video generation

Usage:
    python so_arm100_demo.py
"""

import numpy as np
import sys
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

from so_arm100_env import SOARM100Env
import imageio


def inverse_kinematics_controller(obs, target_pos):
    """
    Simple inverse kinematics-based controller for reaching.

    Args:
        obs: Current observation
        target_pos: Target position [x, y, z]

    Returns:
        action: Joint commands
    """
    # Extract current state
    joint_pos = obs[:6]
    ee_pos = obs[12:15]

    # Compute error
    error = target_pos - ee_pos
    distance = np.linalg.norm(error)

    if distance > 0.01:
        # Simple Jacobian approximation
        # This is a simplified controller - real IK would be more sophisticated
        action = joint_pos.copy()

        # Adjust joints based on error direction
        action[0] += error[0] * 0.5  # Shoulder pan
        action[1] += error[1] * 0.3  # Shoulder lift
        action[2] += (error[0] + error[1]) * 0.2  # Elbow
        action[3] += error[2] * 0.4  # Wrist pitch
        action[4] += 0.0  # Wrist roll (keep stable)
        action[5] = 0.02  # Gripper open
    else:
        action = joint_pos.copy()
        action[5] = 0.0  # Close gripper when close to target

    # Clip to joint limits
    action = np.clip(action, [-3.14, -1.57, -2.0, -1.57, -3.14, 0.0],
                            [3.14, 1.57, 2.0, 1.57, 3.14, 0.04])

    return action


def demo_random_policy(task="reach", num_episodes=3):
    """Demo with random policy."""
    print("="*60)
    print(f"SO-ARM100 Demo: Random Policy - {task.upper()} task")
    print("="*60)

    env = SOARM100Env(task=task, render_mode="rgb_array", max_episode_steps=500)

    episode_rewards = []
    success_count = 0
    frames = []

    for ep in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        steps = 0

        print(f"\nEpisode {ep + 1}")
        if task == "reach":
            print(f"  Target: {env.target_pos}")

        for step in range(500):
            # Random action
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1

            # Capture frames for first episode
            if ep == 0 and step % 5 == 0:
                frames.append(env.render())

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        if info['is_success']:
            success_count += 1

        print(f"  Steps: {steps}")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Success: {info['is_success']}")

    env.close()

    # Save video
    if frames:
        output_dir = Path("../../results/lerobot/so_arm100")
        output_dir.mkdir(parents=True, exist_ok=True)
        video_path = output_dir / f"random_{task}.mp4"
        imageio.mimsave(video_path, frames, fps=20)
        print(f"\n✓ Video saved to: {video_path}")

    print(f"\nResults:")
    print(f"  Average reward: {np.mean(episode_rewards):.2f}")
    print(f"  Success rate: {success_count}/{num_episodes} ({100*success_count/num_episodes:.0f}%)")

    return episode_rewards


def demo_ik_controller(task="reach", num_episodes=5):
    """Demo with IK controller."""
    print("\n" + "="*60)
    print(f"SO-ARM100 Demo: IK Controller - {task.upper()} task")
    print("="*60)

    env = SOARM100Env(task=task, render_mode="rgb_array", max_episode_steps=500)

    episode_rewards = []
    success_count = 0
    frames = []

    for ep in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        steps = 0

        print(f"\nEpisode {ep + 1}")
        if task == "reach":
            print(f"  Target: {env.target_pos}")

        for step in range(500):
            # IK controller
            action = inverse_kinematics_controller(obs, env.target_pos)
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1

            # Capture frames for first episode
            if ep == 0 and step % 3 == 0:
                frames.append(env.render())

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        if info['is_success']:
            success_count += 1

        print(f"  Steps: {steps}")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Success: {info['is_success']}")
        print(f"  Final distance: {info['distance']:.3f}m")

    env.close()

    # Save video
    if frames:
        output_dir = Path("../../results/lerobot/so_arm100")
        output_dir.mkdir(parents=True, exist_ok=True)
        video_path = output_dir / f"ik_{task}.mp4"
        imageio.mimsave(video_path, frames, fps=20)
        print(f"\n✓ Video saved to: {video_path}")

    print(f"\nResults:")
    print(f"  Average reward: {np.mean(episode_rewards):.2f}")
    print(f"  Success rate: {success_count}/{num_episodes} ({100*success_count/num_episodes:.0f}%)")

    return episode_rewards


def demo_pick_and_place():
    """Demo pick-and-place task."""
    print("\n" + "="*60)
    print("SO-ARM100 Demo: Pick and Place")
    print("="*60)

    env = SOARM100Env(task="pick_and_place", render_mode="rgb_array", max_episode_steps=1000)

    num_episodes = 3
    episode_rewards = []
    success_count = 0
    frames = []

    for ep in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        steps = 0

        print(f"\nEpisode {ep + 1}")

        for step in range(1000):
            # Two-phase controller
            cube_pos = obs[18:21]
            ee_pos = obs[12:15]

            if not env.object_grasped:
                # Phase 1: Reach and grasp cube
                target = cube_pos + np.array([0, 0, 0.05])
                action = inverse_kinematics_controller(obs, target)
                # Close gripper when close to cube
                if np.linalg.norm(ee_pos - cube_pos) < 0.05:
                    action[5] = 0.0
            else:
                # Phase 2: Move to target zone
                target = env.target_zone_pos + np.array([0, 0, 0.15])
                action = inverse_kinematics_controller(obs, target)
                # Open gripper over target zone
                if np.linalg.norm(cube_pos[:2] - env.target_zone_pos[:2]) < 0.1:
                    action[5] = 0.04

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1

            # Capture frames for first episode
            if ep == 0 and step % 5 == 0:
                frames.append(env.render())

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        if info['is_success']:
            success_count += 1

        print(f"  Steps: {steps}")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Success: {info['is_success']}")

    env.close()

    # Save video
    if frames:
        output_dir = Path("../../results/lerobot/so_arm100")
        output_dir.mkdir(parents=True, exist_ok=True)
        video_path = output_dir / "pick_and_place.mp4"
        imageio.mimsave(video_path, frames, fps=20)
        print(f"\n✓ Video saved to: {video_path}")

    print(f"\nResults:")
    print(f"  Average reward: {np.mean(episode_rewards):.2f}")
    print(f"  Success rate: {success_count}/{num_episodes} ({100*success_count/num_episodes:.0f}%)")

    return episode_rewards


def main():
    """Run all demos."""
    print("="*60)
    print("SO-ARM100 Robot Arm Demonstrations")
    print("="*60)

    print("\n[Demo 1] Random Policy - Reaching")
    print("-"*60)
    random_reach_rewards = demo_random_policy(task="reach", num_episodes=3)

    print("\n[Demo 2] IK Controller - Reaching")
    print("-"*60)
    ik_reach_rewards = demo_ik_controller(task="reach", num_episodes=5)

    print("\n[Demo 3] Pick and Place Task")
    print("-"*60)
    pick_place_rewards = demo_pick_and_place()

    # Summary
    print("\n" + "="*60)
    print("SO-ARM100 Demos Complete!")
    print("="*60)

    print("\nSummary:")
    print(f"  Random Policy (Reach):  {np.mean(random_reach_rewards):.2f}")
    print(f"  IK Controller (Reach):  {np.mean(ik_reach_rewards):.2f}")
    print(f"  Pick-and-Place:         {np.mean(pick_place_rewards):.2f}")

    print("\n✓ All videos saved to: ../../results/lerobot/so_arm100/")

    print("\nNext steps:")
    print("  - Run train_so_arm100.py for LeRobot training")
    print("  - Try different tasks and controllers")
    print("  - Integrate with real SO-ARM100 hardware")


if __name__ == "__main__":
    main()
