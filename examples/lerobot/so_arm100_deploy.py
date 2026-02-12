"""
SO-ARM100 Model Deployment
==========================

Load a trained SO-ARM100 policy and deploy it in simulation.

Usage:
    python so_arm100_deploy.py --model_path results/mlp_policy.pt --policy_type mlp
"""

import numpy as np
import sys
import argparse
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from so_arm100_env import SOARM100Env
from so_arm100_policies import (
    create_mlp_policy,
    create_act_policy,
    BehaviorCloningTrainer,
)
import torch
import imageio


def deploy_policy(model_path, policy_type, task, num_episodes=5, save_video=True):
    """
    Deploy a trained policy in the SO-ARM100 environment.

    Args:
        model_path: Path to saved model checkpoint
        policy_type: Type of policy ("mlp" or "act")
        task: Task name ("reach", "pick", or "pick_and_place")
        num_episodes: Number of episodes to run
        save_video: Whether to save video
    """
    print("="*60)
    print("SO-ARM100 Model Deployment")
    print("="*60)
    print(f"\nConfiguration:")
    print(f"  Model: {model_path}")
    print(f"  Policy: {policy_type.upper()}")
    print(f"  Task: {task.upper()}")
    print(f"  Episodes: {num_episodes}")

    # Create policy
    print(f"\nLoading {policy_type.upper()} policy...")
    if policy_type == "mlp":
        policy = create_mlp_policy(obs_dim=22, action_dim=6)
    elif policy_type == "act":
        policy = create_act_policy(obs_dim=22, action_dim=6, chunk_size=10)
    else:
        raise ValueError(f"Unknown policy type: {policy_type}")

    # Load trained weights
    device = "cpu"
    trainer = BehaviorCloningTrainer(policy, device=device)
    trainer.load(model_path)
    policy.eval()

    print(f"✓ Model loaded successfully")
    print(f"  Parameters: {sum(p.numel() for p in policy.parameters())}")

    # Create environment
    env = SOARM100Env(task=task, render_mode="rgb_array", max_episode_steps=500)

    # Run episodes
    print(f"\nRunning {num_episodes} episodes...")
    print("-"*60)

    episode_rewards = []
    episode_lengths = []
    success_count = 0
    frames = []

    for ep in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        steps = 0

        # Reset action chunk if using ACT policy
        if policy_type == "act":
            policy.reset_chunk()

        for step in range(500):
            # Get action from policy
            action = policy.select_action(obs, deterministic=True)

            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1

            # Capture frames for video
            if save_video and ep == 0 and step % 3 == 0:
                frames.append(env.render())

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)

        if info['is_success']:
            success_count += 1

        print(f"Episode {ep + 1}: Reward = {episode_reward:.2f}, Steps = {steps}, Success = {info['is_success']}")

    env.close()

    # Save video
    if save_video and frames:
        output_dir = Path(model_path).parent
        video_path = output_dir / f"deployed_{policy_type}_{task}.mp4"
        imageio.mimsave(video_path, frames, fps=20)
        print(f"\n✓ Video saved to: {video_path}")
        print(f"  Duration: {len(frames)/20:.1f} seconds")

    # Summary
    print("\n" + "="*60)
    print("Deployment Results")
    print("="*60)

    avg_reward = np.mean(episode_rewards)
    avg_length = np.mean(episode_lengths)

    print(f"\nPerformance:")
    print(f"  Average Reward: {avg_reward:.2f} ± {np.std(episode_rewards):.2f}")
    print(f"  Average Length: {avg_length:.1f} ± {np.std(episode_lengths):.1f} steps")
    print(f"  Success Rate: {success_count}/{num_episodes} ({100*success_count/num_episodes:.0f}%)")

    # Task-specific interpretation
    print(f"\nInterpretation ({task.upper()}):")
    if task == "reach":
        print(f"  - Target: End effector within 3cm of target")
        if avg_reward > 5:
            print(f"  ✓ GOOD performance!")
        if avg_reward > 7:
            print(f"  ✓ EXCELLENT performance!")
    elif task == "pick":
        print(f"  - Target: Grasp cube and lift above 15cm")
        if avg_reward > 10:
            print(f"  ✓ GOOD performance!")
        if avg_reward > 12:
            print(f"  ✓ EXCELLENT performance!")
    elif task == "pick_and_place":
        print(f"  - Target: Place cube in target zone")
        if avg_reward > 15:
            print(f"  ✓ GOOD performance!")
        if avg_reward > 20:
            print(f"  ✓ EXCELLENT performance!")

    return episode_rewards, success_count


def main():
    parser = argparse.ArgumentParser(description="Deploy trained SO-ARM100 policy")
    parser.add_argument(
        "--model_path",
        type=str,
        required=True,
        help="Path to trained model checkpoint"
    )
    parser.add_argument(
        "--policy_type",
        type=str,
        required=True,
        choices=["mlp", "act"],
        help="Policy type (mlp or act)"
    )
    parser.add_argument(
        "--task",
        type=str,
        default="reach",
        choices=["reach", "pick", "pick_and_place"],
        help="Task to run (default: reach)"
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=5,
        help="Number of episodes to run (default: 5)"
    )
    parser.add_argument(
        "--no_video",
        action="store_true",
        help="Disable video saving"
    )

    args = parser.parse_args()

    # Check if model exists
    if not Path(args.model_path).exists():
        print(f"Error: Model not found at {args.model_path}")
        print("\nTrain a model first:")
        print("  python train_so_arm100.py")
        return

    # Deploy
    deploy_policy(
        model_path=args.model_path,
        policy_type=args.policy_type,
        task=args.task,
        num_episodes=args.num_episodes,
        save_video=not args.no_video,
    )


if __name__ == "__main__":
    main()
