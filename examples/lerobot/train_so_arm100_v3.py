"""
SO-ARM100 Training with LeRobotDataset v3.0
============================================

Production-ready training using LeRobotDataset v3.0 format.

This script:
1. Collects demonstrations using LeRobotDataset v3.0 format
2. Trains a neural network policy with behavior cloning
3. Evaluates the trained policy
4. Generates visualizations

Features:
- Proper Parquet + metadata storage
- Hub-compatible (can push to Hugging Face)
- Scalable to millions of episodes
- PyTorch DataLoader integration
"""

import numpy as np
import torch
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from so_arm100_env import SOARM100Env
from lerobot_dataset_collector import LeRobotDatasetCollector, load_lerobot_dataset
from so_arm100_policies import (
    create_mlp_policy,
    create_act_policy,
    BehaviorCloningTrainer,
)
import matplotlib.pyplot as plt
import imageio


class SOARM100PolicyController:
    """Policy controllers for SO-ARM100."""

    @staticmethod
    def random_policy(obs):
        """Random policy for baseline."""
        return np.random.uniform(
            [-3.14, -1.57, -2.0, -1.57, -3.14, 0.0],
            [3.14, 1.57, 2.0, 1.57, 3.14, 0.04]
        )

    @staticmethod
    def ik_demo_policy(obs):
        """Simple IK policy for demonstrations."""
        joint_pos = obs[:6]
        ee_pos = obs[12:15]
        target_pos = obs[15:18]

        error = target_pos - ee_pos
        distance = np.linalg.norm(error)

        if distance > 0.01:
            action = joint_pos.copy()
            action[0] += error[0] * 0.5
            action[1] += error[1] * 0.3
            action[2] += (error[0] + error[1]) * 0.2
            action[3] += error[2] * 0.4
            action[4] += 0.0
            action[5] = 0.02
        else:
            action = joint_pos.copy()
            action[5] = 0.0

        action = np.clip(action,
                        [-3.14, -1.57, -2.0, -1.57, -3.14, 0.0],
                        [3.14, 1.57, 2.0, 1.57, 3.14, 0.04])

        return action


def visualize_training_results(episodes, training_losses, eval_rewards, output_dir):
    """Create visualization plots for training results."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('LeRobot Training Results: SO-ARM100', fontsize=16, fontweight='bold')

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

    # 4. Success rates
    ax4 = axes[1, 1]
    demo_success = sum([ep['success'] for ep in episodes]) / len(episodes) * 100
    success_data = [demo_success]
    labels = ['Demonstrations']
    colors = ['orange']

    ax4.bar(labels, success_data, alpha=0.7, color=colors, edgecolor='black')
    ax4.set_ylabel('Success Rate (%)', fontsize=12)
    ax4.set_title('Success Rates', fontsize=13)
    ax4.set_ylim([0, 100])
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    # Save figure
    plot_path = output_path / 'training_results.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\nVisualization saved to: {plot_path}")
    plt.close()

    return plot_path


def evaluate_policy(policy, env, num_episodes, max_steps, policy_type="mlp"):
    """Evaluate a trained policy."""
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    eval_frames = []

    policy.eval()

    for ep in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        steps = 0

        # Reset action chunk if using ACT policy
        if policy_type == "act":
            policy.reset_chunk()

        for step in range(max_steps):
            # Use trained neural network policy
            action = policy.select_action(obs, deterministic=True)

            if ep < 2:  # Record first 2 episodes
                eval_frames.append(env.render())

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)

        if info.get('is_success', False):
            success_count += 1

        print(f"Episode {ep + 1}: Reward = {episode_reward:.2f}, Steps = {steps}, "
              f"Success = {info.get('is_success', False)}")

    return episode_rewards, episode_lengths, eval_frames, success_count


def main():
    """Main training pipeline using LeRobotDataset v3.0."""
    print("="*60)
    print("LeRobot Training v3.0: SO-ARM100 Robot Arm")
    print("="*60)

    # Configuration
    task = "reach"  # Can be "reach", "pick", or "pick_and_place"
    policy_type = "mlp"  # Can be "mlp" or "act"
    num_demo_episodes = 20
    num_training_epochs = 50
    batch_size = 32
    num_eval_episodes = 10
    max_steps = 500
    fps = 20  # Simulation FPS
    device = "cpu"  # Change to "cuda" if GPU available

    # Use absolute path relative to repo root
    repo_root = Path(__file__).parent.parent.parent
    output_dir = str(repo_root / "results" / "lerobot" / "so_arm100_v3" / task)
    repo_id = f"local/so_arm100_{task}_demos"

    print(f"\nConfiguration:")
    print(f"  Task: {task}")
    print(f"  Policy: {policy_type.upper()}")
    print(f"  Demonstrations: {num_demo_episodes} episodes")
    print(f"  Training epochs: {num_training_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Device: {device}")
    print(f"  FPS: {fps}")
    print(f"  Dataset format: LeRobotDataset v3.0")

    # Step 1: Collect demonstrations using LeRobotDataset v3.0
    print("\n[Step 1] Collecting Demonstrations (LeRobotDataset v3.0)")
    print("-" * 60)

    env = SOARM100Env(task=task, render_mode="rgb_array", max_episode_steps=max_steps)

    collector = LeRobotDatasetCollector(
        env=env,
        repo_id=repo_id,
        fps=fps,
        robot_type="so_arm100",
        local_dir=str(Path(output_dir) / "dataset")
    )

    collector.start_collection()

    episodes = collector.collect_expert_demos(
        num_episodes=num_demo_episodes,
        policy_fn=SOARM100PolicyController.ik_demo_policy,
        max_steps=max_steps,
        task_description=f"SO-ARM100 {task} task"
    )

    # IMPORTANT: Must call finalize() before loading
    collector.finalize()
    collector.close()

    # Step 2: Load dataset for training
    print("\n[Step 2] Loading LeRobotDataset for Training")
    print("-" * 60)

    dataset = load_lerobot_dataset(
        repo_id=repo_id,
        root=str(Path(output_dir) / "dataset")
    )

    # Create PyTorch DataLoader
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,  # Use 0 for debugging, increase for speed
    )

    print(f"✓ DataLoader created with batch_size={batch_size}")

    # Step 3: Create and train neural network policy
    print("\n[Step 3] Training Neural Network Policy")
    print("-" * 60)

    # Create policy
    print(f"Creating {policy_type.upper()} policy...")
    if policy_type == "mlp":
        policy = create_mlp_policy(obs_dim=22, action_dim=6)
    elif policy_type == "act":
        policy = create_act_policy(obs_dim=22, action_dim=6, chunk_size=10)
    else:
        raise ValueError(f"Unknown policy type: {policy_type}")

    print(f"Policy created with {sum(p.numel() for p in policy.parameters())} parameters")

    # Create trainer
    trainer = BehaviorCloningTrainer(
        policy=policy,
        learning_rate=3e-4,
        weight_decay=1e-4,
        device=device,
    )

    # Train
    print(f"\nTraining for {num_training_epochs} epochs...")
    training_losses = []

    for epoch in range(num_training_epochs):
        epoch_losses = []

        for batch in dataloader:
            # Extract observations and actions from batch
            observations = batch['observation.state']
            actions = batch['action']

            # Train on batch
            loss = trainer.train_step(observations, actions)
            epoch_losses.append(loss)

        avg_loss = np.mean(epoch_losses)
        training_losses.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{num_training_epochs}: Loss = {avg_loss:.6f}")

    # Save trained model
    model_path = f"{output_dir}/{policy_type}_policy.pt"
    trainer.save(model_path)
    print(f"\n✓ Trained model saved to: {model_path}")

    # Step 4: Evaluate trained policy
    print("\n[Step 4] Evaluating Trained Neural Network Policy")
    print("-" * 60)

    eval_env = SOARM100Env(task=task, render_mode="rgb_array", max_episode_steps=max_steps)

    eval_rewards, eval_lengths, eval_frames, success_count = evaluate_policy(
        policy=policy,
        env=eval_env,
        num_episodes=num_eval_episodes,
        max_steps=max_steps,
        policy_type=policy_type
    )

    eval_env.close()

    # Save evaluation video
    if len(eval_frames) > 0:
        video_path = Path(output_dir) / 'eval_episodes.mp4'
        video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(video_path, eval_frames, fps=fps)
        print(f"\n✓ Evaluation video saved to: {video_path}")

    # Step 5: Visualize results
    print("\n[Step 5] Visualizing Results")
    print("-" * 60)

    plot_path = visualize_training_results(
        episodes, training_losses, eval_rewards, output_dir
    )

    # Summary
    print("\n" + "="*60)
    print("LeRobotDataset v3.0 Training Complete!")
    print("="*60)

    demo_avg = np.mean([ep['total_reward'] for ep in episodes])
    eval_avg = np.mean(eval_rewards)
    improvement = ((eval_avg - demo_avg) / abs(demo_avg)) * 100 if demo_avg != 0 else 0

    print(f"\nPerformance:")
    print(f"  Demo avg reward:  {demo_avg:.2f}")
    print(f"  Eval avg reward:  {eval_avg:.2f}")
    print(f"  Improvement:      {improvement:.1f}%")
    print(f"  Success rate:     {success_count}/{num_eval_episodes} ({100*success_count/num_eval_episodes:.0f}%)")
    print(f"  Final train loss: {training_losses[-1]:.6f}")

    print(f"\n✓ Dataset (v3.0) saved to: {Path(output_dir) / 'dataset'}")
    print(f"✓ Results saved to: {output_dir}/")
    print(f"✓ Trained model: {model_path}")

    print("\n" + "="*60)
    print("Next Steps")
    print("="*60)
    print(f"""
This script used LeRobotDataset v3.0 format!

Dataset features:
  - Format: Parquet + metadata (not .npz)
  - Scalable: Can handle millions of episodes
  - Hub-compatible: Can push to Hugging Face
  - Streaming: Can train without full download
  - PyTorch: Native DataLoader integration

Dataset location:
  {Path(output_dir) / 'dataset'}

To push to Hugging Face Hub (optional):
  from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
  dataset = LeRobotDataset("{repo_id}", root="{Path(output_dir) / 'dataset'}")
  dataset.push_to_hub()

To load for training later:
  from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
  dataset = LeRobotDataset("{repo_id}", root="{Path(output_dir) / 'dataset'}")
  dataloader = torch.utils.data.DataLoader(dataset, batch_size=32, shuffle=True)
    """)


if __name__ == "__main__":
    main()
