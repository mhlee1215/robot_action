"""
SO-ARM100 Training with v3.0 Dataset + ACT Policy
==================================================

Uses:
- v3.0-compatible Parquet format for data storage
- ACT (Action Chunking Transformer) policy
- Generates comprehensive result videos
"""

import numpy as np
import torch
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import imageio

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from so_arm100_env import SOARM100Env
from simple_v3_dataset import collect_demonstrations, SimpleV3Dataset
from so_arm100_policies import create_act_policy, BehaviorCloningTrainer


class SOARM100PolicyController:
    """Policy controllers for SO-ARM100."""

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


def visualize_training_results(episodes_stats, training_losses, eval_rewards, output_dir):
    """Create visualization plots."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('LeRobot v3.0 Training Results: SO-ARM100 + ACT Policy',
                 fontsize=16, fontweight='bold')

    # 1. Demonstration Episode Rewards
    ax1 = axes[0, 0]
    demo_rewards = [ep['total_reward'] for ep in episodes_stats]
    ax1.plot(demo_rewards, 'o-', linewidth=2, markersize=8, color='orange')
    ax1.axhline(y=np.mean(demo_rewards), color='r', linestyle='--',
                label=f'Mean: {np.mean(demo_rewards):.2f}')
    ax1.set_xlabel('Episode', fontsize=12)
    ax1.set_ylabel('Total Reward', fontsize=12)
    ax1.set_title('Demonstration Episode Rewards', fontsize=13)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # 2. Training Loss
    ax2 = axes[0, 1]
    ax2.plot(training_losses, 'r-', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.set_title('ACT Policy Training Loss', fontsize=13)
    ax2.grid(True, alpha=0.3)

    # 3. Evaluation Performance
    ax3 = axes[1, 0]
    ax3.bar(range(len(eval_rewards)), eval_rewards, alpha=0.7, color='green')
    ax3.axhline(y=np.mean(eval_rewards), color='r', linestyle='--',
                label=f'Mean: {np.mean(eval_rewards):.2f}')
    ax3.set_xlabel('Evaluation Episode', fontsize=12)
    ax3.set_ylabel('Total Reward', fontsize=12)
    ax3.set_title('ACT Policy Evaluation Results', fontsize=13)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. Success rates
    ax4 = axes[1, 1]
    demo_success = sum([ep['success'] for ep in episodes_stats]) / len(episodes_stats) * 100
    success_data = [demo_success]
    labels = ['Demonstrations']
    ax4.bar(labels, success_data, alpha=0.7, color='orange', edgecolor='black')
    ax4.set_ylabel('Success Rate (%)', fontsize=12)
    ax4.set_title('Success Rates', fontsize=13)
    ax4.set_ylim([0, 100])
    ax4.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plot_path = output_path / 'training_results_v3_act.png'
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\n✓ Visualization saved to: {plot_path}")
    plt.close()


def evaluate_and_record(policy, env, num_episodes, max_steps, output_dir, video_name="eval"):
    """Evaluate policy and record videos."""
    episode_rewards = []
    episode_lengths = []
    success_count = 0
    all_frames = []

    policy.eval()

    print(f"Evaluating for {num_episodes} episodes...")

    for ep in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        steps = 0

        # Reset action chunk for ACT policy
        policy.reset_chunk()

        for step in range(max_steps):
            action = policy.select_action(obs, deterministic=True)

            # Record all evaluation episodes
            all_frames.append(env.render())

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        episode_lengths.append(steps)

        if info.get('is_success', False):
            success_count += 1

        progress = (ep + 1) / num_episodes * 100
        print(f"  Episode {ep + 1}/{num_episodes} ({progress:.1f}%): "
              f"Reward = {episode_reward:.2f}, Steps = {steps}, "
              f"Success = {info.get('is_success', False)}")

    # Save video
    if all_frames:
        print(f"\nSaving video...")
        video_path = Path(output_dir) / f'{video_name}_episodes.mp4'
        video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(video_path, all_frames, fps=20)
        print(f"✓ Video saved to: {video_path}")
        print(f"  Duration: {len(all_frames)/20:.1f} seconds")
        print(f"  Total frames: {len(all_frames)}")

    return episode_rewards, episode_lengths, success_count


def main():
    """Main training pipeline with v3.0 dataset + ACT policy."""
    print("="*70)
    print("SO-ARM100 Training: v3.0 Dataset Format + ACT Policy")
    print("="*70)

    # Configuration
    task = "reach"
    num_demo_episodes = 20
    num_training_epochs = 50
    batch_size = 32
    num_eval_episodes = 10
    max_steps = 500
    fps = 20
    device = "cpu"

    repo_root = Path(__file__).parent.parent.parent
    output_dir = str(repo_root / "results" / "lerobot" / "so_arm100_v3_act" / task)
    repo_id = f"local/so_arm100_{task}_v3"

    print(f"\nConfiguration:")
    print(f"  Task: {task}")
    print(f"  Policy: ACT (Action Chunking Transformer)")
    print(f"  Dataset format: v3.0-compatible (Parquet)")
    print(f"  Demonstrations: {num_demo_episodes} episodes")
    print(f"  Training epochs: {num_training_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Evaluation episodes: {num_eval_episodes}")
    print(f"  Device: {device}")

    # Step 1: Collect demonstrations
    print("\n[Step 1] Collecting Demonstrations (v3.0 Format)")
    print("-" * 70)

    env = SOARM100Env(task=task, render_mode="rgb_array", max_episode_steps=max_steps)

    collector, episodes_stats = collect_demonstrations(
        env=env,
        policy_fn=SOARM100PolicyController.ik_demo_policy,
        num_episodes=num_demo_episodes,
        max_steps=max_steps,
        task_description=f"SO-ARM100 {task} task",
        repo_id=repo_id,
        fps=fps
    )

    collector.finalize()
    env.close()

    # Step 2: Load dataset
    print("\n[Step 2] Loading v3.0 Dataset")
    print("-" * 70)

    dataset = SimpleV3Dataset(root=collector.root)

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    print(f"✓ DataLoader created with batch_size={batch_size}")

    # Step 3: Create and train ACT policy
    print("\n[Step 3] Training ACT Policy")
    print("-" * 70)

    policy = create_act_policy(obs_dim=22, action_dim=6, chunk_size=10)
    num_params = sum(p.numel() for p in policy.parameters())
    print(f"✓ ACT Policy created with {num_params:,} parameters")

    trainer = BehaviorCloningTrainer(
        policy=policy,
        learning_rate=1e-4,
        weight_decay=1e-4,
        device=device,
    )

    print(f"\nTraining for {num_training_epochs} epochs...")
    training_losses = []

    for epoch in range(num_training_epochs):
        epoch_losses = []
        num_batches = len(dataloader)

        print(f"\nEpoch {epoch + 1}/{num_training_epochs}")
        print("-" * 50)

        for batch_idx, batch in enumerate(dataloader):
            observations = batch['observation.state']
            actions = batch['action']

            loss = trainer.train_step(observations, actions)
            epoch_losses.append(loss)

            # Show progress every 10 batches
            if (batch_idx + 1) % 10 == 0 or (batch_idx + 1) == num_batches:
                avg_batch_loss = np.mean(epoch_losses[-10:])
                progress = (batch_idx + 1) / num_batches * 100
                print(f"  Batch {batch_idx + 1}/{num_batches} ({progress:.1f}%) - "
                      f"Loss: {avg_batch_loss:.6f}", end='\r')

        avg_loss = np.mean(epoch_losses)
        training_losses.append(avg_loss)

        print(f"\n  ✓ Epoch {epoch + 1} complete - Avg Loss: {avg_loss:.6f}")

    # Save model
    model_path = f"{output_dir}/act_policy_v3.pt"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save(model_path)
    print(f"\n✓ ACT policy saved to: {model_path}")

    # Step 4: Evaluate and generate videos
    print("\n[Step 4] Evaluating ACT Policy and Generating Videos")
    print("-" * 70)

    eval_env = SOARM100Env(task=task, render_mode="rgb_array", max_episode_steps=max_steps)

    eval_rewards, eval_lengths, success_count = evaluate_and_record(
        policy=policy,
        env=eval_env,
        num_episodes=num_eval_episodes,
        max_steps=max_steps,
        output_dir=output_dir,
        video_name="act_eval"
    )

    eval_env.close()

    # Generate demo video
    print("\n[Step 5] Generating Demonstration Video")
    print("-" * 70)

    demo_env = SOARM100Env(task=task, render_mode="rgb_array", max_episode_steps=max_steps)
    demo_frames = []

    for ep in range(3):  # Record 3 demo episodes
        obs, info = demo_env.reset()
        for step in range(max_steps):
            action = SOARM100PolicyController.ik_demo_policy(obs)
            demo_frames.append(demo_env.render())
            obs, reward, terminated, truncated, info = demo_env.step(action)
            if terminated or truncated:
                break

    demo_env.close()

    if demo_frames:
        demo_video_path = Path(output_dir) / 'demo_episodes.mp4'
        imageio.mimsave(demo_video_path, demo_frames, fps=fps)
        print(f"✓ Demo video saved to: {demo_video_path}")

    # Step 6: Visualize results
    print("\n[Step 6] Creating Visualizations")
    print("-" * 70)

    visualize_training_results(episodes_stats, training_losses, eval_rewards, output_dir)

    # Summary
    print("\n" + "="*70)
    print("Training Complete! 🎉")
    print("="*70)

    demo_avg = np.mean([ep['total_reward'] for ep in episodes_stats])
    eval_avg = np.mean(eval_rewards)
    improvement = ((eval_avg - demo_avg) / abs(demo_avg)) * 100 if demo_avg != 0 else 0

    print(f"\nDataset Format: v3.0-compatible (Parquet + metadata)")
    print(f"Dataset location: {collector.root}")
    print(f"Policy: ACT (Action Chunking Transformer)")
    print(f"Parameters: {num_params:,}")

    print(f"\nPerformance:")
    print(f"  Demo avg reward:  {demo_avg:.2f}")
    print(f"  Eval avg reward:  {eval_avg:.2f}")
    print(f"  Improvement:      {improvement:.1f}%")
    print(f"  Success rate:     {success_count}/{num_eval_episodes} ({100*success_count/num_eval_episodes:.0f}%)")
    print(f"  Final train loss: {training_losses[-1]:.6f}")

    print(f"\nGenerated Files:")
    print(f"  ✓ Dataset (v3.0): {collector.root}")
    print(f"  ✓ Model: {model_path}")
    print(f"  ✓ Results: {output_dir}/")
    print(f"  ✓ Videos: act_eval_episodes.mp4, demo_episodes.mp4")
    print(f"  ✓ Plots: training_results_v3_act.png")

    print("\n" + "="*70)
    print("v3.0 Dataset Format Features:")
    print("="*70)
    print("""
✅ Parquet-based storage (scalable, efficient)
✅ Episode metadata (boundaries, tasks, success rates)
✅ Compatible with PyTorch DataLoader
✅ JSON metadata for easy inspection
✅ Ready for future Hub upload (when upgraded to LeRobot v0.4+)

Dataset structure:
  data/chunk-0000.parquet        - Tabular data (obs, actions)
  meta/info.json                 - Dataset info and schema
  meta/episodes.parquet          - Episode boundaries
    """)

    print(f"\nNext Steps:")
    print(f"  1. View videos in {output_dir}/")
    print(f"  2. Check visualizations: training_results_v3_act.png")
    print(f"  3. Inspect dataset: {collector.root}")
    print(f"  4. Deploy to real SO-ARM100 hardware (optional)")


if __name__ == "__main__":
    main()
