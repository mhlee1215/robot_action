"""
SO-ARM100 Training with LeRobot Workflow
========================================

Trains a policy for the SO-ARM100 6-DOF robot arm using LeRobot workflow.

Tasks:
- Reaching: Move end-effector to target positions
- Picking: Grasp and lift objects
- Pick-and-Place: Complete manipulation task

Based on official SO-ARM100 specifications from TheRobotStudio.
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from so_arm100_env import SOARM100Env, make_reach_env
from lerobot_base import (
    SimpleMuJoCoDataCollector,
    visualize_results,
    visualize_before_training,
)
from so_arm100_policies import (
    create_mlp_policy,
    create_act_policy,
    BehaviorCloningTrainer,
)
import torch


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

    @staticmethod
    def ik_trained_policy(obs):
        """Improved IK policy for evaluation."""
        joint_pos = obs[:6]
        joint_vel = obs[6:12]
        ee_pos = obs[12:15]
        target_pos = obs[15:18]

        error = target_pos - ee_pos
        distance = np.linalg.norm(error)

        if distance > 0.01:
            action = joint_pos.copy()
            # Improved gains with damping
            action[0] += error[0] * 0.6 - joint_vel[0] * 0.1
            action[1] += error[1] * 0.4 - joint_vel[1] * 0.1
            action[2] += (error[0] + error[1]) * 0.3 - joint_vel[2] * 0.1
            action[3] += error[2] * 0.5 - joint_vel[3] * 0.1
            action[4] += 0.0
            action[5] = 0.02
        else:
            action = joint_pos.copy()
            action = action - joint_vel * 0.2  # Damping
            action[5] = 0.0

        action = np.clip(action,
                        [-3.14, -1.57, -2.0, -1.57, -3.14, 0.0],
                        [3.14, 1.57, 2.0, 1.57, 3.14, 0.04])

        return action


class SOARM100DataCollector(SimpleMuJoCoDataCollector):
    """Data collector for SO-ARM100 environment."""

    def __init__(self, task, max_episode_steps, demo_policy_fn):
        self.env = SOARM100Env(task=task, render_mode="rgb_array", max_episode_steps=max_episode_steps)
        self.env_name = f"SOARM100-{task}"
        self.demo_policy_fn = demo_policy_fn
        self.episodes = []


def main():
    """Main training pipeline for SO-ARM100."""
    print("="*60)
    print("LeRobot Training: SO-ARM100 Robot Arm")
    print("="*60)

    # Configuration
    task = "reach"  # Can be "reach", "pick", or "pick_and_place"
    policy_type = "mlp"  # Can be "mlp" or "act"
    num_demo_episodes = 20
    num_training_epochs = 50
    batch_size = 32
    num_eval_episodes = 10
    max_steps = 500
    device = "cpu"  # Change to "cuda" if GPU available

    # Use absolute path relative to repo root to ensure files stay in repo
    repo_root = Path(__file__).parent.parent.parent
    output_dir = str(repo_root / "results" / "lerobot" / "so_arm100" / task)

    print(f"\nConfiguration:")
    print(f"  Task: {task}")
    print(f"  Policy: {policy_type.upper()}")
    print(f"  Demonstrations: {num_demo_episodes} episodes")
    print(f"  Training epochs: {num_training_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Device: {device}")

    # Step 1: Collect demonstrations
    print("\n[Step 1] Collecting Demonstrations")
    print("-" * 60)
    collector = SOARM100DataCollector(
        task=task,
        max_episode_steps=max_steps,
        demo_policy_fn=SOARM100PolicyController.ik_demo_policy
    )
    episodes = collector.collect_expert_demos(
        num_episodes=num_demo_episodes,
        max_steps=max_steps,
        record_video=True,
        video_episodes=3
    )
    dataset_path = collector.save_dataset(f"{output_dir}/demo_dataset.npz")

    # Step 1.5: Visualize before training
    print("\n[Step 1.5] Visualizing Before Training")
    print("-" * 60)
    visualize_before_training(collector, f"SOARM100-{task}", output_dir)

    # Evaluate random policy as baseline
    print("\n[Baseline] Evaluating Random Policy")
    print("-" * 60)

    def evaluate_random_policy(num_episodes=3):
        env = SOARM100Env(task=task, render_mode="rgb_array", max_episode_steps=max_steps)
        episode_rewards = []
        all_frames = []

        for ep in range(num_episodes):
            obs, info = env.reset()
            episode_reward = 0
            steps = 0

            for step in range(max_steps):
                action = SOARM100PolicyController.random_policy(obs)
                all_frames.append(env.render())
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                steps += 1
                if terminated or truncated:
                    break

            episode_rewards.append(episode_reward)
            print(f"Episode {ep + 1}: Reward = {episode_reward:.2f}, Steps = {steps}")

        env.close()

        # Save video
        if len(all_frames) > 0:
            import imageio
            video_path = Path(output_dir) / 'before_training_episodes.mp4'
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            imageio.mimsave(video_path, all_frames, fps=20)
            print(f"\n✓ Before-training video saved to: {video_path}")
            print(f"  Duration: {len(all_frames)/20:.1f} seconds")
            print(f"  Total frames: {len(all_frames)}")

        avg_reward = np.mean(episode_rewards)
        print(f"\nBefore-Training Performance (Random):")
        print(f"  Average Reward: {avg_reward:.2f} ± {np.std(episode_rewards):.2f}")

        return episode_rewards

    evaluate_random_policy(num_episodes=3)

    # Step 2: Create and train neural network policy
    print("\n[Step 2] Training Neural Network Policy")
    print("-" * 60)

    # Load dataset
    dataset = np.load(dataset_path)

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
        avg_loss = trainer.train_epoch(
            dataset={'observations': dataset['observations'],
                     'actions': dataset['actions']},
            batch_size=batch_size,
            shuffle=True,
        )
        training_losses.append(avg_loss)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch + 1}/{num_training_epochs}: Loss = {avg_loss:.6f}")

    # Save trained model
    model_path = f"{output_dir}/{policy_type}_policy.pt"
    trainer.save(model_path)
    print(f"\n✓ Trained model saved to: {model_path}")

    # Step 3: Evaluate trained neural network policy
    print("\n[Step 3] Evaluating Trained Neural Network Policy")
    print("-" * 60)

    def evaluate_trained_policy(num_episodes=10):
        env = SOARM100Env(task=task, render_mode="rgb_array", max_episode_steps=max_steps)
        episode_rewards = []
        episode_lengths = []
        eval_frames = []
        success_count = 0

        # Set policy to evaluation mode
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

                if ep < 2:
                    eval_frames.append(env.render())

                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                steps += 1

                if terminated or truncated:
                    break

            episode_rewards.append(episode_reward)
            episode_lengths.append(steps)

            if info['is_success']:
                success_count += 1

            print(f"Episode {ep + 1}: Reward = {episode_reward:.2f}, Steps = {steps}, Success = {info['is_success']}")

        env.close()

        # Save video
        if len(eval_frames) > 0:
            import imageio
            video_path = Path(output_dir) / 'eval_episodes.mp4'
            imageio.mimsave(video_path, eval_frames, fps=20)
            print(f"\n✓ Evaluation video saved to: {video_path}")
            print(f"  Duration: {len(eval_frames)/20:.1f} seconds")

        avg_reward = np.mean(episode_rewards)
        print(f"\nEvaluation Performance:")
        print(f"  Average Reward: {avg_reward:.2f} ± {np.std(episode_rewards):.2f}")
        print(f"  Success Rate: {success_count}/{num_episodes} ({100*success_count/num_episodes:.0f}%)")

        return episode_rewards, episode_lengths, eval_frames

    eval_rewards, eval_lengths, eval_frames = evaluate_trained_policy(num_episodes=num_eval_episodes)

    # Step 4: Visualize results
    print("\n[Step 4] Visualizing Results")
    print("-" * 60)
    plot_path = visualize_results(
        collector, training_losses, eval_rewards, eval_frames,
        f"SOARM100-{task}", output_dir
    )

    # Summary
    print("\n" + "="*60)
    print("Neural Network Training Complete!")
    print("="*60)
    print(f"\nRobot: SO-ARM100 (6-DOF with gripper)")
    print(f"Task: {task.upper()}")
    print(f"Policy: {policy_type.upper()}")
    print(f"Demonstrations: {num_demo_episodes} episodes")
    print(f"Training epochs: {num_training_epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Evaluation episodes: {num_eval_episodes}")
    print(f"Episode length: {max_steps} steps")
    print(f"Device: {device}")

    demo_avg = np.mean([ep['total_reward'] for ep in episodes])
    eval_avg = np.mean(eval_rewards)
    improvement = ((eval_avg - demo_avg) / abs(demo_avg)) * 100 if demo_avg != 0 else 0

    print(f"\nPerformance:")
    print(f"  Demo avg reward:  {demo_avg:.2f}")
    print(f"  Eval avg reward:  {eval_avg:.2f}")
    print(f"  Improvement:      {improvement:.1f}%")
    print(f"  Final train loss: {training_losses[-1]:.6f}")
    print(f"  Model parameters: {sum(p.numel() for p in policy.parameters())}")

    # Task-specific interpretation
    print(f"\nInterpretation (SO-ARM100 - {task.upper()}):")
    if task == "reach":
        print(f"  - Reward: -distance to target + 10 bonus for reaching")
        print(f"  - Success: End effector within 3cm of target")
        print(f"  - Good policy: Average reward > 5")
    elif task == "pick":
        print(f"  - Reward: -distance to cube + 5 for grasping + 10 for lifting")
        print(f"  - Success: Cube lifted above 15cm")
        print(f"  - Good policy: Average reward > 10")
    elif task == "pick_and_place":
        print(f"  - Reward: Pick phase + place phase with 20 bonus")
        print(f"  - Success: Cube in target zone")
        print(f"  - Good policy: Average reward > 15")

    if eval_avg > 5:
        print(f"  ✓ Trained policy shows GOOD performance!")
    if eval_avg > 10:
        print(f"  ✓ Trained policy shows EXCELLENT performance!")

    print(f"\n✓ Results saved to: {output_dir}/")
    print(f"✓ Trained model saved to: {model_path}")

    # Clean up
    collector.close()

    print("\n" + "="*60)
    print("Using the Trained Model")
    print("="*60)
    print(f"""
This script trained a real neural network policy using PyTorch!

Policy Architecture:
  - Type: {policy_type.upper()}
  - Parameters: {sum(p.numel() for p in policy.parameters())}
  - Training: Behavior Cloning (MSE loss)
  - Saved to: {model_path}

To use the trained model:

1. Load the policy:
   from so_arm100_policies import create_{policy_type}_policy, BehaviorCloningTrainer

   policy = create_{policy_type}_policy(obs_dim=22, action_dim=6)
   trainer = BehaviorCloningTrainer(policy, device="{device}")
   trainer.load("{model_path}")

2. Run inference:
   obs = env.reset()[0]
   action = policy.select_action(obs, deterministic=True)
   obs, reward, done, truncated, info = env.step(action)

For real SO-ARM100 hardware deployment:

1. Install LeRobot with Feetech support:
   uv pip install 'lerobot[feetech]'

2. Assemble and calibrate the robot:
   - Follow SO-ARM100 assembly guide
   - lerobot-setup-motors (configure motor IDs)
   - lerobot-calibrate (calibrate positions)

3. Deploy your trained policy:
   - Load policy in sim: policy.load_state_dict(torch.load("{model_path}"))
   - Collect real demonstrations with teleoperation
   - Fine-tune policy on real data (optional)
   - Deploy to robot with lerobot-record --policy.path=...

See README_SO_ARM100.md for detailed hardware integration instructions.
    """)


if __name__ == "__main__":
    main()
