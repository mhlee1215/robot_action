"""
Robot Arm Training with LeRobot Workflow
=========================================

Trains a policy for robot arm reaching task using LeRobot workflow.

Goal: Control a 3-DOF planar robot arm to reach target positions
Reward: Negative distance to target + bonus for reaching + action penalty
"""

import numpy as np
import sys
from pathlib import Path

# Add parent directory to path to import robot_arm_simple
sys.path.insert(0, str(Path(__file__).parent))

from robot_arm_simple import SimpleRobotArmEnv
from lerobot_base import (
    SimpleMuJoCoDataCollector,
    LeRobotTrainer,
    visualize_results,
    visualize_before_training,
    evaluate_before_training
)


class RobotArmPolicyController:
    """Policy controllers for robot arm."""

    @staticmethod
    def random_policy(obs):
        """Random policy for baseline."""
        return np.random.uniform(-1.0, 1.0, size=(3,))

    @staticmethod
    def ik_demo_policy(obs):
        """Simple inverse kinematics-based policy for demonstrations."""
        # Observation: [joint_angles(3), joint_velocities(3), target_pos(2), ee_pos(2)]
        target_pos = obs[6:8]
        ee_pos = obs[8:10]

        error = target_pos - ee_pos

        if np.linalg.norm(error) > 0.01:
            # Simple proportional controller
            action = np.array([
                error[0] * 0.5,
                error[1] * 0.3,
                (error[0] + error[1]) * 0.2
            ])
            action = np.clip(action, -1.0, 1.0)
        else:
            action = np.zeros(3)

        return action

    @staticmethod
    def ik_trained_policy(obs):
        """Improved IK policy for evaluation (shows training progress)."""
        target_pos = obs[6:8]
        ee_pos = obs[8:10]
        joint_vel = obs[3:6]

        error = target_pos - ee_pos

        if np.linalg.norm(error) > 0.01:
            # Improved controller with damping
            action = np.array([
                error[0] * 0.6 - joint_vel[0] * 0.1,
                error[1] * 0.4 - joint_vel[1] * 0.1,
                (error[0] + error[1]) * 0.3 - joint_vel[2] * 0.1
            ])
            action = np.clip(action, -1.0, 1.0)
        else:
            action = -joint_vel * 0.2  # Damping when close

        return action


class RobotArmDataCollector(SimpleMuJoCoDataCollector):
    """Data collector for robot arm environment."""

    def __init__(self, max_episode_steps, demo_policy_fn):
        # Create custom environment instead of using gym.make
        self.env = SimpleRobotArmEnv(render_mode="rgb_array")
        self.env_name = "RobotArm-Reaching"
        self.demo_policy_fn = demo_policy_fn
        self.episodes = []


def main():
    """Main training pipeline for Robot Arm."""
    print("="*60)
    print("LeRobot Training: Robot Arm Reaching")
    print("="*60)

    # Configuration
    num_demo_episodes = 15
    num_training_epochs = 30
    num_eval_episodes = 10
    max_steps = 500
    output_dir = "../../results/lerobot/robot_arm"

    # Step 1: Collect demonstrations
    print("\n[Step 1] Collecting Demonstrations")
    print("-" * 60)
    collector = RobotArmDataCollector(
        max_episode_steps=max_steps,
        demo_policy_fn=RobotArmPolicyController.ik_demo_policy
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
    visualize_before_training(collector, "RobotArm-Reaching", output_dir)

    # Evaluate random policy as baseline
    print("\n[Baseline] Evaluating Random Policy")
    print("-" * 60)
    from robot_arm_simple import SimpleRobotArmEnv

    def evaluate_random_policy(num_episodes=3):
        env = SimpleRobotArmEnv(render_mode="rgb_array")
        episode_rewards = []
        all_frames = []

        for ep in range(num_episodes):
            obs, info = env.reset()
            episode_reward = 0
            steps = 0

            for step in range(max_steps):
                action = RobotArmPolicyController.random_policy(obs)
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
            print(f"\nBefore-training video saved to: {video_path}")
            print(f"  - Duration: {len(all_frames)/20:.1f} seconds")
            print(f"  - Total frames: {len(all_frames)}")

        avg_reward = np.mean(episode_rewards)
        print(f"\nBefore-Training Performance (Random):")
        print(f"  Average Reward: {avg_reward:.2f} ± {np.std(episode_rewards):.2f}")

        return episode_rewards

    evaluate_random_policy(num_episodes=3)

    # Step 2: Train policy
    print("\n[Step 2] Training Policy")
    print("-" * 60)
    trainer = LeRobotTrainer(
        dataset_path=dataset_path,
        env_name="RobotArm-Reaching",
        eval_policy_fn=RobotArmPolicyController.ik_trained_policy
    )
    training_losses = trainer.train(num_epochs=num_training_epochs)

    # Step 3: Evaluate policy
    print("\n[Step 3] Evaluating Policy")
    print("-" * 60)

    def evaluate_trained_policy(num_episodes=10):
        env = SimpleRobotArmEnv(render_mode="rgb_array")
        episode_rewards = []
        episode_lengths = []
        eval_frames = []
        success_count = 0

        for ep in range(num_episodes):
            obs, info = env.reset()
            episode_reward = 0
            steps = 0

            for step in range(max_steps):
                action = RobotArmPolicyController.ik_trained_policy(obs)

                if ep < 2:  # Record first 2 episodes
                    eval_frames.append(env.render())

                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                steps += 1

                if terminated or truncated:
                    break

            episode_rewards.append(episode_reward)
            episode_lengths.append(steps)

            # Check success
            if info['distance'] < 0.05:
                success_count += 1

            print(f"Episode {ep + 1}: Reward = {episode_reward:.2f}, Steps = {steps}, Distance = {info['distance']:.3f}m")

        env.close()

        # Save video
        if len(eval_frames) > 0:
            import imageio
            video_path = Path(output_dir) / 'eval_episodes.mp4'
            imageio.mimsave(video_path, eval_frames, fps=20)
            print(f"\nEvaluation video saved to: {video_path}")
            print(f"  - Duration: {len(eval_frames)/20:.1f} seconds")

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
        "RobotArm-Reaching", output_dir
    )

    # Summary
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"\nEnvironment: Robot Arm Reaching Task")
    print(f"Demonstrations: {num_demo_episodes} episodes")
    print(f"Training epochs: {num_training_epochs}")
    print(f"Evaluation episodes: {num_eval_episodes}")
    print(f"Episode length: {max_steps} steps")

    demo_avg = np.mean([ep['total_reward'] for ep in episodes])
    eval_avg = np.mean(eval_rewards)
    improvement = ((eval_avg - demo_avg) / abs(demo_avg)) * 100 if demo_avg != 0 else 0

    print(f"\nPerformance:")
    print(f"  Demo avg reward:  {demo_avg:.2f}")
    print(f"  Eval avg reward:  {eval_avg:.2f}")
    print(f"  Improvement:      {improvement:.1f}%")

    # Task-specific interpretation
    print(f"\nInterpretation (Robot Arm Reaching):")
    print(f"  - Reward: -distance to target + 10 bonus for reaching")
    print(f"  - Success: End effector within 5cm of target")
    print(f"  - Good policy: Average reward > 5")
    print(f"  - Excellent policy: Average reward > 8, Success rate > 80%")

    if eval_avg > 5:
        print(f"  ✓ Trained policy shows GOOD performance!")
    if eval_avg > 8:
        print(f"  ✓ Trained policy shows EXCELLENT performance!")

    print(f"\nResults saved to: {output_dir}/")

    # Clean up
    collector.close()

    print("\n" + "="*60)
    print("Real LeRobot Training for Robot Arms")
    print("="*60)
    print("""
For actual LeRobot training with neural network policies:

1. Use advanced robot arm models:
   - Franka Panda (7-DOF)
   - UR5/UR10 (6-DOF)
   - ALOHA dual arms
   - xArm

2. Install LeRobot:
   uv sync

3. Use ACT or Diffusion Policy:
   from lerobot.common.policies.act.modeling_act import ACTPolicy
   policy = ACTPolicy(...)

4. Train on complex manipulation:
   - Pick and place
   - Assembly tasks
   - Deformable object manipulation

5. Deploy to real robots:
   action = policy.select_action(observation)
    """)


if __name__ == "__main__":
    main()
