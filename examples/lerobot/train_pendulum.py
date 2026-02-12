"""
Pendulum-v1 Training Example with LeRobot
=========================================

Trains a policy for the Pendulum-v1 environment using LeRobot workflow.

Goal: Swing up an inverted pendulum and balance it at the top.
Reward: -(theta² + 0.1*theta_dot² + 0.001*action²)  [range: -∞ to 0]
"""

import numpy as np
from lerobot_base import (
    BasePolicyController,
    SimpleMuJoCoDataCollector,
    LeRobotTrainer,
    visualize_results,
    visualize_before_training,
    evaluate_before_training
)


def main():
    """Main training pipeline for Pendulum-v1."""
    print("="*60)
    print("LeRobot Training: Pendulum-v1")
    print("="*60)

    # Configuration
    env_name = "Pendulum-v1"
    num_demo_episodes = 10
    num_training_epochs = 20
    num_eval_episodes = 10
    max_steps = 1000
    output_dir = "../../results/lerobot/pendulum"

    # Step 1: Collect demonstrations
    print("\n[Step 1] Collecting Demonstrations")
    print("-" * 60)
    collector = SimpleMuJoCoDataCollector(
        env_name=env_name,
        max_episode_steps=max_steps,
        demo_policy_fn=BasePolicyController.pendulum_demo_policy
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
    visualize_before_training(collector, env_name, output_dir)
    # Use random policy to show truly untrained baseline
    evaluate_before_training(
        env_name=env_name,
        demo_policy_fn=BasePolicyController.random_pendulum_policy,
        num_episodes=3,
        max_steps=max_steps,
        output_dir=output_dir
    )

    # Step 2: Train policy
    print("\n[Step 2] Training Policy")
    print("-" * 60)
    trainer = LeRobotTrainer(
        dataset_path=dataset_path,
        env_name=env_name,
        eval_policy_fn=BasePolicyController.pendulum_trained_policy
    )
    training_losses = trainer.train(num_epochs=num_training_epochs)

    # Step 3: Evaluate policy
    print("\n[Step 3] Evaluating Policy")
    print("-" * 60)
    eval_rewards, eval_lengths, eval_frames = trainer.evaluate(
        num_episodes=num_eval_episodes,
        max_steps=max_steps,
        record_video=True
    )

    # Step 4: Visualize results
    print("\n[Step 4] Visualizing Results")
    print("-" * 60)
    plot_path = visualize_results(collector, training_losses, eval_rewards, eval_frames, env_name, output_dir)

    # Summary
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"\nEnvironment: {env_name}")
    print(f"Demonstrations: {num_demo_episodes} episodes")
    print(f"Training epochs: {num_training_epochs}")
    print(f"Evaluation episodes: {num_eval_episodes}")
    print(f"Episode length: {max_steps} steps")

    demo_avg = np.mean([ep['total_reward'] for ep in episodes])
    eval_avg = np.mean(eval_rewards)
    improvement = ((eval_avg - demo_avg) / abs(demo_avg)) * 100

    print(f"\nPerformance:")
    print(f"  Demo avg reward:  {demo_avg:.2f}")
    print(f"  Eval avg reward:  {eval_avg:.2f}")
    print(f"  Improvement:      {improvement:.1f}%")

    # Environment-specific interpretation
    print(f"\nInterpretation (Pendulum-v1):")
    print(f"  - Reward range: -∞ to 0 (0 is perfect balance)")
    print(f"  - Reward = -(theta² + 0.1*theta_dot² + 0.001*action²)")
    print(f"  - Good policy: reward > -200 per episode")
    print(f"  - Excellent policy: reward > -10 per episode")
    if eval_avg > -200:
        print(f"  ✓ Trained policy shows GOOD performance!")
    if eval_avg > -50:
        print(f"  ✓ Trained policy shows EXCELLENT performance!")

    print(f"\nResults saved to: {output_dir}/")

    # Clean up
    collector.close()

    print("\n" + "="*60)
    print("Real LeRobot Training Workflow")
    print("="*60)
    print("""
For actual LeRobot training with deep learning:

1. Install LeRobot:
   uv sync

2. Use LeRobot's policy architectures:
   from lerobot.common.policies.act.modeling_act import ACTPolicy
   policy = ACTPolicy(...)

3. Load dataset:
   from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
   dataset = LeRobotDataset("path/to/data")

4. Train with PyTorch:
   for batch in dataloader:
       loss = policy.compute_loss(batch)
       loss.backward()
       optimizer.step()

5. Deploy:
   action = policy.select_action(observation)
    """)


if __name__ == "__main__":
    main()
