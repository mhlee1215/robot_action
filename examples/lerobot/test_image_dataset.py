"""
Quick test script to collect a small dataset with images and visualize it.
"""

import sys
from pathlib import Path

# Add paths
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from so_arm100_env import SOARM100Env
from simple_v3_dataset import collect_demonstrations
from my_mujoco.batch_visualizer import BatchVisualizer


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


if __name__ == "__main__":
    import numpy as np

    print("="*70)
    print("Test: Dataset with Images")
    print("="*70)

    # Create environment with rendering
    print("\nCreating environment...")
    env = SOARM100Env(task="reach", render_mode="rgb_array", max_episode_steps=50)

    # Collect 2 episodes with images
    print("\nCollecting demonstrations with images...")
    collector, stats = collect_demonstrations(
        env=env,
        policy_fn=ik_demo_policy,
        num_episodes=2,
        max_steps=50,
        task_description="SO-ARM100 reach task",
        repo_id="local/test_with_images",
        fps=20,
        save_images=True  # Enable image saving
    )

    collector.finalize()
    env.close()

    # Visualize
    print("\n" + "="*70)
    print("Visualizing frames with images...")
    print("="*70)

    viz = BatchVisualizer(collector.root)

    state_names = [
        'J0', 'J1', 'J2', 'J3', 'J4', 'J5',
        'dJ0', 'dJ1', 'dJ2', 'dJ3', 'dJ4', 'dJ5',
        'EE_X', 'EE_Y', 'EE_Z',
        'T_X', 'T_Y', 'T_Z',
        'Dist', 'Time', 'Succ', 'Rew'
    ]

    action_names = ['J0_cmd', 'J1_cmd', 'J2_cmd', 'J3_cmd', 'J4_cmd', 'J5_cmd']

    # Visualize a few frames
    for frame_idx in [0, 10, 20]:
        viz.visualize_frame(frame_idx, state_names, action_names, save=True)

    print(f"\n✓ Test complete! Visualizations saved to: {viz.output_dir}")
    print(f"\nCheck the images - they should include robot visualizations!")
