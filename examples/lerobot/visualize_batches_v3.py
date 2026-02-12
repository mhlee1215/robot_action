"""
Batch-Level Dataset Visualization Example
==========================================

Demonstrates how to visualize individual frames and batches from v3.0 datasets.

Usage:
    # Visualize specific frames
    uv run python examples/lerobot/visualize_batches_v3.py --frames 0 100 500

    # Visualize a batch of frames
    uv run python examples/lerobot/visualize_batches_v3.py --batch

    # Visualize episode sequence
    uv run python examples/lerobot/visualize_batches_v3.py --episode 5

    # Generate animation frames
    uv run python examples/lerobot/visualize_batches_v3.py --animate 3
"""

import sys
from pathlib import Path
import argparse
import numpy as np
from typing import List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from my_mujoco.batch_visualizer import BatchVisualizer


def visualize_specific_frames():
    """Visualize specific frames with detailed information."""
    repo_root = Path(__file__).parent.parent.parent
    dataset_path = repo_root / "results" / "lerobot" / "datasets_v3" / "so_arm100_reach_v3"

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        print("\nPlease run train_so_arm100_v3.py first to collect data.")
        return

    print("="*70)
    print("Frame-Level Visualization")
    print("="*70)

    # Create visualizer (without environment for faster loading)
    viz = BatchVisualizer(dataset_path)

    # Define state/action names for SO-ARM100
    state_names = [
        'J0', 'J1', 'J2', 'J3', 'J4', 'J5',  # Positions
        'dJ0', 'dJ1', 'dJ2', 'dJ3', 'dJ4', 'dJ5',  # Velocities
        'EE_X', 'EE_Y', 'EE_Z',  # End-effector
        'T_X', 'T_Y', 'T_Z',  # Target
        'Dist', 'Time', 'Succ', 'Rew'  # Meta
    ]

    action_names = ['J0_cmd', 'J1_cmd', 'J2_cmd', 'J3_cmd', 'J4_cmd', 'J5_cmd']

    # Visualize specific frames
    frames_to_viz = [0, 100, 250, 499]  # First, mid, and last frames of first episode

    print(f"\nVisualizing frames: {frames_to_viz}")

    for frame_idx in frames_to_viz:
        print(f"\nProcessing frame {frame_idx}...")
        viz.visualize_frame(
            frame_idx=frame_idx,
            state_names=state_names,
            action_names=action_names,
            save=True
        )

    print(f"\n✓ All frame visualizations saved to: {viz.output_dir}")


def visualize_batch():
    """Visualize a batch of frames in a grid."""
    repo_root = Path(__file__).parent.parent.parent
    dataset_path = repo_root / "results" / "lerobot" / "datasets_v3" / "so_arm100_reach_v3"

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        return

    print("="*70)
    print("Batch Grid Visualization")
    print("="*70)

    viz = BatchVisualizer(dataset_path)

    # Visualize batch of frames from different episodes
    batch_frames = [0, 50, 100, 150, 500, 550, 1000, 1050]  # Frames from different episodes

    print(f"\nVisualizing batch of {len(batch_frames)} frames...")
    viz.visualize_batch(
        frame_indices=batch_frames,
        save=True
    )

    print(f"\n✓ Batch visualization saved to: {viz.output_dir}")


def visualize_episode_sequence(episode_idx: int = 0):
    """Visualize a sequence of frames from an episode."""
    repo_root = Path(__file__).parent.parent.parent
    dataset_path = repo_root / "results" / "lerobot" / "datasets_v3" / "so_arm100_reach_v3"

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        return

    print("="*70)
    print(f"Episode {episode_idx} Sequence Visualization")
    print("="*70)

    viz = BatchVisualizer(dataset_path)

    state_names = [
        'J0', 'J1', 'J2', 'J3', 'J4', 'J5',
        'dJ0', 'dJ1', 'dJ2', 'dJ3', 'dJ4', 'dJ5',
        'EE_X', 'EE_Y', 'EE_Z',
        'T_X', 'T_Y', 'T_Z',
        'Dist', 'Time', 'Succ', 'Rew'
    ]

    print(f"\nVisualizing episode {episode_idx} with 10 evenly-spaced frames...")
    viz.visualize_episode_sequence(
        episode_idx=episode_idx,
        num_frames=10,
        state_names=state_names,
        save=True
    )

    print(f"\n✓ Episode sequence saved to: {viz.output_dir}")


def visualize_with_rendering(frame_indices: List[int]):
    """Visualize frames with environment rendering."""
    repo_root = Path(__file__).parent.parent.parent
    dataset_path = repo_root / "results" / "lerobot" / "datasets_v3" / "so_arm100_reach_v3"

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        return

    print("="*70)
    print("Frame Visualization with Environment Rendering")
    print("="*70)

    # Create environment for rendering
    print("\nCreating SO-ARM100 environment for rendering...")
    env = SOARM100Env(task="reach", render_mode="rgb_array")

    # Create visualizer with environment
    viz = BatchVisualizer(dataset_path, env=env)

    state_names = [
        'J0', 'J1', 'J2', 'J3', 'J4', 'J5',
        'dJ0', 'dJ1', 'dJ2', 'dJ3', 'dJ4', 'dJ5',
        'EE_X', 'EE_Y', 'EE_Z',
        'T_X', 'T_Y', 'T_Z',
        'Dist', 'Time', 'Succ', 'Rew'
    ]

    action_names = ['J0_cmd', 'J1_cmd', 'J2_cmd', 'J3_cmd', 'J4_cmd', 'J5_cmd']

    for frame_idx in frame_indices:
        print(f"\nRendering frame {frame_idx}...")
        viz.visualize_frame(
            frame_idx=frame_idx,
            state_names=state_names,
            action_names=action_names,
            show_image=True,
            save=True
        )

    env.close()
    print(f"\n✓ Rendered visualizations saved to: {viz.output_dir}")


def generate_animation_frames(episode_idx: int = 0):
    """Generate frames for creating an animation."""
    repo_root = Path(__file__).parent.parent.parent
    dataset_path = repo_root / "results" / "lerobot" / "datasets_v3" / "so_arm100_reach_v3"

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        return

    print("="*70)
    print(f"Generating Animation Frames for Episode {episode_idx}")
    print("="*70)

    viz = BatchVisualizer(dataset_path)

    state_names = [
        'J0', 'J1', 'J2', 'J3', 'J4', 'J5',
        'dJ0', 'dJ1', 'dJ2', 'dJ3', 'dJ4', 'dJ5',
        'EE_X', 'EE_Y', 'EE_Z',
        'T_X', 'T_Y', 'T_Z',
        'Dist', 'Time', 'Succ', 'Rew'
    ]

    frame_paths = viz.create_state_evolution_animation_frames(
        episode_idx=episode_idx,
        state_names=state_names,
        save_frames=True
    )

    print(f"\n✓ Generated {len(frame_paths)} animation frames")
    print(f"\nTo create a video, run:")
    print(f"  ffmpeg -framerate 20 -pattern_type glob -i '{viz.output_dir}/animation_ep{episode_idx}/*.png' "
          f"-c:v libx264 -pix_fmt yuv420p episode_{episode_idx}_animation.mp4")


def main():
    """Main batch visualization script."""
    parser = argparse.ArgumentParser(
        description='Visualize individual frames and batches from v3.0 datasets'
    )
    parser.add_argument(
        '--frames',
        type=int,
        nargs='+',
        help='Specific frame indices to visualize'
    )
    parser.add_argument(
        '--batch',
        action='store_true',
        help='Visualize a batch of frames in a grid'
    )
    parser.add_argument(
        '--episode',
        type=int,
        help='Visualize a sequence from this episode'
    )
    parser.add_argument(
        '--animate',
        type=int,
        help='Generate animation frames for this episode'
    )

    args = parser.parse_args()

    if args.animate is not None:
        generate_animation_frames(args.animate)
    elif args.frames:
        # Visualize specific frames
        repo_root = Path(__file__).parent.parent.parent
        dataset_path = repo_root / "results" / "lerobot" / "datasets_v3" / "so_arm100_reach_v3"
        viz = BatchVisualizer(dataset_path)
        state_names = ['J0', 'J1', 'J2', 'J3', 'J4', 'J5',
                      'dJ0', 'dJ1', 'dJ2', 'dJ3', 'dJ4', 'dJ5',
                      'EE_X', 'EE_Y', 'EE_Z', 'T_X', 'T_Y', 'T_Z',
                      'Dist', 'Time', 'Succ', 'Rew']
        action_names = ['J0_cmd', 'J1_cmd', 'J2_cmd', 'J3_cmd', 'J4_cmd', 'J5_cmd']
        for frame_idx in args.frames:
            viz.visualize_frame(frame_idx, state_names, action_names, save=True)
        print(f"\n✓ Visualizations saved to: {viz.output_dir}")
    elif args.batch:
        visualize_batch()
    elif args.episode is not None:
        visualize_episode_sequence(args.episode)
    else:
        # Default: run the main demo
        visualize_specific_frames()

if __name__ == "__main__":
    main()
