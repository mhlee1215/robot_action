"""
Streaming Dataset Visualization Example
========================================

Demonstrates streaming visualization of dataset with images.

Usage:
    # Stream through entire dataset
    uv run python examples/lerobot/stream_dataset.py

    # Stream a specific episode
    uv run python examples/lerobot/stream_dataset.py --episode 0

    # Stream with custom FPS
    uv run python examples/lerobot/stream_dataset.py --episode 1 --fps 30

    # Show batch statistics
    uv run python examples/lerobot/stream_dataset.py --stats
"""

import sys
from pathlib import Path
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from my_mujoco.streaming_visualizer import StreamingVisualizer


def stream_full_dataset():
    """Stream through the entire dataset with images."""
    repo_root = Path(__file__).parent.parent.parent
    dataset_path = repo_root / "results" / "lerobot" / "datasets_v3" / "test_with_images"

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        print("\nRun test_image_dataset.py first to create a dataset with images.")
        return

    print("="*70)
    print("Streaming Dataset Visualization")
    print("="*70)

    # Create streaming visualizer
    viz = StreamingVisualizer(dataset_path, batch_size=1)

    # Define names for SO-ARM100
    state_names = [
        'J0', 'J1', 'J2', 'J3', 'J4', 'J5',
        'dJ0', 'dJ1', 'dJ2', 'dJ3', 'dJ4', 'dJ5',
        'EE_X', 'EE_Y', 'EE_Z',
        'T_X', 'T_Y', 'T_Z',
        'Dist', 'Time', 'Succ', 'Rew'
    ]

    action_names = ['J0_cmd', 'J1_cmd', 'J2_cmd', 'J3_cmd', 'J4_cmd', 'J5_cmd']

    # Stream first 100 frames at 20 FPS
    viz.visualize_stream(
        start_idx=0,
        num_frames=100,
        fps=20,
        state_names=state_names,
        action_names=action_names
    )


def stream_single_episode(episode_idx: int, fps: int = 20):
    """Stream a single episode."""
    repo_root = Path(__file__).parent.parent.parent
    dataset_path = repo_root / "results" / "lerobot" / "datasets_v3" / "test_with_images"

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        return

    # Create visualizer
    viz = StreamingVisualizer(dataset_path, batch_size=1)

    # Define names
    state_names = [
        'J0', 'J1', 'J2', 'J3', 'J4', 'J5',
        'dJ0', 'dJ1', 'dJ2', 'dJ3', 'dJ4', 'dJ5',
        'EE_X', 'EE_Y', 'EE_Z',
        'T_X', 'T_Y', 'T_Z',
        'Dist', 'Time', 'Succ', 'Rew'
    ]

    action_names = ['J0_cmd', 'J1_cmd', 'J2_cmd', 'J3_cmd', 'J4_cmd', 'J5_cmd']

    # Stream episode
    viz.stream_episode(
        episode_idx=episode_idx,
        fps=fps,
        state_names=state_names,
        action_names=action_names
    )


def show_batch_stats(num_batches: int = 10, batch_size: int = 8):
    """Show statistics for batches."""
    repo_root = Path(__file__).parent.parent.parent
    dataset_path = repo_root / "results" / "lerobot" / "datasets_v3" / "test_with_images"

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        return

    print("="*70)
    print("Dataset Batch Statistics")
    print("="*70)

    viz = StreamingVisualizer(dataset_path, batch_size=batch_size)
    viz.print_batch_stats(num_batches=num_batches)


def main():
    """Main streaming demo."""
    parser = argparse.ArgumentParser(
        description='Stream dataset visualization with images'
    )
    parser.add_argument(
        '--episode',
        type=int,
        help='Stream a specific episode'
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=20,
        help='Playback FPS (default: 20)'
    )
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Show batch statistics instead of streaming'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=8,
        help='Batch size for statistics (default: 8)'
    )

    args = parser.parse_args()

    if args.stats:
        show_batch_stats(num_batches=10, batch_size=args.batch_size)
    elif args.episode is not None:
        stream_single_episode(args.episode, args.fps)
    else:
        stream_full_dataset()


if __name__ == "__main__":
    main()
