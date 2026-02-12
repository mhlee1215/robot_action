"""
Dataset Visualization Example for v3.0 Datasets
================================================

Demonstrates how to use the DatasetV3Visualizer to create
comprehensive visualizations for LeRobot v3.0 datasets.

Usage:
    python examples/lerobot/visualize_dataset_v3.py

    # Or specify a custom dataset path:
    python examples/lerobot/visualize_dataset_v3.py --dataset /path/to/dataset
"""

import sys
from pathlib import Path
import argparse

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from my_mujoco.dataset_visualizer import DatasetV3Visualizer


def visualize_so_arm100_dataset():
    """
    Visualize the SO-ARM100 v3.0 dataset with custom state/action names.
    """
    # Path to the v3.0 dataset
    repo_root = Path(__file__).parent.parent.parent
    dataset_path = repo_root / "results" / "lerobot" / "datasets_v3" / "so_arm100_reach_v3"

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        print("\nPlease run train_so_arm100_v3.py first to collect data.")
        return

    print("="*70)
    print("SO-ARM100 v3.0 Dataset Visualization")
    print("="*70)

    # Create visualizer
    viz = DatasetV3Visualizer(dataset_path)

    # Print summary
    viz.print_summary()

    # Define meaningful names for SO-ARM100
    state_names = [
        # Joint positions (6)
        'Joint 0 Pos', 'Joint 1 Pos', 'Joint 2 Pos',
        'Joint 3 Pos', 'Joint 4 Pos', 'Joint 5 Pos',
        # Joint velocities (6)
        'Joint 0 Vel', 'Joint 1 Vel', 'Joint 2 Vel',
        'Joint 3 Vel', 'Joint 4 Vel', 'Joint 5 Vel',
        # End-effector position (3)
        'EE X', 'EE Y', 'EE Z',
        # Target position (3)
        'Target X', 'Target Y', 'Target Z',
        # Distance to target, time, success flag, reward
        'Distance', 'Time', 'Success', 'Reward'
    ]

    action_names = [
        'Joint 0 Cmd', 'Joint 1 Cmd', 'Joint 2 Cmd',
        'Joint 3 Cmd', 'Joint 4 Cmd', 'Joint 5 Cmd'
    ]

    # Generate full visualization report
    viz.generate_full_report(
        state_names=state_names,
        action_names=action_names
    )


def visualize_custom_dataset(dataset_path: str):
    """
    Visualize a custom v3.0 dataset.

    Args:
        dataset_path: Path to the v3.0 dataset directory
    """
    print("="*70)
    print("Custom v3.0 Dataset Visualization")
    print("="*70)

    # Create visualizer
    viz = DatasetV3Visualizer(dataset_path)

    # Print summary
    viz.print_summary()

    # Generate full report (with default names)
    viz.generate_full_report()


def visualize_individual_plots():
    """
    Example of creating individual plots instead of a full report.
    """
    repo_root = Path(__file__).parent.parent.parent
    dataset_path = repo_root / "results" / "lerobot" / "datasets_v3" / "so_arm100_reach_v3"

    if not dataset_path.exists():
        print(f"Dataset not found: {dataset_path}")
        return

    print("="*70)
    print("Individual Plot Example")
    print("="*70)

    viz = DatasetV3Visualizer(dataset_path)

    # Create individual plots
    print("\nCreating episode statistics plot...")
    viz.plot_episode_statistics(save=True)

    print("\nCreating state distributions plot...")
    viz.plot_state_distributions(save=True)

    print("\nCreating specific episode trajectories...")
    viz.plot_trajectories(episode_indices=[0, 5, 10], save=True)

    print(f"\n✓ Individual plots saved to: {viz.output_dir}")


def main():
    """Main visualization script."""
    parser = argparse.ArgumentParser(
        description='Visualize LeRobot v3.0 datasets'
    )
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help='Path to v3.0 dataset directory (optional)'
    )
    parser.add_argument(
        '--individual',
        action='store_true',
        help='Show individual plot example instead of full report'
    )

    args = parser.parse_args()

    if args.individual:
        visualize_individual_plots()
    elif args.dataset:
        visualize_custom_dataset(args.dataset)
    else:
        visualize_so_arm100_dataset()


if __name__ == "__main__":
    main()
