"""
Official LeRobot v3.0 Dataset Visualizer
=========================================

Uses the official LeRobotDataset class from lerobot >= 0.4.0
to visualize datasets with images, states, and actions.

Compatible with datasets from Hugging Face Hub and local storage.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
from typing import Optional, List, Dict, Any
import sys

# Import official LeRobotDataset
try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    LEROBOT_AVAILABLE = True
except ImportError:
    print("Warning: lerobot not found. Please install lerobot >= 0.4.0")
    print("  uv pip install lerobot")
    LEROBOT_AVAILABLE = False


class LeRobotVisualizer:
    """
    Visualize LeRobot v3.0 datasets using the official LeRobotDataset API.

    Supports:
    - Local datasets
    - Hugging Face Hub datasets
    - Images, states, and actions
    - Streaming playback
    - Batch visualization
    """

    def __init__(self, repo_id: str, root: Optional[str] = None,
                 delta_timestamps: Optional[Dict] = None):
        """
        Initialize visualizer with official LeRobotDataset.

        Args:
            repo_id: Dataset repository ID (e.g., "yaak-ai/L2D-v3" or "local/dataset")
            root: Local root directory (for local datasets)
            delta_timestamps: Temporal windows for observations
        """
        if not LEROBOT_AVAILABLE:
            raise ImportError("lerobot >= 0.4.0 is required. Install with: uv pip install lerobot")

        self.repo_id = repo_id
        self.root = root
        self.delta_timestamps = delta_timestamps

        print(f"\nLoading LeRobot v3.0 dataset: {repo_id}")
        if root:
            print(f"  Root: {root}")

        # Load dataset using official API
        try:
            self.dataset = LeRobotDataset(
                repo_id=repo_id,
                root=root,
                delta_timestamps=delta_timestamps
            )
        except Exception as e:
            print(f"\nError loading dataset: {e}")
            print("\nTip: For local datasets, use root parameter:")
            print(f"  LeRobotVisualizer('{repo_id}', root='/path/to/dataset')")
            raise

        print(f"✓ Loaded dataset with {len(self.dataset)} frames")

        # Detect features
        sample = self.dataset[0]
        self.features = list(sample.keys())

        # Detect image keys
        self.image_keys = [k for k in self.features if 'image' in k.lower()]

        # Detect state keys
        self.state_keys = [k for k in self.features if 'state' in k.lower()]

        # Detect action keys
        self.action_keys = [k for k in self.features if k == 'action']

        print(f"  Features: {len(self.features)}")
        print(f"  Images: {self.image_keys}")
        print(f"  States: {self.state_keys}")
        print(f"  Actions: {self.action_keys}")

        # Setup matplotlib
        plt.ion()

    def visualize_sample(self, idx: int, save: bool = False, output_dir: Optional[Path] = None):
        """
        Visualize a single sample from the dataset.

        Args:
            idx: Sample index
            save: Whether to save the visualization
            output_dir: Directory to save (default: ./visualizations)
        """
        sample = self.dataset[idx]

        # Determine layout based on available data
        has_images = len(self.image_keys) > 0
        has_states = len(self.state_keys) > 0
        has_actions = len(self.action_keys) > 0

        if has_images:
            n_images = len(self.image_keys)
            if has_states or has_actions:
                # Images + plots
                fig = plt.figure(figsize=(18, 8))
                gs = fig.add_gridspec(2, max(3, n_images), hspace=0.3, wspace=0.3)

                # Plot images
                for i, img_key in enumerate(self.image_keys):
                    ax = fig.add_subplot(gs[:, i])
                    self._plot_image(ax, sample[img_key], img_key)

                # Plot states and actions
                col_offset = n_images
                if has_states:
                    ax_state = fig.add_subplot(gs[0, col_offset:])
                    self._plot_state(ax_state, sample)

                if has_actions:
                    ax_action = fig.add_subplot(gs[1, col_offset:])
                    self._plot_action(ax_action, sample)
            else:
                # Only images
                fig, axes = plt.subplots(1, n_images, figsize=(6*n_images, 6))
                if n_images == 1:
                    axes = [axes]
                for ax, img_key in zip(axes, self.image_keys):
                    self._plot_image(ax, sample[img_key], img_key)
        else:
            # No images, just plots
            fig, axes = plt.subplots(2, 1, figsize=(16, 8))
            if has_states:
                self._plot_state(axes[0], sample)
            if has_actions:
                self._plot_action(axes[1], sample)

        # Title
        title = f"Sample {idx}"
        if 'timestamp' in sample:
            title += f" | t={sample['timestamp']:.3f}s"
        fig.suptitle(title, fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save:
            if output_dir is None:
                output_dir = Path("./visualizations")
            output_dir.mkdir(parents=True, exist_ok=True)
            save_path = output_dir / f"sample_{idx:06d}.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

        return fig

    def _plot_image(self, ax, image_tensor, label):
        """Plot an image tensor."""
        # Convert from [C, H, W] or [T, C, H, W] to displayable format
        if image_tensor.dim() == 4:  # Temporal window
            # Show last frame
            img = image_tensor[-1]
        else:
            img = image_tensor

        # Convert [C, H, W] to [H, W, C]
        img_np = img.permute(1, 2, 0).cpu().numpy()

        # Convert from [0, 1] to [0, 255] if needed
        if img_np.max() <= 1.0:
            img_np = (img_np * 255).astype(np.uint8)
        else:
            img_np = img_np.astype(np.uint8)

        ax.imshow(img_np)
        ax.set_title(label, fontsize=12)
        ax.axis('off')

    def _plot_state(self, ax, sample):
        """Plot state observations."""
        for state_key in self.state_keys:
            if state_key in sample:
                state = sample[state_key]

                # Handle temporal windows
                if state.dim() > 1:
                    state = state[-1]  # Take last frame

                state_np = state.cpu().numpy()

                colors = plt.cm.viridis(np.linspace(0, 1, len(state_np)))
                ax.bar(range(len(state_np)), state_np, color=colors, alpha=0.7, edgecolor='black')
                ax.set_xlabel('Dimension', fontsize=11)
                ax.set_ylabel('Value', fontsize=11)
                ax.set_title(f'State: {state_key}', fontsize=12)
                ax.grid(True, alpha=0.3, axis='y')

    def _plot_action(self, ax, sample):
        """Plot actions."""
        if 'action' in sample:
            action = sample['action']

            # Handle temporal windows
            if action.dim() > 1:
                action = action[-1]

            action_np = action.cpu().numpy()

            colors = plt.cm.plasma(np.linspace(0, 1, len(action_np)))
            ax.bar(range(len(action_np)), action_np, color=colors, alpha=0.7, edgecolor='black')
            ax.set_xlabel('Dimension', fontsize=11)
            ax.set_ylabel('Value', fontsize=11)
            ax.set_title('Action', fontsize=12)
            ax.grid(True, alpha=0.3, axis='y')

    def stream(self, start_idx: int = 0, num_frames: Optional[int] = None,
               fps: int = 20):
        """
        Stream through dataset like a video.

        Args:
            start_idx: Starting frame index
            num_frames: Number of frames to show (None = all)
            fps: Playback speed
        """
        if num_frames is None:
            end_idx = len(self.dataset)
        else:
            end_idx = min(start_idx + num_frames, len(self.dataset))

        print(f"\nStreaming {end_idx - start_idx} frames at {fps} FPS")
        print("Close window to stop.")

        frame_delay = 1.0 / fps

        # Create initial figure
        fig = self.visualize_sample(start_idx)

        try:
            for idx in range(start_idx, end_idx):
                start_time = time.time()

                # Update visualization
                plt.close('all')
                fig = self.visualize_sample(idx)
                plt.draw()
                plt.pause(0.001)

                # Check if window was closed
                if not plt.fignum_exists(fig.number):
                    print("\nWindow closed.")
                    break

                # Maintain frame rate
                elapsed = time.time() - start_time
                if elapsed < frame_delay:
                    time.sleep(frame_delay - elapsed)

        except KeyboardInterrupt:
            print("\nStream interrupted.")
        finally:
            plt.ioff()
            print("✓ Stream complete")

    def create_dataloader(self, batch_size: int = 16, shuffle: bool = True,
                         num_workers: int = 0):
        """
        Create a PyTorch DataLoader for batch processing.

        Args:
            batch_size: Batch size
            shuffle: Whether to shuffle
            num_workers: Number of worker processes

        Returns:
            torch.utils.data.DataLoader
        """
        return torch.utils.data.DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=num_workers
        )

    def visualize_batch(self, batch_size: int = 8, save: bool = False):
        """
        Visualize a batch of samples.

        Args:
            batch_size: Number of samples in batch
            save: Whether to save
        """
        dataloader = self.create_dataloader(batch_size=batch_size, shuffle=False, num_workers=0)

        batch = next(iter(dataloader))

        print(f"\nBatch shape:")
        for key, value in batch.items():
            print(f"  {key}: {value.shape}")

        # Visualize first sample from batch
        print(f"\nVisualizing first sample from batch...")

        # Extract first sample
        first_sample = {k: v[0] for k, v in batch.items()}

        fig = self.visualize_sample(0)

        if save:
            output_dir = Path("./visualizations")
            output_dir.mkdir(parents=True, exist_ok=True)
            save_path = output_dir / f"batch_sample.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

    def print_stats(self):
        """Print dataset statistics."""
        print(f"\n{'='*70}")
        print(f"Dataset Statistics: {self.repo_id}")
        print(f"{'='*70}")

        print(f"\nTotal frames: {len(self.dataset)}")
        print(f"\nFeatures:")
        for feature in self.features:
            print(f"  - {feature}")

        # Sample first frame to get shapes
        sample = self.dataset[0]

        print(f"\nFeature shapes:")
        for key, value in sample.items():
            if torch.is_tensor(value):
                print(f"  {key}: {value.shape} ({value.dtype})")
            else:
                print(f"  {key}: {type(value)}")

        print(f"\n{'='*70}")


def main():
    """Example usage."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Visualize LeRobot v3.0 datasets'
    )
    parser.add_argument(
        '--repo-id',
        type=str,
        default='local/test_with_images',
        help='Dataset repository ID'
    )
    parser.add_argument(
        '--root',
        type=str,
        default='results/lerobot/datasets_v3/test_with_images',
        help='Local root directory for local datasets'
    )
    parser.add_argument(
        '--stream',
        action='store_true',
        help='Stream through dataset'
    )
    parser.add_argument(
        '--frames',
        type=int,
        nargs='+',
        help='Visualize specific frames'
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=20,
        help='Stream FPS'
    )
    parser.add_argument(
        '--stats',
        action='store_true',
        help='Print dataset statistics'
    )

    args = parser.parse_args()

    if not LEROBOT_AVAILABLE:
        print("\nError: lerobot not installed")
        print("Install with: uv pip install lerobot")
        return

    # Create visualizer
    viz = LeRobotVisualizer(repo_id=args.repo_id, root=args.root)

    if args.stats:
        viz.print_stats()
    elif args.stream:
        viz.stream(fps=args.fps)
    elif args.frames:
        for idx in args.frames:
            viz.visualize_sample(idx, save=True)
    else:
        # Default: show first few frames
        viz.print_stats()
        print("\nVisualizing first 3 frames...")
        for idx in [0, 50, 99]:
            if idx < len(viz.dataset):
                viz.visualize_sample(idx, save=True)


if __name__ == "__main__":
    main()
