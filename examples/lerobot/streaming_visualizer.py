"""
Streaming Dataset Visualizer for LeRobot v3.0
==============================================

Uses StreamingLeRobotDataset to stream data directly from Hub or local storage
and visualize in real-time with images, states, and actions.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import time
from typing import Optional, List, Dict, Any
import sys

# Import official streaming dataset
try:
    from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset
    LEROBOT_AVAILABLE = True
except ImportError:
    print("Warning: lerobot not found. Please install lerobot >= 0.4.0")
    LEROBOT_AVAILABLE = False


class StreamingDatasetVisualizer:
    """
    Real-time streaming visualization for LeRobot v3.0 datasets.

    Uses StreamingLeRobotDataset to efficiently stream data from:
    - Hugging Face Hub (no local download required)
    - Local storage
    - Custom data sources

    Features:
    - Live playback with images, states, and actions
    - Batch-wise processing
    - Memory-efficient streaming
    - Adjustable playback speed
    """

    def __init__(self, repo_id: str, root: Optional[str] = None,
                 delta_timestamps: Optional[Dict] = None,
                 split: str = "train"):
        """
        Initialize streaming visualizer.

        Args:
            repo_id: Dataset repository ID (e.g., "yaak-ai/L2D-v3")
            root: Local root directory (optional for Hub datasets)
            delta_timestamps: Temporal windows for multi-frame observations
            split: Dataset split (e.g., "train", "val")
        """
        if not LEROBOT_AVAILABLE:
            raise ImportError("lerobot >= 0.4.0 required. Install: uv pip install lerobot")

        self.repo_id = repo_id
        self.root = root
        self.split = split

        print(f"\n{'='*70}")
        print(f"Streaming Dataset Visualizer")
        print(f"{'='*70}")
        print(f"Dataset: {repo_id}")
        if root:
            print(f"Root: {root}")
        print(f"Split: {split}")

        # Create streaming dataset
        print("\nInitializing streaming dataset...")
        try:
            self.dataset = StreamingLeRobotDataset(
                repo_id=repo_id,
                root=root,
                split=split,
                delta_timestamps=delta_timestamps
            )
        except Exception as e:
            print(f"\nError: {e}")
            print("\nFor local datasets, ensure the path is correct:")
            print(f"  StreamingDatasetVisualizer('{repo_id}', root='/path/to/dataset')")
            raise

        print(f"✓ Streaming dataset ready")

        # Detect features by sampling first item
        print("\nDetecting features...")
        first_sample = next(iter(self.dataset))
        self.features = list(first_sample.keys())

        # Categorize features
        self.image_keys = [k for k in self.features if 'image' in k.lower()]
        self.state_keys = [k for k in self.features if 'state' in k.lower()]
        self.action_keys = [k for k in self.features if k == 'action']

        print(f"  Total features: {len(self.features)}")
        print(f"  Images: {self.image_keys}")
        print(f"  States: {self.state_keys}")
        print(f"  Actions: {self.action_keys}")

        # Setup matplotlib
        plt.ion()

    def stream_playback(self, batch_size: int = 1, fps: int = 20,
                       max_frames: Optional[int] = None):
        """
        Stream through dataset with live visualization.

        Args:
            batch_size: Frames per batch (1 for smooth playback)
            fps: Playback speed (frames per second)
            max_frames: Maximum frames to show (None = all available)
        """
        print(f"\n{'='*70}")
        print(f"Streaming Playback")
        print(f"{'='*70}")
        print(f"Batch size: {batch_size}")
        print(f"FPS: {fps}")
        print("Close window to stop, or press Ctrl+C")

        # Create dataloader for batch processing
        dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=batch_size,
            num_workers=0,
            shuffle=False
        )

        frame_delay = 1.0 / fps
        frame_count = 0

        # Create figure
        fig = self._create_figure()

        try:
            for batch in dataloader:
                if max_frames and frame_count >= max_frames:
                    break

                start_time = time.time()

                # Visualize first item in batch
                self._update_visualization(fig, batch, batch_idx=0)

                frame_count += 1

                # Maintain frame rate
                elapsed = time.time() - start_time
                if elapsed < frame_delay:
                    time.sleep(frame_delay - elapsed)

                # Check if window was closed
                if not plt.fignum_exists(fig.number):
                    print("\n✓ Window closed")
                    break

        except KeyboardInterrupt:
            print("\n✓ Stream interrupted by user")
        except StopIteration:
            print(f"\n✓ Reached end of dataset ({frame_count} frames)")
        finally:
            plt.ioff()
            plt.close('all')

        print(f"✓ Streamed {frame_count} frames")

    def _create_figure(self):
        """Create the matplotlib figure layout."""
        has_images = len(self.image_keys) > 0
        has_states = len(self.state_keys) > 0
        has_actions = len(self.action_keys) > 0

        if has_images:
            n_images = len(self.image_keys)
            fig = plt.figure(figsize=(18, 8))
            gs = fig.add_gridspec(2, max(3, n_images), hspace=0.3, wspace=0.3)

            # Create image axes
            self.image_axes = []
            for i in range(n_images):
                ax = fig.add_subplot(gs[:, i])
                self.image_axes.append(ax)

            # Create plot axes
            col_offset = n_images
            if has_states:
                self.state_ax = fig.add_subplot(gs[0, col_offset:])
            else:
                self.state_ax = None

            if has_actions:
                self.action_ax = fig.add_subplot(gs[1, col_offset:])
            else:
                self.action_ax = None

        else:
            # No images - just plots
            fig, axes = plt.subplots(2, 1, figsize=(16, 8))
            self.state_ax = axes[0] if has_states else None
            self.action_ax = axes[1] if has_actions else None
            self.image_axes = []

        return fig

    def _update_visualization(self, fig, batch, batch_idx=0):
        """Update the visualization with new batch data."""
        # Extract single sample from batch
        sample = {k: v[batch_idx] for k, v in batch.items()}

        # Clear axes
        for ax in self.image_axes:
            ax.clear()
        if self.state_ax:
            self.state_ax.clear()
        if self.action_ax:
            self.action_ax.clear()

        # Update title
        title = f"Streaming: {self.repo_id}"
        if 'timestamp' in sample:
            title += f" | t={sample['timestamp'].item():.3f}s"
        fig.suptitle(title, fontsize=14, fontweight='bold')

        # Plot images
        for ax, img_key in zip(self.image_axes, self.image_keys):
            if img_key in sample:
                self._plot_image(ax, sample[img_key], img_key)

        # Plot states
        if self.state_ax:
            self._plot_states(self.state_ax, sample)

        # Plot actions
        if self.action_ax:
            self._plot_actions(self.action_ax, sample)

        plt.tight_layout()
        plt.draw()
        plt.pause(0.001)

    def _plot_image(self, ax, image_tensor, label):
        """Plot image tensor."""
        # Handle temporal windows [T, C, H, W]
        if image_tensor.dim() == 4:
            img = image_tensor[-1]  # Last frame
        else:
            img = image_tensor  # [C, H, W]

        # Convert to numpy: [H, W, C]
        img_np = img.permute(1, 2, 0).cpu().numpy()

        # Scale to [0, 255] if needed
        if img_np.max() <= 1.0:
            img_np = (img_np * 255).astype(np.uint8)
        else:
            img_np = img_np.astype(np.uint8)

        ax.imshow(img_np)
        ax.set_title(label, fontsize=11)
        ax.axis('off')

    def _plot_states(self, ax, sample):
        """Plot state observations."""
        for state_key in self.state_keys:
            if state_key in sample:
                state = sample[state_key]

                # Handle temporal windows
                if state.dim() > 1:
                    state = state[-1]

                state_np = state.cpu().numpy()

                colors = plt.cm.viridis(np.linspace(0, 1, len(state_np)))
                ax.bar(range(len(state_np)), state_np, color=colors, alpha=0.7, edgecolor='black')
                ax.set_xlabel('Dimension', fontsize=10)
                ax.set_ylabel('Value', fontsize=10)
                ax.set_title(f'State: {state_key}', fontsize=11)
                ax.grid(True, alpha=0.3, axis='y')
                break  # Only plot first state key

    def _plot_actions(self, ax, sample):
        """Plot actions."""
        if 'action' in sample:
            action = sample['action']

            # Handle temporal windows
            if action.dim() > 1:
                action = action[-1]

            action_np = action.cpu().numpy()

            colors = plt.cm.plasma(np.linspace(0, 1, len(action_np)))
            ax.bar(range(len(action_np)), action_np, color=colors, alpha=0.7, edgecolor='black')
            ax.set_xlabel('Dimension', fontsize=10)
            ax.set_ylabel('Value', fontsize=10)
            ax.set_title('Action', fontsize=11)
            ax.grid(True, alpha=0.3, axis='y')

    def process_batches(self, batch_size: int = 16, num_batches: int = 10):
        """
        Process and analyze batches (non-visual).

        Args:
            batch_size: Batch size
            num_batches: Number of batches to process
        """
        print(f"\n{'='*70}")
        print(f"Batch Processing")
        print(f"{'='*70}")

        dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=batch_size,
            num_workers=0,
            shuffle=False
        )

        for i, batch in enumerate(dataloader):
            if i >= num_batches:
                break

            print(f"\nBatch {i}:")
            print(f"  Batch size: {len(next(iter(batch.values())))}")

            for key, value in batch.items():
                if torch.is_tensor(value):
                    print(f"  {key}: shape={value.shape}, dtype={value.dtype}")

                    # Show value range for non-image tensors
                    if 'image' not in key.lower():
                        print(f"    range=[{value.min():.3f}, {value.max():.3f}]")

        print(f"\n✓ Processed {min(i+1, num_batches)} batches")


def main():
    """Example usage and CLI."""
    import argparse

    parser = argparse.ArgumentParser(
        description='Stream and visualize LeRobot v3.0 datasets'
    )
    parser.add_argument(
        '--repo-id',
        type=str,
        default='local/test_with_images',
        help='Dataset repository ID (e.g., "yaak-ai/L2D-v3")'
    )
    parser.add_argument(
        '--root',
        type=str,
        default='results/lerobot/datasets_v3/test_with_images',
        help='Local root directory (for local datasets)'
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=20,
        help='Playback FPS (default: 20)'
    )
    parser.add_argument(
        '--max-frames',
        type=int,
        help='Maximum frames to display (default: unlimited)'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=1,
        help='Batch size (default: 1 for smooth playback)'
    )
    parser.add_argument(
        '--process-batches',
        action='store_true',
        help='Process batches without visualization'
    )
    parser.add_argument(
        '--num-batches',
        type=int,
        default=10,
        help='Number of batches to process (default: 10)'
    )

    args = parser.parse_args()

    if not LEROBOT_AVAILABLE:
        print("\nError: lerobot not installed")
        print("Install with: uv pip install lerobot")
        return

    # Create visualizer
    viz = StreamingDatasetVisualizer(
        repo_id=args.repo_id,
        root=args.root
    )

    if args.process_batches:
        # Non-visual batch processing
        viz.process_batches(
            batch_size=args.batch_size if args.batch_size > 1 else 16,
            num_batches=args.num_batches
        )
    else:
        # Visual streaming playback
        viz.stream_playback(
            batch_size=args.batch_size,
            fps=args.fps,
            max_frames=args.max_frames
        )


if __name__ == "__main__":
    main()
