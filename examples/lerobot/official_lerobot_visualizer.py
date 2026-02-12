"""
Official LeRobot v3.0 Dataset Visualizer
=========================================

Complete example demonstrating LeRobot v3.0 API features:
1. Loading from Hub or local storage
2. Random access by index
3. Temporal windows (multi-frame observations)
4. DataLoader integration
5. Real-time visualization

Based on official LeRobot documentation.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path
import time
from typing import Optional, Dict
import sys

# Import official LeRobot API
try:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    LEROBOT_AVAILABLE = True
except ImportError:
    print("ERROR: lerobot not found")
    print("\nInstall lerobot >= 0.4.0:")
    print("  uv pip install lerobot")
    print("\nOr use local installation:")
    print("  cd lerobot/ && uv pip install -e .")
    LEROBOT_AVAILABLE = False
    sys.exit(1)


class LeRobotV3Visualizer:
    """
    Visualizer for LeRobot v3.0 datasets using official API.

    Features:
    - Hub and local dataset support
    - Temporal windows visualization
    - Batch processing
    - Interactive streaming playback
    """

    def __init__(self, repo_id: str, root: Optional[str] = None,
                 delta_timestamps: Optional[Dict] = None):
        """
        Initialize visualizer with official LeRobotDataset.

        Args:
            repo_id: Repository ID (e.g., "yaak-ai/L2D-v3" or "local/dataset")
            root: Local root directory (optional for Hub datasets)
            delta_timestamps: Temporal windows config
                Example: {"observation.images.front_left": [-0.2, -0.1, 0.0]}
        """
        self.repo_id = repo_id
        self.root = root
        self.delta_timestamps = delta_timestamps

        print(f"\n{'='*70}")
        print("LeRobot v3.0 Visualizer")
        print(f"{'='*70}")
        print(f"Repository: {repo_id}")
        if root:
            print(f"Root: {root}")
        if delta_timestamps:
            print(f"Temporal windows: {delta_timestamps}")

        # Load dataset using official API
        print("\nLoading dataset...")
        try:
            self.dataset = LeRobotDataset(
                repo_id=repo_id,
                root=root,
                delta_timestamps=delta_timestamps
            )
        except Exception as e:
            print(f"\nError loading dataset: {e}")
            print("\nFor local datasets:")
            print(f"  LeRobotV3Visualizer('{repo_id}', root='/path/to/dataset')")
            print("\nFor Hub datasets (requires network):")
            print(f"  LeRobotV3Visualizer('{repo_id}')")
            raise

        print(f"✓ Loaded dataset with {len(self.dataset)} frames")

        # Inspect first sample to detect features
        print("\nDetecting features...")
        sample = self.dataset[0]
        self.features = list(sample.keys())

        # Categorize features
        self.image_keys = [k for k in self.features if 'image' in k.lower()]
        self.state_keys = [k for k in self.features if 'state' in k.lower()]
        self.action_keys = [k for k in self.features if k == 'action']
        self.has_timestamp = 'timestamp' in self.features

        print(f"  Total features: {len(self.features)}")
        print(f"  Image keys: {self.image_keys}")
        print(f"  State keys: {self.state_keys}")
        print(f"  Action keys: {self.action_keys}")
        print(f"  Has timestamps: {self.has_timestamp}")

        # Check for temporal windows
        self.is_temporal = delta_timestamps is not None
        if self.is_temporal:
            # Check actual tensor shape
            for key in self.image_keys:
                shape = sample[key].shape
                if len(shape) == 4:  # [T, C, H, W]
                    print(f"  Temporal: {key} → shape {shape}")

        # Setup matplotlib
        plt.ion()

    def print_sample(self, idx: int = 0):
        """
        Print a sample to show data structure.

        Args:
            idx: Sample index
        """
        print(f"\n{'='*70}")
        print(f"Sample {idx} Structure")
        print(f"{'='*70}")

        sample = self.dataset[idx]

        for key, value in sample.items():
            if torch.is_tensor(value):
                print(f"{key}:")
                print(f"  shape: {value.shape}")
                print(f"  dtype: {value.dtype}")
                print(f"  range: [{value.min():.3f}, {value.max():.3f}]")
                if len(value.shape) <= 1:
                    print(f"  value: {value}")
            else:
                print(f"{key}: {value}")

        print(f"\n{'='*70}")

    def visualize_sample(self, idx: int, save: bool = False,
                        output_dir: Optional[Path] = None):
        """
        Visualize a single sample with all features.

        Args:
            idx: Sample index
            save: Whether to save
            output_dir: Save directory
        """
        sample = self.dataset[idx]

        # Determine layout
        n_images = len(self.image_keys)
        has_plots = len(self.state_keys) > 0 or len(self.action_keys) > 0

        if n_images > 0 and has_plots:
            # Images + plots
            fig = plt.figure(figsize=(20, 10))
            gs = GridSpec(3, max(3, n_images), figure=fig, hspace=0.3, wspace=0.3)

            # Plot images
            image_axes = []
            for i, img_key in enumerate(self.image_keys):
                ax = fig.add_subplot(gs[:2, i])
                self._plot_image(ax, sample[img_key], img_key)
                image_axes.append(ax)

            # Plot states and actions
            col_start = n_images
            if self.state_keys:
                ax_state = fig.add_subplot(gs[0, col_start:])
                self._plot_states(ax_state, sample)

            if self.action_keys:
                ax_action = fig.add_subplot(gs[1, col_start:])
                self._plot_actions(ax_action, sample)

            # Info panel
            ax_info = fig.add_subplot(gs[2, col_start:])
            self._plot_info(ax_info, sample, idx)

        elif n_images > 0:
            # Only images
            fig, axes = plt.subplots(1, n_images, figsize=(6*n_images, 6))
            if n_images == 1:
                axes = [axes]
            for ax, img_key in zip(axes, self.image_keys):
                self._plot_image(ax, sample[img_key], img_key)

        else:
            # Only plots
            fig, axes = plt.subplots(3, 1, figsize=(16, 10))
            if self.state_keys:
                self._plot_states(axes[0], sample)
            if self.action_keys:
                self._plot_actions(axes[1], sample)
            self._plot_info(axes[2], sample, idx)

        # Title
        title = f"Sample {idx} | {self.repo_id}"
        if 'timestamp' in sample:
            title += f" | t={sample['timestamp'].item():.3f}s"
        fig.suptitle(title, fontsize=14, fontweight='bold')

        plt.tight_layout()

        if save:
            if output_dir is None:
                output_dir = Path("./lerobot_viz")
            output_dir.mkdir(parents=True, exist_ok=True)
            save_path = output_dir / f"sample_{idx:06d}.png"
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

        return fig

    def _plot_image(self, ax, img_tensor, label):
        """Plot image tensor, handling temporal windows."""
        # Handle temporal windows: [T, C, H, W]
        if img_tensor.dim() == 4:
            n_frames = img_tensor.shape[0]
            # Show all frames side by side
            imgs = []
            for t in range(n_frames):
                img = img_tensor[t]
                img_np = img.permute(1, 2, 0).cpu().numpy()
                if img_np.max() <= 1.0:
                    img_np = (img_np * 255).astype(np.uint8)
                else:
                    img_np = img_np.astype(np.uint8)
                imgs.append(img_np)

            # Concatenate frames horizontally
            combined = np.concatenate(imgs, axis=1)
            ax.imshow(combined)
            ax.set_title(f"{label} (T={n_frames} frames)", fontsize=11)
        else:
            # Single frame: [C, H, W]
            img = img_tensor
            img_np = img.permute(1, 2, 0).cpu().numpy()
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
                    state = state[-1]  # Take most recent

                state_np = state.cpu().numpy()

                colors = plt.cm.viridis(np.linspace(0, 1, len(state_np)))
                bars = ax.bar(range(len(state_np)), state_np, color=colors,
                             alpha=0.7, edgecolor='black', linewidth=0.5)

                ax.set_xlabel('Dimension', fontsize=10)
                ax.set_ylabel('Value', fontsize=10)
                ax.set_title(f'State: {state_key}', fontsize=11, fontweight='bold')
                ax.grid(True, alpha=0.3, axis='y')

                # Add value labels for first few bars
                for i, (bar, val) in enumerate(zip(bars, state_np)):
                    if i < 10:  # Limit labels
                        height = bar.get_height()
                        ax.text(bar.get_x() + bar.get_width()/2., height,
                               f'{val:.2f}', ha='center', va='bottom', fontsize=7)
                break

    def _plot_actions(self, ax, sample):
        """Plot actions."""
        if 'action' in sample:
            action = sample['action']

            # Handle temporal windows
            if action.dim() > 1:
                action = action[-1]

            action_np = action.cpu().numpy()

            colors = plt.cm.plasma(np.linspace(0, 1, len(action_np)))
            bars = ax.bar(range(len(action_np)), action_np, color=colors,
                         alpha=0.7, edgecolor='black', linewidth=0.5)

            ax.set_xlabel('Dimension', fontsize=10)
            ax.set_ylabel('Value', fontsize=10)
            ax.set_title('Action', fontsize=11, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')

            # Add value labels
            for bar, val in zip(bars, action_np):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{val:.2f}', ha='center', va='bottom', fontsize=8)

    def _plot_info(self, ax, sample, idx):
        """Plot sample information."""
        ax.axis('off')

        info_text = f"Sample Information\n{'='*40}\n\n"
        info_text += f"Index: {idx}\n"

        if 'timestamp' in sample:
            info_text += f"Timestamp: {sample['timestamp'].item():.3f}s\n"

        info_text += f"\nFeatures: {len(sample)} total\n"
        info_text += f"  Images: {len(self.image_keys)}\n"
        info_text += f"  States: {len(self.state_keys)}\n"
        info_text += f"  Actions: {len(self.action_keys)}\n"

        if self.delta_timestamps:
            info_text += "\nTemporal Windows:\n"
            for key, deltas in self.delta_timestamps.items():
                info_text += f"  {key}: {deltas}\n"

        # Show shapes
        info_text += "\nShapes:\n"
        for key, value in sample.items():
            if torch.is_tensor(value):
                info_text += f"  {key}: {list(value.shape)}\n"

        ax.text(0.05, 0.95, info_text, transform=ax.transAxes,
               fontsize=9, verticalalignment='top', family='monospace',
               bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

    def stream(self, start_idx: int = 0, num_frames: Optional[int] = None,
               fps: int = 20):
        """
        Stream through dataset with real-time visualization.

        Args:
            start_idx: Starting index
            num_frames: Number of frames (None = all)
            fps: Playback speed
        """
        if num_frames is None:
            end_idx = len(self.dataset)
        else:
            end_idx = min(start_idx + num_frames, len(self.dataset))

        print(f"\n{'='*70}")
        print(f"Streaming {end_idx - start_idx} frames at {fps} FPS")
        print("Close window to stop, or press Ctrl+C")
        print(f"{'='*70}")

        frame_delay = 1.0 / fps

        try:
            for idx in range(start_idx, end_idx):
                start_time = time.time()

                plt.close('all')
                fig = self.visualize_sample(idx)
                plt.draw()
                plt.pause(0.001)

                # Check if window closed
                if not plt.fignum_exists(fig.number):
                    print("\n✓ Window closed")
                    break

                # Maintain frame rate
                elapsed = time.time() - start_time
                if elapsed < frame_delay:
                    time.sleep(frame_delay - elapsed)

        except KeyboardInterrupt:
            print("\n✓ Stream interrupted")
        finally:
            plt.ioff()
            plt.close('all')

        print(f"✓ Streamed {idx - start_idx + 1} frames")

    def demo_dataloader(self, batch_size: int = 16, num_batches: int = 3):
        """
        Demonstrate DataLoader usage (like training loop).

        Args:
            batch_size: Batch size
            num_batches: Number of batches to show
        """
        print(f"\n{'='*70}")
        print("DataLoader Demo (Training Loop Pattern)")
        print(f"{'='*70}")
        print(f"Batch size: {batch_size}")

        # Create DataLoader (official API pattern)
        dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0
        )

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Device: {device}")

        print(f"\nProcessing {num_batches} batches...\n")

        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= num_batches:
                break

            print(f"Batch {batch_idx}:")

            # Show batch structure
            for key, value in batch.items():
                if torch.is_tensor(value):
                    print(f"  {key}:")
                    print(f"    shape: {value.shape}")
                    print(f"    device: {value.device}")

                    # Show how to move to device (training pattern)
                    value_on_device = value.to(device)
                    print(f"    → moved to {device}: {value_on_device.shape}")

            print()

        print(f"✓ Processed {min(batch_idx + 1, num_batches)} batches")
        print("\nTraining loop pattern:")
        print("  for batch in dataloader:")
        print("      obs = batch['observation.state'].to(device)")
        print("      actions = batch['action'].to(device)")
        print("      images = batch['observation.images.X'].to(device)")
        print("      # model.forward(batch)")


def main():
    """CLI for LeRobot v3.0 visualizer."""
    import argparse

    parser = argparse.ArgumentParser(
        description='LeRobot v3.0 Official API Visualizer'
    )
    parser.add_argument(
        '--repo-id',
        type=str,
        default='local/test_with_images',
        help='Repository ID'
    )
    parser.add_argument(
        '--root',
        type=str,
        default='results/lerobot/datasets_v3/test_with_images',
        help='Local root directory'
    )
    parser.add_argument(
        '--temporal',
        action='store_true',
        help='Use temporal windows'
    )
    parser.add_argument(
        '--stream',
        action='store_true',
        help='Stream through dataset'
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=20,
        help='Stream FPS'
    )
    parser.add_argument(
        '--demo-dataloader',
        action='store_true',
        help='Demonstrate DataLoader usage'
    )
    parser.add_argument(
        '--print-sample',
        type=int,
        help='Print sample structure'
    )

    args = parser.parse_args()

    # Configure temporal windows if requested
    delta_timestamps = None
    if args.temporal:
        # Example: 3 frames at 0.1s intervals
        delta_timestamps = {
            "observation.state": [-0.2, -0.1, 0.0]
        }

    # Create visualizer
    viz = LeRobotV3Visualizer(
        repo_id=args.repo_id,
        root=args.root,
        delta_timestamps=delta_timestamps
    )

    # Execute requested action
    if args.print_sample is not None:
        viz.print_sample(args.print_sample)
    elif args.demo_dataloader:
        viz.demo_dataloader(batch_size=16, num_batches=3)
    elif args.stream:
        viz.stream(fps=args.fps)
    else:
        # Default: show first few samples
        viz.print_sample(0)
        print("\nVisualizing samples...")
        for idx in [0, 50, 99]:
            if idx < len(viz.dataset):
                viz.visualize_sample(idx, save=True)
        print("\n✓ Visualizations saved to ./lerobot_viz/")


if __name__ == "__main__":
    main()
