"""
Streaming DataLoader Demo for LeRobot v3.0
===========================================

Demonstrates StreamingLeRobotDataset usage pattern based on official API:
- Direct Hub streaming (no download required)
- Temporal windows support
- DataLoader integration
- Real-time visualization

Official pattern:
    from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset

    dataset = StreamingLeRobotDataset(
        repo_id="yaak-ai/L2D-v3",
        delta_timestamps=delta_timestamps,
        streaming=True,
        buffer_size=1000,
    )
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import time
from typing import Optional, Dict
import sys

# Import official streaming dataset
try:
    from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset
    LEROBOT_AVAILABLE = True
except ImportError:
    print("ERROR: StreamingLeRobotDataset not found")
    print("\nInstall lerobot >= 0.4.0:")
    print("  uv pip install lerobot")
    print("\nOr use local installation:")
    print("  cd lerobot/ && uv pip install -e .")
    LEROBOT_AVAILABLE = False
    sys.exit(1)


class StreamingDataLoader:
    """
    Streaming DataLoader demonstrating official LeRobot v3.0 API.

    Based on official documentation:
        dataset = StreamingLeRobotDataset(
            repo_id="yaak-ai/L2D-v3",
            delta_timestamps=delta_timestamps,
            streaming=True,
            buffer_size=1000,
        )
    """

    def __init__(self, repo_id: str, delta_timestamps: Optional[Dict] = None,
                 streaming: bool = True, buffer_size: int = 1000):
        """
        Initialize streaming dataloader.

        Args:
            repo_id: Dataset repository ID (e.g., "yaak-ai/L2D-v3")
            delta_timestamps: Temporal windows config
                Example: {"observation.image": [-1.0, -0.5, 0.0]}
            streaming: Enable streaming mode
            buffer_size: Buffer size for streaming
        """
        self.repo_id = repo_id

        print(f"\n{'='*70}")
        print("StreamingLeRobotDataset Demo")
        print(f"{'='*70}")
        print(f"Repository: {repo_id}")
        print(f"Streaming: {streaming}")
        print(f"Buffer size: {buffer_size}")
        if delta_timestamps:
            print(f"Temporal windows: {delta_timestamps}")

        # Create streaming dataset using official API
        print("\nCreating StreamingLeRobotDataset...")
        try:
            self.dataset = StreamingLeRobotDataset(
                repo_id=repo_id,
                delta_timestamps=delta_timestamps,
                streaming=streaming,
                buffer_size=buffer_size,
            )
        except Exception as e:
            print(f"\nError: {e}")
            print("\nUsage:")
            print(f'  StreamingDataLoader("{repo_id}")')
            print("\nWith temporal windows:")
            print('  delta_timestamps = {"observation.image": [-1.0, -0.5, 0.0]}')
            print(f'  StreamingDataLoader("{repo_id}", delta_timestamps=delta_timestamps)')
            raise

        print("✓ StreamingLeRobotDataset ready")

        # Inspect first sample (streaming datasets are iterable)
        print("\nDetecting features from first sample...")
        self.features = []
        self.image_keys = []
        self.state_keys = []
        self.action_keys = []

        try:
            # Use enumerate to safely get first sample
            sample_found = False
            for _, first_sample in enumerate(self.dataset):
                self.features = list(first_sample.keys())

                # Categorize features
                self.image_keys = [k for k in self.features if 'image' in k.lower()]
                self.state_keys = [k for k in self.features if 'state' in k.lower()]
                self.action_keys = [k for k in self.features if k == 'action']

                print(f"  Features: {len(self.features)}")
                print(f"  Image keys: {self.image_keys}")
                print(f"  State keys: {self.state_keys}")
                print(f"  Action keys: {self.action_keys}")

                # Check for episode/frame indices
                if 'episode_index' in first_sample:
                    print(f"  Episode index: {first_sample['episode_index']}")
                if 'frame_index' in first_sample:
                    print(f"  Frame index: {first_sample['frame_index']}")

                sample_found = True
                break  # Only need first sample

            if not sample_found:
                print("  Warning: Could not retrieve any samples during initialization")
                print("  The dataset may be empty or inaccessible")
                print("  Will attempt lazy feature detection during first operation")

        except Exception as e:
            print(f"  Warning: Error during feature detection: {e}")
            print("  Will attempt lazy feature detection during first operation")

        # Setup matplotlib for visualization
        plt.ion()

    def check_dataset_status(self):
        """
        Check dataset status and print diagnostic information.
        """
        print(f"\n{'='*70}")
        print("Dataset Status Check")
        print(f"{'='*70}")
        print(f"Repository ID: {self.repo_id}")
        print(f"Dataset object: {type(self.dataset)}")
        print(f"Dataset object exists: {self.dataset is not None}")

        # Try to get dataset info
        if hasattr(self.dataset, '__len__'):
            try:
                print(f"Dataset length: {len(self.dataset)}")
            except Exception as e:
                print(f"Cannot get dataset length: {e}")
        else:
            print("Dataset is streaming (no __len__)")

        # Check if iterable
        print(f"Dataset is iterable: {hasattr(self.dataset, '__iter__')}")

        # Try to iterate once
        print("\nAttempting to retrieve first sample...")
        try:
            count = 0
            for i, item in enumerate(self.dataset):
                print(f"  ✓ Retrieved sample {i}")
                print(f"  Keys: {list(item.keys())}")

                # Show some details
                for key, value in item.items():
                    if hasattr(value, 'shape'):
                        print(f"    {key}: shape={value.shape}, dtype={value.dtype}")
                    elif isinstance(value, (int, float, str)):
                        print(f"    {key}: {value}")

                count += 1
                if i >= 2:  # Just get first 3 samples
                    break

            if count == 0:
                print("  ✗ No samples retrieved!")
                print("  Dataset appears empty or inaccessible")
            else:
                print(f"\n✓ Successfully retrieved {count} sample(s)")
                print("  Dataset is working correctly")

        except Exception as e:
            print(f"  ✗ Error retrieving samples: {e}")
            import traceback
            traceback.print_exc()

        print(f"{'='*70}\n")

    def demo_iteration(self, num_samples: int = 10):
        """
        Demonstrate iterating through streaming dataset.

        Args:
            num_samples: Number of samples to iterate
        """
        print(f"\n{'='*70}")
        print("Streaming Iteration Demo")
        print(f"{'='*70}")
        print(f"Iterating first {num_samples} samples...\n")

        try:
            count = 0
            for i, item in enumerate(self.dataset):
                # Lazy feature detection if not done during init
                if not self.features and i == 0:
                    self.features = list(item.keys())
                    self.image_keys = [k for k in self.features if 'image' in k.lower()]
                    self.state_keys = [k for k in self.features if 'state' in k.lower()]
                    self.action_keys = [k for k in self.features if k == 'action']
                    print(f"Detected features: {len(self.features)}\n")

                ep_idx = item.get('episode_index', 'N/A')
                frame_idx = item.get('frame_index', 'N/A')
                print(f"Sample {i}: Episode {ep_idx} Frame {frame_idx}")

                # Show tensor shapes
                for key, value in item.items():
                    if torch.is_tensor(value):
                        print(f"  {key}: {value.shape}")

                count += 1
                if i >= num_samples - 1:
                    break

            if count == 0:
                print("\n⚠ No samples retrieved!")
                print("Dataset may be empty or exhausted from previous operations")
                print("\nTry running --mode status to diagnose the issue")
            else:
                print(f"\n✓ Iterated {count} samples")

        except Exception as e:
            print(f"\n✗ Error during iteration: {e}")
            import traceback
            traceback.print_exc()

    def create_dataloader(self, batch_size: int = 16, num_workers: int = 0):
        """
        Create PyTorch DataLoader for batch processing.

        Args:
            batch_size: Batch size
            num_workers: Number of worker processes

        Returns:
            torch.utils.data.DataLoader
        """
        return torch.utils.data.DataLoader(
            self.dataset,
            batch_size=batch_size,
            num_workers=num_workers
        )

    def demo_dataloader(self, batch_size: int = 16, num_batches: int = 5):
        """
        Demonstrate DataLoader usage (training loop pattern).

        Args:
            batch_size: Batch size
            num_batches: Number of batches to process
        """
        print(f"\n{'='*70}")
        print("DataLoader Demo (Training Pattern)")
        print(f"{'='*70}")
        print(f"Batch size: {batch_size}")
        print(f"Processing {num_batches} batches...\n")

        # Create dataloader
        dataloader = self.create_dataloader(batch_size=batch_size)

        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Device: {device}\n")

        for batch_idx, batch in enumerate(dataloader):
            if batch_idx >= num_batches:
                break

            print(f"Batch {batch_idx}:")

            # Show tensor shapes and device placement
            for key, value in batch.items():
                if torch.is_tensor(value):
                    # Move to device (training pattern)
                    value_device = value.to(device)

                    print(f"  {key}:")
                    print(f"    shape: {value.shape}")
                    print(f"    device: {value_device.device}")

                    # Show value range for numeric tensors
                    if 'image' not in key.lower() and value.numel() > 0:
                        print(f"    range: [{value.min():.3f}, {value.max():.3f}]")

            print()

        print(f"✓ Processed {min(batch_idx + 1, num_batches)} batches")
        print("\nTraining loop pattern:")
        print("  for batch in dataloader:")
        print("      obs = batch['observation.state'].to(device)")
        print("      actions = batch['action'].to(device)")
        print("      images = batch['observation.images.X'].to(device)")
        print("      # loss = model(obs, images)")
        print("      # loss.backward()")
        print("      # optimizer.step()")

    def stream_with_visualization(self, fps: int = 20, max_frames: int = 100):
        """
        Stream dataset with real-time visualization.

        Args:
            fps: Frames per second
            max_frames: Maximum frames to show
        """
        print(f"\n{'='*70}")
        print("Streaming Visualization")
        print(f"{'='*70}")
        print(f"FPS: {fps}")
        print(f"Max frames: {max_frames}")
        print("Close window to stop\n")

        frame_delay = 1.0 / fps
        frame_count = 0

        # Create figure (will be recreated after feature detection if needed)
        fig = None

        try:
            print("Starting iteration over dataset...")
            for item in self.dataset:
                # Lazy feature detection if not done during init
                if not self.features and frame_count == 0:
                    print("Detecting features from first sample...")
                    self.features = list(item.keys())
                    self.image_keys = [k for k in self.features if 'image' in k.lower()]
                    self.state_keys = [k for k in self.features if 'state' in k.lower()]
                    self.action_keys = [k for k in self.features if k == 'action']
                    print(f"  Features: {len(self.features)}")
                    print(f"  Images: {self.image_keys}")
                    print(f"  States: {self.state_keys}")
                    print(f"  Actions: {self.action_keys}\n")

                # Create figure on first frame
                if fig is None:
                    fig = self._create_figure()

                if frame_count >= max_frames:
                    print(f"Reached to maximum frames {max_frames}")
                    break

                start_time = time.time()

                # Update visualization
                self._update_visualization(fig, item)

                frame_count += 1

                # Progress indicator
                if frame_count % 10 == 0:
                    print(f"  Streamed {frame_count} frames...")

                # Maintain frame rate
                elapsed = time.time() - start_time
                if elapsed < frame_delay:
                    time.sleep(frame_delay - elapsed)

                # Check if window closed
                if fig is not None and not plt.fignum_exists(fig.number):
                    print("\n✓ Window closed")
                    break

            # Check if we never entered the loop
            if frame_count == 0:
                print("\n⚠ No frames were streamed!")
                print("Possible issues:")
                print("  1. Dataset is empty or exhausted")
                print("  2. Network/authentication error accessing Hub dataset")
                print("  3. Dataset repo_id does not exist or is private")
                print("\nTry:")
                print("  - Using a local dataset with --root parameter")
                print("  - Checking if the Hub dataset is publicly accessible")
                print("  - Running demo_iteration mode first to test dataset access")

        except KeyboardInterrupt:
            print("\n✓ Interrupted by user")
        except StopIteration:
            print(f"\n✓ Reached end of dataset ({frame_count} frames)")
        except Exception as e:
            print(f"\n⚠ Error during streaming: {e}")
            import traceback
            traceback.print_exc()
        finally:
            plt.ioff()
            plt.close('all')

        if frame_count > 0:
            print(f"✓ Streamed {frame_count} frames")
        else:
            print("✓ Streamed 0 frames (see warnings above)")

    def _create_figure(self):
        """Create matplotlib figure for visualization."""
        has_images = len(self.image_keys) > 0
        has_states = len(self.state_keys) > 0
        has_actions = len(self.action_keys) > 0

        if has_images:
            n_images = len(self.image_keys)
            fig = plt.figure(figsize=(18, 8))
            gs = GridSpec(2, max(3, n_images), hspace=0.3, wspace=0.3)

            # Image axes
            self.image_axes = [fig.add_subplot(gs[:, i]) for i in range(n_images)]

            # Plot axes
            col_offset = n_images
            self.state_ax = fig.add_subplot(gs[0, col_offset:]) if has_states else None
            self.action_ax = fig.add_subplot(gs[1, col_offset:]) if has_actions else None
        else:
            fig, axes = plt.subplots(2, 1, figsize=(16, 8))
            self.image_axes = []
            self.state_ax = axes[0] if has_states else None
            self.action_ax = axes[1] if has_actions else None

        return fig

    def _update_visualization(self, fig, sample):
        """Update visualization with sample data."""
        # Clear axes
        for ax in self.image_axes:
            ax.clear()
        if self.state_ax:
            self.state_ax.clear()
        if self.action_ax:
            self.action_ax.clear()

        # Update title
        ep_idx = sample.get('episode_index', 'N/A')
        frame_idx = sample.get('frame_index', 'N/A')
        title = f"Streaming: {self.repo_id} | Episode {ep_idx} Frame {frame_idx}"
        if 'timestamp' in sample:
            title += f" | t={sample['timestamp'].item():.3f}s"
        fig.suptitle(title, fontsize=14, fontweight='bold')

        # Plot images
        for ax, img_key in zip(self.image_axes, self.image_keys):
            if img_key in sample:
                self._plot_image(ax, sample[img_key], img_key)

        # Plot states
        if self.state_ax and self.state_keys:
            self._plot_state(self.state_ax, sample)

        # Plot actions
        if self.action_ax and self.action_keys:
            self._plot_action(self.action_ax, sample)

        plt.tight_layout()
        plt.draw()
        plt.pause(0.001)

    def _plot_image(self, ax, img_tensor, label):
        """Plot image tensor."""
        # Handle temporal windows [T, C, H, W]
        if img_tensor.dim() == 4:
            img = img_tensor[-1]  # Last frame
        else:
            img = img_tensor  # [C, H, W]

        # Convert to numpy [H, W, C]
        img_np = img.permute(1, 2, 0).cpu().numpy()

        # Scale to [0, 255] if needed
        if img_np.max() <= 1.0:
            img_np = (img_np * 255).astype(np.uint8)
        else:
            img_np = img_np.astype(np.uint8)

        ax.imshow(img_np)
        ax.set_title(label, fontsize=11)
        ax.axis('off')

    def _plot_state(self, ax, sample):
        """Plot state observations."""
        for state_key in self.state_keys:
            if state_key in sample:
                state = sample[state_key]

                # Handle temporal windows
                if state.dim() > 1:
                    state = state[-1]

                state_np = state.cpu().numpy()

                colors = plt.cm.viridis(np.linspace(0, 1, len(state_np)))
                ax.bar(range(len(state_np)), state_np, color=colors,
                      alpha=0.7, edgecolor='black')
                ax.set_xlabel('Dimension', fontsize=10)
                ax.set_ylabel('Value', fontsize=10)
                ax.set_title(f'State: {state_key}', fontsize=11)
                ax.grid(True, alpha=0.3, axis='y')
                break

    def _plot_action(self, ax, sample):
        """Plot actions."""
        if 'action' in sample:
            action = sample['action']

            # Handle temporal windows
            if action.dim() > 1:
                action = action[-1]

            action_np = action.cpu().numpy()

            colors = plt.cm.plasma(np.linspace(0, 1, len(action_np)))
            ax.bar(range(len(action_np)), action_np, color=colors,
                  alpha=0.7, edgecolor='black')
            ax.set_xlabel('Dimension', fontsize=10)
            ax.set_ylabel('Value', fontsize=10)
            ax.set_title('Action', fontsize=11)
            ax.grid(True, alpha=0.3, axis='y')


def main():
    """CLI for streaming dataloader demo."""
    import argparse

    parser = argparse.ArgumentParser(
        description='StreamingLeRobotDataset Demo (Official API)'
    )
    parser.add_argument(
        '--repo-id',
        type=str,
        default='yaak-ai/L2D',
        help='Repository ID (e.g., "yaak-ai/L2D-v3")'
    )
    parser.add_argument(
        '--mode',
        type=str,
        choices=['status', 'iterate', 'dataloader', 'visualize'],
        default='status',
        help='Demo mode (status=check dataset, iterate=show samples, dataloader=batch processing, visualize=streaming playback)'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=10,
        help='Number of samples for iterate mode'
    )
    parser.add_argument(
        '--batch-size',
        type=int,
        default=16,
        help='Batch size for dataloader mode'
    )
    parser.add_argument(
        '--num-batches',
        type=int,
        default=5,
        help='Number of batches for dataloader mode'
    )
    parser.add_argument(
        '--fps',
        type=int,
        default=20,
        help='FPS for visualize mode'
    )
    parser.add_argument(
        '--max-frames',
        type=int,
        default=100,
        help='Maximum frames for visualize mode'
    )
    parser.add_argument(
        '--temporal',
        action='store_true',
        help='Use temporal windows'
    )
    parser.add_argument(
        '--buffer-size',
        type=int,
        default=1000,
        help='Streaming buffer size'
    )

    args = parser.parse_args()

    if not LEROBOT_AVAILABLE:
        print("\nError: StreamingLeRobotDataset not available")
        print("Install with: uv pip install lerobot")
        return

    # Configure temporal windows if requested
    delta_timestamps = None
    if args.temporal:
        # Example temporal windows
        delta_timestamps = {
            "observation.image": [-1.0, -0.5, 0.0],
            "action": [0.0, 0.1, 0.2],
        }

    # Create streaming dataloader
    loader = StreamingDataLoader(
        repo_id=args.repo_id,
        delta_timestamps=delta_timestamps,
        streaming=True,
        buffer_size=args.buffer_size
    )

    # Execute requested mode
    if args.mode == 'status':
        loader.check_dataset_status()
    elif args.mode == 'iterate':
        loader.demo_iteration(num_samples=args.num_samples)
    elif args.mode == 'dataloader':
        loader.demo_dataloader(
            batch_size=args.batch_size,
            num_batches=args.num_batches
        )
    else:  # visualize
        loader.stream_with_visualization(
            fps=args.fps,
            max_frames=args.max_frames
        )


if __name__ == "__main__":
    main()
