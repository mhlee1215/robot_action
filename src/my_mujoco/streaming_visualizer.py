"""
Streaming Dataset Visualizer
=============================

Visualize dataset batches in sequence with images, states, and actions.
Supports both playback and real-time collection visualization.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import pandas as pd
from pathlib import Path
import json
from typing import Optional, List, Iterator, Dict, Any
import imageio
import time


class StreamingVisualizer:
    """
    Stream through dataset batches and visualize in real-time.

    Supports:
    - Batch-by-batch visualization
    - Episode playback
    - Real-time collection monitoring
    """

    def __init__(self, dataset_path: str, batch_size: int = 1):
        """
        Initialize streaming visualizer.

        Args:
            dataset_path: Path to v3.0 dataset
            batch_size: Number of frames per batch
        """
        self.dataset_path = Path(dataset_path)
        self.batch_size = batch_size

        # Load dataset
        self._load_dataset()

        # Check for images
        self.has_images = self._check_for_images()

        # Setup matplotlib
        plt.ion()  # Interactive mode

    def _load_dataset(self):
        """Load dataset from disk."""
        print(f"\nLoading dataset from {self.dataset_path}")

        # Load data
        data_path = self.dataset_path / "data" / "chunk-0000.parquet"
        self.data = pd.read_parquet(data_path)

        # Load metadata
        info_path = self.dataset_path / "meta" / "info.json"
        with open(info_path) as f:
            self.info = json.load(f)

        # Load episodes
        episodes_path = self.dataset_path / "meta" / "episodes.parquet"
        self.episodes = pd.read_parquet(episodes_path)

        self.state_dim = self.info['features']['observation.state']['shape'][0]
        self.action_dim = self.info['features']['action']['shape'][0]

        print(f"✓ Loaded {len(self.data)} frames from {len(self.episodes)} episodes")

    def _check_for_images(self) -> bool:
        """Check if images exist."""
        videos_dir = self.dataset_path / "videos"
        if not videos_dir.exists():
            return False
        return len(list(videos_dir.glob("episode_*"))) > 0

    def _get_episode_for_frame(self, frame_idx: int) -> Optional[Dict]:
        """Get episode info for frame."""
        for _, ep in self.episodes.iterrows():
            if ep['start_idx'] <= frame_idx < ep['end_idx']:
                return {
                    'episode_idx': int(ep['episode_idx']),
                    'start_idx': int(ep['start_idx']),
                    'end_idx': int(ep['end_idx']),
                    'length': int(ep['length']),
                    'step_in_episode': int(frame_idx - ep['start_idx']),
                }
        return None

    def _load_image(self, frame_idx: int) -> Optional[np.ndarray]:
        """Load image for frame."""
        if not self.has_images:
            return None

        try:
            ep_info = self._get_episode_for_frame(frame_idx)
            if not ep_info:
                return None

            image_path = self.dataset_path / "videos" / f"episode_{ep_info['episode_idx']:06d}" / f"frame_{ep_info['step_in_episode']:06d}.png"

            if image_path.exists():
                return imageio.imread(image_path)
        except Exception as e:
            print(f"Warning: Could not load image for frame {frame_idx}: {e}")

        return None

    def batch_iterator(self, start_idx: int = 0, end_idx: Optional[int] = None) -> Iterator[Dict]:
        """
        Iterate through dataset in batches.

        Args:
            start_idx: Starting frame index
            end_idx: Ending frame index (None = end of dataset)

        Yields:
            Dict containing batch data
        """
        if end_idx is None:
            end_idx = len(self.data)

        for i in range(start_idx, end_idx, self.batch_size):
            batch_end = min(i + self.batch_size, end_idx)
            batch_indices = list(range(i, batch_end))

            # Extract batch data
            batch_data = {
                'indices': batch_indices,
                'states': [],
                'actions': [],
                'images': [],
                'episode_info': []
            }

            for idx in batch_indices:
                frame = self.data.iloc[idx]
                batch_data['states'].append(np.array(frame['observation.state']))
                batch_data['actions'].append(np.array(frame['action']))

                # Load image if available
                if self.has_images:
                    img = self._load_image(idx)
                    batch_data['images'].append(img)

                # Get episode info
                ep_info = self._get_episode_for_frame(idx)
                batch_data['episode_info'].append(ep_info)

            # Convert lists to arrays
            batch_data['states'] = np.array(batch_data['states'])
            batch_data['actions'] = np.array(batch_data['actions'])

            yield batch_data

    def visualize_stream(self, start_idx: int = 0, num_frames: Optional[int] = None,
                        fps: int = 20, state_names: Optional[List[str]] = None,
                        action_names: Optional[List[str]] = None):
        """
        Visualize dataset as a stream/playback.

        Args:
            start_idx: Starting frame
            num_frames: Number of frames to show (None = all)
            fps: Playback speed (frames per second)
            state_names: State dimension names
            action_names: Action dimension names
        """
        if num_frames is None:
            end_idx = len(self.data)
        else:
            end_idx = min(start_idx + num_frames, len(self.data))

        if state_names is None:
            state_names = [f'S{i}' for i in range(self.state_dim)]
        if action_names is None:
            action_names = [f'A{i}' for i in range(self.action_dim)]

        # Setup figure
        if self.has_images:
            fig = plt.figure(figsize=(18, 8))
            gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
            ax_image = fig.add_subplot(gs[:, 0])
            ax_state = fig.add_subplot(gs[0, 1:])
            ax_action = fig.add_subplot(gs[1, 1:])
        else:
            fig, axes = plt.subplots(2, 1, figsize=(16, 8))
            ax_state = axes[0]
            ax_action = axes[1]
            ax_image = None

        print(f"\nStreaming {end_idx - start_idx} frames at {fps} FPS...")
        print("Close the window to stop.")

        frame_delay = 1.0 / fps

        try:
            for batch in self.batch_iterator(start_idx, end_idx):
                for i in range(len(batch['indices'])):
                    start_time = time.time()

                    frame_idx = batch['indices'][i]
                    state = batch['states'][i]
                    action = batch['actions'][i]
                    ep_info = batch['episode_info'][i]

                    # Clear axes
                    ax_state.clear()
                    ax_action.clear()
                    if ax_image:
                        ax_image.clear()

                    # Title
                    title = f"Frame {frame_idx}"
                    if ep_info:
                        title += f" | Episode {ep_info['episode_idx']} | Step {ep_info['step_in_episode']}/{ep_info['length']}"
                    fig.suptitle(title, fontsize=14, fontweight='bold')

                    # Plot image
                    if self.has_images and ax_image and len(batch['images']) > i and batch['images'][i] is not None:
                        ax_image.imshow(batch['images'][i])
                        ax_image.set_title('Camera View', fontsize=12)
                        ax_image.axis('off')

                    # Plot state
                    colors = plt.cm.viridis(np.linspace(0, 1, self.state_dim))
                    ax_state.bar(range(self.state_dim), state, color=colors, alpha=0.7, edgecolor='black')
                    ax_state.set_xlabel('State Dimension', fontsize=11)
                    ax_state.set_ylabel('Value', fontsize=11)
                    ax_state.set_title('Observation State', fontsize=12)
                    ax_state.set_xticks(range(self.state_dim))
                    ax_state.set_xticklabels(state_names, rotation=45, ha='right', fontsize=8)
                    ax_state.grid(True, alpha=0.3, axis='y')

                    # Plot action
                    colors = plt.cm.plasma(np.linspace(0, 1, self.action_dim))
                    ax_action.bar(range(self.action_dim), action, color=colors, alpha=0.7, edgecolor='black')
                    ax_action.set_xlabel('Action Dimension', fontsize=11)
                    ax_action.set_ylabel('Value', fontsize=11)
                    ax_action.set_title('Action', fontsize=12)
                    ax_action.set_xticks(range(self.action_dim))
                    ax_action.set_xticklabels(action_names, rotation=45, ha='right', fontsize=9)
                    ax_action.grid(True, alpha=0.3, axis='y')

                    plt.tight_layout()
                    plt.draw()
                    plt.pause(0.001)

                    # Maintain frame rate
                    elapsed = time.time() - start_time
                    if elapsed < frame_delay:
                        time.sleep(frame_delay - elapsed)

                    # Check if window was closed
                    if not plt.fignum_exists(fig.number):
                        print("\nWindow closed. Stopping stream.")
                        return

        except KeyboardInterrupt:
            print("\nStream interrupted by user.")
        finally:
            plt.ioff()
            print("\n✓ Stream complete")

    def stream_episode(self, episode_idx: int, fps: int = 20,
                      state_names: Optional[List[str]] = None,
                      action_names: Optional[List[str]] = None):
        """
        Stream a single episode.

        Args:
            episode_idx: Episode to stream
            fps: Playback FPS
            state_names: State names
            action_names: Action names
        """
        ep = self.episodes.iloc[episode_idx]
        start_idx = int(ep['start_idx'])
        num_frames = int(ep['length'])

        print(f"\n{'='*70}")
        print(f"Streaming Episode {episode_idx}")
        print(f"{'='*70}")
        print(f"Length: {num_frames} frames")
        print(f"FPS: {fps}")

        self.visualize_stream(start_idx, num_frames, fps, state_names, action_names)

    def print_batch_stats(self, num_batches: int = 10):
        """Print statistics for first N batches."""
        print(f"\n{'='*70}")
        print(f"Batch Statistics (batch_size={self.batch_size})")
        print(f"{'='*70}")

        for i, batch in enumerate(self.batch_iterator()):
            if i >= num_batches:
                break

            states = batch['states']
            actions = batch['actions']

            print(f"\nBatch {i} (frames {batch['indices'][0]}-{batch['indices'][-1]}):")
            print(f"  Batch size: {len(batch['indices'])}")
            print(f"  State range: [{states.min():.3f}, {states.max():.3f}]")
            print(f"  Action range: [{actions.min():.3f}, {actions.max():.3f}]")
            print(f"  Has images: {len(batch['images']) > 0 and batch['images'][0] is not None}")

        print(f"\n{'='*70}")
