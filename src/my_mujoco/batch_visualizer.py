"""
Batch-Level Dataset Visualization
==================================

Visualize individual batches/frames from LeRobot v3.0 datasets.
Shows detailed per-frame information including states, actions, and images.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
from pathlib import Path
import json
from typing import Optional, List, Dict, Any, Tuple
import seaborn as sns


class BatchVisualizer:
    """
    Visualize individual batches/frames from v3.0 datasets.

    Can render:
    - State observations (as bar plots or line plots)
    - Actions (as bar plots)
    - Images (if available or generated from environment)
    - Episode context (position in episode, reward, etc.)
    """

    def __init__(self, dataset_path: str, output_dir: Optional[str] = None):
        """
        Initialize batch visualizer.

        Args:
            dataset_path: Path to the v3.0 dataset directory
            output_dir: Directory to save visualizations (default: dataset_path/batch_viz)
        """
        self.dataset_path = Path(dataset_path)

        if output_dir is None:
            self.output_dir = self.dataset_path / "batch_viz"
        else:
            self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load dataset
        self._load_dataset()

        # Check for images
        self.has_images = self._check_for_images()

        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = 100

    def _load_dataset(self):
        """Load v3.0 dataset."""
        print(f"\nLoading v3.0 dataset from {self.dataset_path}")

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

        # Extract feature info
        self.state_dim = self.info['features']['observation.state']['shape'][0]
        self.action_dim = self.info['features']['action']['shape'][0]

        print(f"✓ Loaded dataset with {len(self.data)} frames, {len(self.episodes)} episodes")

    def _check_for_images(self) -> bool:
        """Check if dataset has images saved."""
        videos_dir = self.dataset_path / "videos"
        if not videos_dir.exists():
            return False

        # Check if any episode directories exist
        episode_dirs = list(videos_dir.glob("episode_*"))
        has_images = len(episode_dirs) > 0

        if has_images:
            print(f"✓ Found images for {len(episode_dirs)} episodes")
        else:
            print("ℹ No images found in dataset")

        return has_images

    def get_episode_for_frame(self, frame_idx: int) -> Dict[str, Any]:
        """Get episode info for a given frame."""
        for _, ep in self.episodes.iterrows():
            if ep['start_idx'] <= frame_idx < ep['end_idx']:
                return {
                    'episode_idx': ep['episode_idx'],
                    'start_idx': ep['start_idx'],
                    'end_idx': ep['end_idx'],
                    'length': ep['length'],
                    'step_in_episode': frame_idx - ep['start_idx'],
                    'success': ep.get('success', None),
                    'task': ep.get('task', 'Unknown'),
                }
        return None

    def visualize_frame(self, frame_idx: int,
                       state_names: Optional[List[str]] = None,
                       action_names: Optional[List[str]] = None,
                       save: bool = True) -> plt.Figure:
        """
        Visualize a single frame with all available data.

        Args:
            frame_idx: Frame index to visualize
            state_names: Names for state dimensions
            action_names: Names for action dimensions
            save: Whether to save the figure

        Returns:
            matplotlib Figure
        """
        # Get frame data
        frame = self.data.iloc[frame_idx]
        state = np.array(frame['observation.state'])
        action = np.array(frame['action'])

        # Get episode context
        ep_info = self.get_episode_for_frame(frame_idx)

        # Load image if available
        image = self._load_frame_image(frame_idx)
        show_image = image is not None

        # Create figure with subplots
        if show_image:
            fig = plt.figure(figsize=(18, 10))
            gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)
            ax_image = fig.add_subplot(gs[:, 0])
            ax_state = fig.add_subplot(gs[0, 1:])
            ax_action = fig.add_subplot(gs[1, 1])
            ax_info = fig.add_subplot(gs[1, 2])
        else:
            fig, axes = plt.subplots(2, 2, figsize=(16, 10))
            ax_state = axes[0, 0]
            ax_action = axes[0, 1]
            ax_info = axes[1, 0]
            ax_image = None
            axes[1, 1].set_visible(False)

        # Set title
        title = f'Frame {frame_idx}'
        if ep_info:
            title += f' | Episode {ep_info["episode_idx"]} | Step {ep_info["step_in_episode"]}/{ep_info["length"]}'
        fig.suptitle(title, fontsize=16, fontweight='bold')

        # Plot image (if available)
        if show_image and ax_image is not None:
            ax_image.imshow(image)
            ax_image.set_title('Rendered Frame', fontsize=13)
            ax_image.axis('off')

        # Plot state
        if state_names is None:
            state_names = [f'S{i}' for i in range(self.state_dim)]

        colors = plt.cm.viridis(np.linspace(0, 1, self.state_dim))
        bars = ax_state.bar(range(self.state_dim), state, color=colors, alpha=0.7, edgecolor='black')
        ax_state.set_xlabel('State Dimension', fontsize=11)
        ax_state.set_ylabel('Value', fontsize=11)
        ax_state.set_title('Observation State', fontsize=13)
        ax_state.set_xticks(range(self.state_dim))
        ax_state.set_xticklabels(state_names, rotation=45, ha='right', fontsize=8)
        ax_state.grid(True, alpha=0.3, axis='y')

        # Add value labels on bars
        for bar, val in zip(bars, state):
            height = bar.get_height()
            ax_state.text(bar.get_x() + bar.get_width()/2., height,
                         f'{val:.2f}', ha='center', va='bottom', fontsize=7)

        # Plot action
        if action_names is None:
            action_names = [f'A{i}' for i in range(self.action_dim)]

        colors = plt.cm.plasma(np.linspace(0, 1, self.action_dim))
        bars = ax_action.bar(range(self.action_dim), action, color=colors, alpha=0.7, edgecolor='black')
        ax_action.set_xlabel('Action Dimension', fontsize=11)
        ax_action.set_ylabel('Value', fontsize=11)
        ax_action.set_title('Action', fontsize=13)
        ax_action.set_xticks(range(self.action_dim))
        ax_action.set_xticklabels(action_names, rotation=45, ha='right', fontsize=9)
        ax_action.grid(True, alpha=0.3, axis='y')

        # Add value labels
        for bar, val in zip(bars, action):
            height = bar.get_height()
            ax_action.text(bar.get_x() + bar.get_width()/2., height,
                         f'{val:.2f}', ha='center', va='bottom', fontsize=8)

        # Plot info
        ax_info.axis('off')
        info_text = "Frame Information\n" + "="*30 + "\n\n"
        info_text += f"Frame Index: {frame_idx}\n"

        if ep_info:
            info_text += f"\nEpisode: {ep_info['episode_idx']}\n"
            info_text += f"Task: {ep_info['task']}\n"
            info_text += f"Step: {ep_info['step_in_episode']} / {ep_info['length']}\n"
            progress = ep_info['step_in_episode'] / ep_info['length'] * 100
            info_text += f"Progress: {progress:.1f}%\n"
            if ep_info['success'] is not None:
                info_text += f"Success: {ep_info['success']}\n"

        info_text += f"\nState Stats:\n"
        info_text += f"  Min: {state.min():.3f}\n"
        info_text += f"  Max: {state.max():.3f}\n"
        info_text += f"  Mean: {state.mean():.3f}\n"

        info_text += f"\nAction Stats:\n"
        info_text += f"  Min: {action.min():.3f}\n"
        info_text += f"  Max: {action.max():.3f}\n"
        info_text += f"  Mean: {action.mean():.3f}\n"

        if show_image:
            info_text += f"\nImage: {image.shape}\n"

        ax_info.text(0.1, 0.9, info_text, transform=ax_info.transAxes,
                    fontsize=10, verticalalignment='top', family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))

        plt.tight_layout()

        if save:
            save_path = self.output_dir / f'frame_{frame_idx:06d}.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

        return fig

    def _load_frame_image(self, frame_idx: int) -> Optional[np.ndarray]:
        """
        Load image for a frame from disk.

        Args:
            frame_idx: Frame index to load

        Returns:
            RGB image array or None if not found
        """
        if not self.has_images:
            return None

        try:
            # Get episode info
            ep_info = self.get_episode_for_frame(frame_idx)
            if ep_info is None:
                return None

            # Calculate frame index within episode
            frame_in_episode = ep_info['step_in_episode']
            episode_idx = ep_info['episode_idx']

            # Construct image path
            image_path = self.dataset_path / "videos" / f"episode_{episode_idx:06d}" / f"frame_{frame_in_episode:06d}.png"

            if image_path.exists():
                import imageio
                return imageio.imread(image_path)
            else:
                return None

        except Exception as e:
            print(f"Warning: Failed to load image for frame {frame_idx}: {e}")
            return None

    def visualize_batch(self, frame_indices: List[int],
                       state_names: Optional[List[str]] = None,
                       action_names: Optional[List[str]] = None,
                       save: bool = True) -> plt.Figure:
        """
        Visualize multiple frames in a grid.

        Args:
            frame_indices: List of frame indices to visualize
            state_names: Names for state dimensions
            action_names: Names for action dimensions
            save: Whether to save the figure

        Returns:
            matplotlib Figure
        """
        n_frames = len(frame_indices)
        n_cols = min(4, n_frames)
        n_rows = (n_frames + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        fig.suptitle(f'Batch Visualization: {n_frames} Frames', fontsize=16, fontweight='bold')

        if n_frames == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for idx, (ax, frame_idx) in enumerate(zip(axes, frame_indices)):
            # Get frame data
            frame = self.data.iloc[frame_idx]
            state = np.array(frame['observation.state'])

            # Get episode info
            ep_info = self.get_episode_for_frame(frame_idx)

            # Plot state as heatmap
            state_2d = state.reshape(1, -1)
            im = ax.imshow(state_2d, cmap='viridis', aspect='auto')

            # Title with frame info
            title = f'Frame {frame_idx}'
            if ep_info:
                title += f'\nEp{ep_info["episode_idx"]} Step{ep_info["step_in_episode"]}'
            ax.set_title(title, fontsize=10)
            ax.set_ylabel('State', fontsize=9)
            ax.set_xlabel('Dimension', fontsize=9)
            ax.set_yticks([])

            # Add colorbar
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Hide unused subplots
        for idx in range(n_frames, len(axes)):
            axes[idx].set_visible(False)

        plt.tight_layout()

        if save:
            save_path = self.output_dir / f'batch_{frame_indices[0]}_to_{frame_indices[-1]}.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

        return fig

    def visualize_episode_sequence(self, episode_idx: int,
                                   num_frames: int = 10,
                                   state_names: Optional[List[str]] = None,
                                   save: bool = True) -> plt.Figure:
        """
        Visualize a sequence of frames from an episode.

        Args:
            episode_idx: Episode index
            num_frames: Number of frames to show (evenly spaced)
            state_names: Names for state dimensions
            save: Whether to save the figure

        Returns:
            matplotlib Figure
        """
        # Get episode info
        ep = self.episodes.iloc[episode_idx]
        start_idx = ep['start_idx']
        end_idx = ep['end_idx']
        length = ep['length']

        # Select evenly spaced frames
        frame_indices = np.linspace(start_idx, end_idx - 1, num_frames, dtype=int)

        # Create figure
        fig, axes = plt.subplots(2, num_frames, figsize=(3*num_frames, 6))
        fig.suptitle(f'Episode {episode_idx} Sequence ({num_frames} frames)',
                    fontsize=16, fontweight='bold')

        if state_names is None:
            state_names = [f'S{i}' for i in range(self.state_dim)]

        for col, frame_idx in enumerate(frame_indices):
            frame = self.data.iloc[frame_idx]
            state = np.array(frame['observation.state'])
            action = np.array(frame['action'])

            # Plot state heatmap
            ax_state = axes[0, col]
            state_2d = state.reshape(-1, 1)
            im = ax_state.imshow(state_2d, cmap='viridis', aspect='auto')
            step = frame_idx - start_idx
            ax_state.set_title(f'Step {step}', fontsize=10)
            ax_state.set_ylabel('State Dim', fontsize=9)
            ax_state.set_xlabel('')
            ax_state.set_xticks([])

            # Plot action heatmap
            ax_action = axes[1, col]
            action_2d = action.reshape(-1, 1)
            im = ax_action.imshow(action_2d, cmap='plasma', aspect='auto')
            ax_action.set_ylabel('Action Dim', fontsize=9)
            ax_action.set_xlabel('')
            ax_action.set_xticks([])

        plt.tight_layout()

        if save:
            save_path = self.output_dir / f'episode_{episode_idx}_sequence.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

        return fig

    def create_state_evolution_animation_frames(self, episode_idx: int,
                                                state_names: Optional[List[str]] = None,
                                                save_frames: bool = True) -> List[str]:
        """
        Create individual frames for state evolution animation.

        Args:
            episode_idx: Episode index
            state_names: Names for state dimensions
            save_frames: Whether to save individual frames

        Returns:
            List of frame file paths
        """
        # Get episode info
        ep = self.episodes.iloc[episode_idx]
        start_idx = ep['start_idx']
        end_idx = ep['end_idx']

        if state_names is None:
            state_names = [f'S{i}' for i in range(self.state_dim)]

        frame_paths = []
        anim_dir = self.output_dir / f'animation_ep{episode_idx}'
        anim_dir.mkdir(exist_ok=True)

        print(f"\nGenerating animation frames for episode {episode_idx}...")

        for frame_idx in range(start_idx, end_idx):
            step = frame_idx - start_idx
            frame = self.data.iloc[frame_idx]
            state = np.array(frame['observation.state'])

            # Create figure
            fig, ax = plt.subplots(figsize=(12, 6))

            # Plot state
            colors = plt.cm.viridis(np.linspace(0, 1, self.state_dim))
            bars = ax.bar(range(self.state_dim), state, color=colors, alpha=0.7, edgecolor='black')

            ax.set_xlabel('State Dimension', fontsize=12)
            ax.set_ylabel('Value', fontsize=12)
            ax.set_title(f'Episode {episode_idx} - Step {step}/{ep["length"]}', fontsize=14, fontweight='bold')
            ax.set_xticks(range(self.state_dim))
            ax.set_xticklabels(state_names, rotation=45, ha='right', fontsize=9)
            ax.grid(True, alpha=0.3, axis='y')

            # Set consistent y-limits across all frames
            all_states = [np.array(self.data.iloc[i]['observation.state'])
                         for i in range(start_idx, end_idx)]
            y_min = min(s.min() for s in all_states)
            y_max = max(s.max() for s in all_states)
            ax.set_ylim([y_min * 1.1, y_max * 1.1])

            plt.tight_layout()

            if save_frames:
                frame_path = anim_dir / f'frame_{step:04d}.png'
                plt.savefig(frame_path, dpi=100, bbox_inches='tight')
                frame_paths.append(str(frame_path))

            plt.close(fig)

            if (step + 1) % 50 == 0:
                print(f"  Generated {step + 1}/{ep['length']} frames...")

        print(f"✓ Generated {len(frame_paths)} frames in {anim_dir}")

        return frame_paths
