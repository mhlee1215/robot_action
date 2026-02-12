"""
Dataset Visualization Module for LeRobot v3.0 Datasets
=======================================================

Comprehensive visualization tools for LeRobot v3.0 datasets stored in Parquet format.
Provides plots for episode statistics, state/action distributions,
trajectories, and temporal patterns.

Dataset v3.0 Structure:
  data/chunk-0000.parquet       - Tabular data (observation.state, action)
  meta/info.json                - Dataset metadata and feature schema
  meta/episodes.parquet         - Episode boundaries and statistics
  videos/                       - Optional video recordings
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import json
from typing import Optional, List, Dict, Any
import seaborn as sns


class DatasetV3Visualizer:
    """
    Visualize LeRobot v3.0 datasets stored in Parquet format.

    Compatible with datasets created using SimpleV3DatasetCollector.
    """

    def __init__(self, dataset_path: str, output_dir: Optional[str] = None):
        """
        Initialize the visualizer for v3.0 datasets.

        Args:
            dataset_path: Path to the v3.0 dataset directory
            output_dir: Directory to save visualizations (default: dataset_path/visualizations)
        """
        self.dataset_path = Path(dataset_path)

        if output_dir is None:
            self.output_dir = self.dataset_path / "visualizations"
        else:
            self.output_dir = Path(output_dir)

        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Load dataset
        self._load_v3_dataset()

        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.dpi'] = 100

    def _load_v3_dataset(self):
        """Load v3.0 dataset from Parquet files."""
        print(f"\nLoading v3.0 dataset from {self.dataset_path}")

        # Load data (chunk-0000.parquet)
        data_path = self.dataset_path / "data" / "chunk-0000.parquet"
        if not data_path.exists():
            raise FileNotFoundError(
                f"v3.0 dataset file not found: {data_path}\n"
                f"Expected structure:\n"
                f"  {self.dataset_path}/data/chunk-0000.parquet\n"
                f"  {self.dataset_path}/meta/info.json\n"
                f"  {self.dataset_path}/meta/episodes.parquet"
            )

        self.data = pd.read_parquet(data_path)

        # Load metadata (info.json)
        info_path = self.dataset_path / "meta" / "info.json"
        if info_path.exists():
            with open(info_path) as f:
                self.info = json.load(f)
        else:
            raise FileNotFoundError(f"v3.0 metadata file not found: {info_path}")

        # Load episodes (episodes.parquet)
        episodes_path = self.dataset_path / "meta" / "episodes.parquet"
        if episodes_path.exists():
            self.episodes = pd.read_parquet(episodes_path)
        else:
            raise FileNotFoundError(f"v3.0 episodes file not found: {episodes_path}")

        # Extract feature info
        self.state_dim = self.info['features']['observation.state']['shape'][0]
        self.action_dim = self.info['features']['action']['shape'][0]

        print(f"✓ Loaded v3.0 dataset:")
        print(f"  Repo ID: {self.info['repo_id']}")
        print(f"  Total frames: {len(self.data)}")
        print(f"  Total episodes: {len(self.episodes)}")
        print(f"  State dimensions: {self.state_dim}")
        print(f"  Action dimensions: {self.action_dim}")
        print(f"  FPS: {self.info['fps']}")

    def plot_episode_statistics(self, save: bool = True) -> plt.Figure:
        """
        Plot episode statistics: lengths, rewards, success rates.

        Args:
            save: Whether to save the plot

        Returns:
            matplotlib Figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f'Episode Statistics - {self.info["repo_id"]}',
                    fontsize=16, fontweight='bold')

        # Episode lengths
        ax1 = axes[0, 0]
        lengths = self.episodes['length'].values
        ax1.hist(lengths, bins=20, alpha=0.7, color='skyblue', edgecolor='black')
        ax1.axvline(np.mean(lengths), color='red', linestyle='--',
                   label=f'Mean: {np.mean(lengths):.1f}')
        ax1.axvline(np.median(lengths), color='orange', linestyle='--',
                   label=f'Median: {np.median(lengths):.1f}')
        ax1.set_xlabel('Episode Length (steps)', fontsize=12)
        ax1.set_ylabel('Frequency', fontsize=12)
        ax1.set_title('Episode Length Distribution', fontsize=13)
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Episode lengths over time
        ax2 = axes[0, 1]
        ax2.plot(lengths, 'o-', linewidth=2, markersize=6, color='green')
        ax2.axhline(np.mean(lengths), color='red', linestyle='--', alpha=0.7)
        ax2.set_xlabel('Episode Index', fontsize=12)
        ax2.set_ylabel('Episode Length (steps)', fontsize=12)
        ax2.set_title('Episode Lengths Over Time', fontsize=13)
        ax2.grid(True, alpha=0.3)

        # Success rate (if available)
        ax3 = axes[1, 0]
        if 'success' in self.episodes.columns:
            success_rate = self.episodes['success'].mean() * 100
            success_counts = self.episodes['success'].value_counts()

            labels = ['Success', 'Failure']
            sizes = [success_counts.get(True, 0), success_counts.get(False, 0)]
            colors = ['lightgreen', 'lightcoral']

            ax3.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
                   startangle=90, textprops={'fontsize': 11})
            ax3.set_title(f'Success Rate: {success_rate:.1f}%', fontsize=13)
        else:
            ax3.text(0.5, 0.5, 'No success data available',
                    ha='center', va='center', fontsize=12)
            ax3.set_title('Success Rate', fontsize=13)

        # Cumulative episode lengths
        ax4 = axes[1, 1]
        cumulative_lengths = np.cumsum(lengths)
        ax4.plot(cumulative_lengths, linewidth=2, color='purple')
        ax4.set_xlabel('Episode Index', fontsize=12)
        ax4.set_ylabel('Cumulative Steps', fontsize=12)
        ax4.set_title('Cumulative Steps Collected', fontsize=13)
        ax4.grid(True, alpha=0.3)

        plt.tight_layout()

        if save:
            save_path = self.output_dir / 'episode_statistics.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

        return fig

    def plot_state_distributions(self, save: bool = True,
                                 state_names: Optional[List[str]] = None) -> plt.Figure:
        """
        Plot state variable distributions.

        Args:
            save: Whether to save the plot
            state_names: Names for state dimensions (optional)

        Returns:
            matplotlib Figure
        """
        # Extract state observations from v3.0 format
        states = np.array([np.array(s) for s in self.data['observation.state']])

        if state_names is None:
            state_names = [f'State {i}' for i in range(self.state_dim)]

        # Create subplots
        n_cols = min(4, self.state_dim)
        n_rows = (self.state_dim + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        fig.suptitle(f'State Variable Distributions - {self.info["repo_id"]}',
                    fontsize=16, fontweight='bold')

        if self.state_dim == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for i in range(self.state_dim):
            ax = axes[i]
            state_values = states[:, i]

            ax.hist(state_values, bins=30, alpha=0.7, color='steelblue', edgecolor='black')
            ax.axvline(np.mean(state_values), color='red', linestyle='--',
                      label=f'Mean: {np.mean(state_values):.3f}')
            ax.set_xlabel(state_names[i], fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            ax.set_title(f'{state_names[i]} Distribution', fontsize=12)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for i in range(self.state_dim, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()

        if save:
            save_path = self.output_dir / 'state_distributions.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

        return fig

    def plot_action_distributions(self, save: bool = True,
                                  action_names: Optional[List[str]] = None) -> plt.Figure:
        """
        Plot action distributions.

        Args:
            save: Whether to save the plot
            action_names: Names for action dimensions (optional)

        Returns:
            matplotlib Figure
        """
        # Extract actions from v3.0 format
        actions = np.array([np.array(a) for a in self.data['action']])

        if action_names is None:
            action_names = [f'Action {i}' for i in range(self.action_dim)]

        # Create subplots
        n_cols = min(4, self.action_dim)
        n_rows = (self.action_dim + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
        fig.suptitle(f'Action Distributions - {self.info["repo_id"]}',
                    fontsize=16, fontweight='bold')

        if self.action_dim == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for i in range(self.action_dim):
            ax = axes[i]
            action_values = actions[:, i]

            ax.hist(action_values, bins=30, alpha=0.7, color='coral', edgecolor='black')
            ax.axvline(np.mean(action_values), color='red', linestyle='--',
                      label=f'Mean: {np.mean(action_values):.3f}')
            ax.set_xlabel(action_names[i], fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            ax.set_title(f'{action_names[i]} Distribution', fontsize=12)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for i in range(self.action_dim, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()

        if save:
            save_path = self.output_dir / 'action_distributions.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

        return fig

    def plot_trajectories(self, episode_indices: Optional[List[int]] = None,
                         save: bool = True, max_episodes: int = 5,
                         state_names: Optional[List[str]] = None) -> plt.Figure:
        """
        Plot state trajectories for selected episodes.

        Args:
            episode_indices: Specific episodes to plot (default: first max_episodes)
            save: Whether to save the plot
            max_episodes: Maximum number of episodes to plot
            state_names: Names for state dimensions (optional)

        Returns:
            matplotlib Figure
        """
        # Select episodes
        if episode_indices is None:
            episode_indices = list(range(min(max_episodes, len(self.episodes))))

        # Extract states from v3.0 format
        states = np.array([np.array(s) for s in self.data['observation.state']])

        if state_names is None:
            state_names = [f'State {i}' for i in range(self.state_dim)]

        # Create subplots
        n_cols = min(3, self.state_dim)
        n_rows = (self.state_dim + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))
        fig.suptitle(f'State Trajectories - {self.info["repo_id"]}',
                    fontsize=16, fontweight='bold')

        if self.state_dim == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        colors = plt.cm.tab10(np.linspace(0, 1, len(episode_indices)))

        for i in range(self.state_dim):
            ax = axes[i]

            for ep_idx, color in zip(episode_indices, colors):
                ep_data = self.episodes.iloc[ep_idx]
                start_idx = ep_data['start_idx']
                end_idx = ep_data['end_idx']

                ep_states = states[start_idx:end_idx, i]
                steps = np.arange(len(ep_states))

                ax.plot(steps, ep_states, linewidth=2, alpha=0.7,
                       label=f'Episode {ep_idx}', color=color)

            ax.set_xlabel('Step', fontsize=11)
            ax.set_ylabel(state_names[i], fontsize=11)
            ax.set_title(f'{state_names[i]} Trajectory', fontsize=12)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for i in range(self.state_dim, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()

        if save:
            save_path = self.output_dir / 'state_trajectories.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

        return fig

    def plot_state_action_correlation(self, save: bool = True) -> plt.Figure:
        """
        Plot correlation heatmap between states and actions.

        Args:
            save: Whether to save the plot

        Returns:
            matplotlib Figure
        """
        # Extract states and actions from v3.0 format
        states = np.array([np.array(s) for s in self.data['observation.state']])
        actions = np.array([np.array(a) for a in self.data['action']])

        # Combine into single array
        combined = np.hstack([states, actions])

        # Compute correlation
        correlation = np.corrcoef(combined.T)

        # Create labels
        labels = [f'S{i}' for i in range(self.state_dim)] + \
                [f'A{i}' for i in range(self.action_dim)]

        # Plot
        fig, ax = plt.subplots(figsize=(12, 10))

        im = ax.imshow(correlation, cmap='coolwarm', aspect='auto', vmin=-1, vmax=1)

        # Set ticks
        ax.set_xticks(np.arange(len(labels)))
        ax.set_yticks(np.arange(len(labels)))
        ax.set_xticklabels(labels, fontsize=10)
        ax.set_yticklabels(labels, fontsize=10)

        # Rotate x labels
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Correlation', fontsize=12)

        # Add title
        ax.set_title(f'State-Action Correlation Matrix - {self.info["repo_id"]}',
                    fontsize=16, fontweight='bold')

        # Add grid
        ax.set_xticks(np.arange(len(labels))-.5, minor=True)
        ax.set_yticks(np.arange(len(labels))-.5, minor=True)
        ax.grid(which="minor", color="gray", linestyle='-', linewidth=0.5)

        plt.tight_layout()

        if save:
            save_path = self.output_dir / 'state_action_correlation.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

        return fig

    def plot_action_trajectories(self, episode_indices: Optional[List[int]] = None,
                                save: bool = True, max_episodes: int = 5,
                                action_names: Optional[List[str]] = None) -> plt.Figure:
        """
        Plot action trajectories for selected episodes.

        Args:
            episode_indices: Specific episodes to plot (default: first max_episodes)
            save: Whether to save the plot
            max_episodes: Maximum number of episodes to plot
            action_names: Names for action dimensions (optional)

        Returns:
            matplotlib Figure
        """
        # Select episodes
        if episode_indices is None:
            episode_indices = list(range(min(max_episodes, len(self.episodes))))

        # Extract actions from v3.0 format
        actions = np.array([np.array(a) for a in self.data['action']])

        if action_names is None:
            action_names = [f'Action {i}' for i in range(self.action_dim)]

        # Create subplots
        n_cols = min(3, self.action_dim)
        n_rows = (self.action_dim + n_cols - 1) // n_cols

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(6*n_cols, 4*n_rows))
        fig.suptitle(f'Action Trajectories - {self.info["repo_id"]}',
                    fontsize=16, fontweight='bold')

        if self.action_dim == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        colors = plt.cm.tab10(np.linspace(0, 1, len(episode_indices)))

        for i in range(self.action_dim):
            ax = axes[i]

            for ep_idx, color in zip(episode_indices, colors):
                ep_data = self.episodes.iloc[ep_idx]
                start_idx = ep_data['start_idx']
                end_idx = ep_data['end_idx']

                ep_actions = actions[start_idx:end_idx, i]
                steps = np.arange(len(ep_actions))

                ax.plot(steps, ep_actions, linewidth=2, alpha=0.7,
                       label=f'Episode {ep_idx}', color=color)

            ax.set_xlabel('Step', fontsize=11)
            ax.set_ylabel(action_names[i], fontsize=11)
            ax.set_title(f'{action_names[i]} Trajectory', fontsize=12)
            ax.legend(fontsize=9)
            ax.grid(True, alpha=0.3)

        # Hide unused subplots
        for i in range(self.action_dim, len(axes)):
            axes[i].set_visible(False)

        plt.tight_layout()

        if save:
            save_path = self.output_dir / 'action_trajectories.png'
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved: {save_path}")

        return fig

    def generate_full_report(self, state_names: Optional[List[str]] = None,
                            action_names: Optional[List[str]] = None) -> None:
        """
        Generate a full visualization report with all plots.

        Args:
            state_names: Names for state dimensions (optional)
            action_names: Names for action dimensions (optional)
        """
        print("\n" + "="*70)
        print("Generating v3.0 Dataset Visualization Report")
        print("="*70)
        print(f"Dataset: {self.info['repo_id']}")

        print("\n[1/6] Episode Statistics...")
        self.plot_episode_statistics(save=True)

        print("\n[2/6] State Distributions...")
        self.plot_state_distributions(save=True, state_names=state_names)

        print("\n[3/6] Action Distributions...")
        self.plot_action_distributions(save=True, action_names=action_names)

        print("\n[4/6] State Trajectories...")
        self.plot_trajectories(save=True, state_names=state_names)

        print("\n[5/6] Action Trajectories...")
        self.plot_action_trajectories(save=True, action_names=action_names)

        print("\n[6/6] State-Action Correlation...")
        self.plot_state_action_correlation(save=True)

        print("\n" + "="*70)
        print("Visualization Report Complete!")
        print("="*70)
        print(f"\nAll visualizations saved to: {self.output_dir}")
        print("\nGenerated files:")
        for file in sorted(self.output_dir.glob("*.png")):
            print(f"  ✓ {file.name}")

    def print_summary(self) -> None:
        """Print dataset summary statistics."""
        print("\n" + "="*70)
        print("v3.0 Dataset Summary")
        print("="*70)

        print(f"\nDataset Info:")
        print(f"  Repo ID: {self.info['repo_id']}")
        print(f"  Path: {self.dataset_path}")
        print(f"  FPS: {self.info['fps']}")
        print(f"  Total frames: {len(self.data)}")

        print(f"\nEpisode Statistics:")
        print(f"  Total episodes: {len(self.episodes)}")
        print(f"  Avg episode length: {self.episodes['length'].mean():.1f} steps")
        print(f"  Min episode length: {self.episodes['length'].min()} steps")
        print(f"  Max episode length: {self.episodes['length'].max()} steps")

        if 'success' in self.episodes.columns:
            success_rate = self.episodes['success'].mean() * 100
            print(f"  Success rate: {success_rate:.1f}%")

        # State/action info from v3.0 format
        states = np.array([np.array(s) for s in self.data['observation.state']])
        actions = np.array([np.array(a) for a in self.data['action']])

        print(f"\nState Space (observation.state):")
        print(f"  Dimensions: {self.state_dim}")
        print(f"  Range: [{states.min():.3f}, {states.max():.3f}]")
        print(f"  Mean: {states.mean():.3f}")
        print(f"  Std: {states.std():.3f}")

        print(f"\nAction Space:")
        print(f"  Dimensions: {self.action_dim}")
        print(f"  Range: [{actions.min():.3f}, {actions.max():.3f}]")
        print(f"  Mean: {actions.mean():.3f}")
        print(f"  Std: {actions.std():.3f}")

        print("\n" + "="*70)
