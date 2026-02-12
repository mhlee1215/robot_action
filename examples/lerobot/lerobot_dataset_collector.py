"""
LeRobot Dataset Collector for v3.0
===================================

Modern data collection using LeRobotDataset v3.0 format.
Replaces simple .npz files with production-ready Parquet + metadata.
"""

import numpy as np
import torch
from pathlib import Path
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import gymnasium as gym


class LeRobotDatasetCollector:
    """
    Collects demonstration data using LeRobotDataset v3.0 format.

    This replaces SimpleMuJoCoDataCollector with production-ready storage:
    - Parquet files for tabular data (states, actions, rewards)
    - MP4 files for videos (if cameras present)
    - Rich metadata (episode boundaries, task descriptions, stats)
    - Hub-compatible (can push to Hugging Face)
    """

    def __init__(self, env, repo_id, fps=20, robot_type=None, local_dir=None):
        """
        Args:
            env: Gymnasium environment
            repo_id: Dataset identifier (e.g., "local/so_arm100_reach")
            fps: Frames per second (for timestamps)
            robot_type: Robot type string (optional metadata)
            local_dir: Local directory to save dataset (default: results/lerobot/datasets/{repo_id})
        """
        self.env = env
        self.repo_id = repo_id
        self.fps = fps
        self.robot_type = robot_type or "simulated"

        # Set local directory
        if local_dir is None:
            repo_root = Path(__file__).parent.parent.parent
            dataset_name = repo_id.split("/")[-1]  # Get name after "local/"
            self.local_dir = repo_root / "results" / "lerobot" / "datasets" / dataset_name
        else:
            self.local_dir = Path(local_dir)

        self.dataset = None
        self.episodes_collected = 0
        self.frames_in_current_episode = 0

    def start_collection(self):
        """Initialize LeRobotDataset for recording."""
        print(f"\nInitializing LeRobotDataset v3.0")
        print(f"  Repo ID: {self.repo_id}")
        print(f"  Local dir: {self.local_dir}")
        print(f"  FPS: {self.fps}")
        print(f"  Robot type: {self.robot_type}")

        # Create dataset
        self.dataset = LeRobotDataset.create(
            repo_id=self.repo_id,
            fps=self.fps,
            robot_type=self.robot_type,
            root=str(self.local_dir),
            use_videos=False,  # No video encoding for now (just states/actions)
        )

        print(f"✓ Dataset initialized")

    def collect_episode(self, policy_fn, max_steps=500, task_description=None):
        """
        Collect a single episode using the given policy.

        Args:
            policy_fn: Function that takes observation and returns action
            max_steps: Maximum steps per episode
            task_description: Natural language task description

        Returns:
            dict: Episode statistics (reward, length, etc.)
        """
        if self.dataset is None:
            raise RuntimeError("Call start_collection() first!")

        obs, info = self.env.reset()
        episode_reward = 0
        self.frames_in_current_episode = 0

        for step in range(max_steps):
            # Get action from policy
            action = policy_fn(obs)

            # Add frame to dataset
            frame_data = {
                'observation.state': torch.from_numpy(obs).float(),
                'action': torch.from_numpy(action).float(),
            }

            self.dataset.add_frame(frame_data)
            self.frames_in_current_episode += 1

            # Step environment
            next_obs, reward, terminated, truncated, info = self.env.step(action)
            episode_reward += reward
            obs = next_obs

            if terminated or truncated:
                break

        # Save episode with metadata
        episode_data = {
            'task': task_description or "Unknown task",
            'success': info.get('is_success', False),
        }
        self.dataset.save_episode(task=episode_data['task'])

        self.episodes_collected += 1

        return {
            'episode_idx': self.episodes_collected - 1,
            'total_reward': episode_reward,
            'length': self.frames_in_current_episode,
            'success': episode_data['success'],
        }

    def collect_expert_demos(
        self,
        num_episodes,
        policy_fn,
        max_steps=500,
        task_description=None
    ):
        """
        Collect multiple demonstration episodes.

        Args:
            num_episodes: Number of episodes to collect
            policy_fn: Policy function
            max_steps: Max steps per episode
            task_description: Task description

        Returns:
            list: Episode statistics for all episodes
        """
        print(f"\nCollecting {num_episodes} demonstration episodes...")

        episodes = []

        for ep_idx in range(num_episodes):
            ep_stats = self.collect_episode(
                policy_fn=policy_fn,
                max_steps=max_steps,
                task_description=task_description
            )

            episodes.append(ep_stats)

            print(f"Episode {ep_idx + 1}/{num_episodes}: "
                  f"Reward = {ep_stats['total_reward']:.2f}, "
                  f"Steps = {ep_stats['length']}, "
                  f"Success = {ep_stats['success']}")

        return episodes

    def finalize(self):
        """
        Finalize the dataset (REQUIRED before loading or pushing).

        This closes parquet writers and writes metadata footers.
        """
        if self.dataset is None:
            raise RuntimeError("No dataset to finalize!")

        print(f"\nFinalizing dataset...")
        self.dataset.consolidate()  # Consolidate and write metadata
        print(f"✓ Dataset finalized")
        print(f"  Total episodes: {self.episodes_collected}")
        print(f"  Location: {self.local_dir}")

    def push_to_hub(self, private=False):
        """
        Push dataset to Hugging Face Hub.

        Args:
            private: Whether to make the dataset private
        """
        if self.dataset is None:
            raise RuntimeError("No dataset to push!")

        print(f"\nPushing dataset to Hub: {self.repo_id}")
        self.dataset.push_to_hub(private=private)
        print(f"✓ Dataset pushed to Hub")

    def close(self):
        """Close the environment."""
        self.env.close()


def load_lerobot_dataset(repo_id, root=None, delta_timestamps=None):
    """
    Load a LeRobotDataset for training.

    Args:
        repo_id: Dataset identifier (e.g., "local/so_arm100_reach")
        root: Local root directory (if not using Hub)
        delta_timestamps: Temporal windows for observations (optional)

    Returns:
        LeRobotDataset: Dataset ready for training
    """
    print(f"\nLoading LeRobotDataset: {repo_id}")

    if root is None:
        repo_root = Path(__file__).parent.parent.parent
        dataset_name = repo_id.split("/")[-1]
        root = repo_root / "results" / "lerobot" / "datasets" / dataset_name

    dataset = LeRobotDataset(
        repo_id=repo_id,
        root=str(root),
        delta_timestamps=delta_timestamps,
    )

    print(f"✓ Dataset loaded")
    print(f"  Total frames: {len(dataset)}")
    print(f"  Features: {list(dataset.meta.features.keys())}")

    return dataset
