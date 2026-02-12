"""
Simple v3.0-Compatible Dataset Collector
=========================================

Uses Parquet format (v3.0 compatible) with current dependencies.
No external LeRobot installation required.
"""

import numpy as np
import pandas as pd
import torch
import json
from pathlib import Path
import imageio


class SimpleV3DatasetCollector:
    """
    Collects demonstration data in v3.0-compatible format using Parquet.

    Storage:
    - data/chunk-*.parquet: Tabular data (observations, actions)
    - meta/info.json: Dataset metadata
    - meta/episodes.parquet: Episode boundaries
    - videos/*.mp4: Optional video recordings
    """

    def __init__(self, repo_id, fps=20, root=None, save_images=True):
        """
        Args:
            repo_id: Dataset identifier (e.g., "local/so_arm100_reach")
            fps: Frames per second
            root: Local root directory
            save_images: Whether to save rendered images
        """
        self.repo_id = repo_id
        self.fps = fps
        self.save_images = save_images

        if root is None:
            repo_root = Path(__file__).parent.parent.parent
            dataset_name = repo_id.split("/")[-1]
            self.root = repo_root / "results" / "lerobot" / "datasets_v3" / dataset_name
        else:
            self.root = Path(root)

        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "data").mkdir(exist_ok=True)
        (self.root / "meta").mkdir(exist_ok=True)
        (self.root / "videos").mkdir(exist_ok=True)

        self.episodes = []
        self.all_data = []
        self.current_episode = []
        self.current_episode_images = []

    def start_episode(self):
        """Start collecting a new episode."""
        self.current_episode = []
        self.current_episode_images = []

    def add_frame(self, observation, action, image=None):
        """
        Add a frame to the current episode.

        Args:
            observation: State observation
            action: Action taken
            image: Optional rendered image (H, W, 3) uint8 array
        """
        self.current_episode.append({
            'observation.state': observation,
            'action': action,
        })

        if self.save_images and image is not None:
            self.current_episode_images.append(image)

    def save_episode(self, task="Unknown task", success=False):
        """Save the current episode."""
        if not self.current_episode:
            return

        episode_idx = len(self.episodes)

        # Save images if available
        if self.save_images and self.current_episode_images:
            episode_dir = self.root / "videos" / f"episode_{episode_idx:06d}"
            episode_dir.mkdir(exist_ok=True)

            for frame_idx, image in enumerate(self.current_episode_images):
                image_path = episode_dir / f"frame_{frame_idx:06d}.png"
                imageio.imwrite(image_path, image)

            print(f"  Saved {len(self.current_episode_images)} images for episode {episode_idx}")

        episode_data = {
            'episode_idx': episode_idx,
            'length': len(self.current_episode),
            'task': task,
            'success': success,
            'start_idx': len(self.all_data),
            'end_idx': len(self.all_data) + len(self.current_episode),
            'has_images': len(self.current_episode_images) > 0 if self.save_images else False,
        }

        self.episodes.append(episode_data)
        self.all_data.extend(self.current_episode)
        self.current_episode = []
        self.current_episode_images = []

    def finalize(self):
        """Finalize the dataset and save to disk."""
        print(f"\nFinalizing dataset to {self.root}")

        # Prepare data
        obs_list = [frame['observation.state'] for frame in self.all_data]
        action_list = [frame['action'] for frame in self.all_data]

        # Create DataFrame
        df = pd.DataFrame({
            'frame_idx': range(len(self.all_data)),
            'observation.state': obs_list,
            'action': action_list,
        })

        # Save data as Parquet
        data_path = self.root / "data" / "chunk-0000.parquet"
        df.to_parquet(data_path, engine='pyarrow')
        print(f"✓ Saved data: {data_path}")

        # Save episode metadata
        episodes_df = pd.DataFrame(self.episodes)
        episodes_path = self.root / "meta" / "episodes.parquet"
        episodes_df.to_parquet(episodes_path, engine='pyarrow')
        print(f"✓ Saved episodes: {episodes_path}")

        # Save info metadata
        info = {
            'repo_id': self.repo_id,
            'fps': self.fps,
            'total_episodes': len(self.episodes),
            'total_frames': len(self.all_data),
            'has_images': self.save_images and any(ep.get('has_images', False) for ep in self.episodes),
            'features': {
                'observation.state': {
                    'dtype': 'float32',
                    'shape': [len(obs_list[0])],
                },
                'action': {
                    'dtype': 'float32',
                    'shape': [len(action_list[0])],
                }
            }
        }

        # Add image metadata if images were saved
        if self.save_images and any(ep.get('has_images', False) for ep in self.episodes):
            info['features']['observation.images.top'] = {
                'dtype': 'uint8',
                'shape': [480, 640, 3],  # Default shape, actual may vary
                'storage': 'videos/episode_XXXXXX/frame_XXXXXX.png'
            }

        info_path = self.root / "meta" / "info.json"
        with open(info_path, 'w') as f:
            json.dump(info, f, indent=2)
        print(f"✓ Saved info: {info_path}")

        print(f"\nDataset finalized:")
        print(f"  Total episodes: {len(self.episodes)}")
        print(f"  Total frames: {len(self.all_data)}")
        print(f"  Location: {self.root}")


class SimpleV3Dataset(torch.utils.data.Dataset):
    """
    Load v3.0-compatible dataset for training.

    Compatible with PyTorch DataLoader.
    """

    def __init__(self, root):
        """
        Args:
            root: Dataset root directory
        """
        self.root = Path(root)

        # Load data
        data_path = self.root / "data" / "chunk-0000.parquet"
        self.df = pd.read_parquet(data_path)

        # Load metadata
        info_path = self.root / "meta" / "info.json"
        with open(info_path) as f:
            self.info = json.load(f)

        episodes_path = self.root / "meta" / "episodes.parquet"
        self.episodes = pd.read_parquet(episodes_path)

        print(f"\n✓ Loaded dataset from {self.root}")
        print(f"  Total episodes: {len(self.episodes)}")
        print(f"  Total frames: {len(self.df)}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        """Get a single frame."""
        row = self.df.iloc[idx]

        return {
            'observation.state': torch.from_numpy(np.array(row['observation.state'])).float(),
            'action': torch.from_numpy(np.array(row['action'])).float(),
        }


def collect_demonstrations(env, policy_fn, num_episodes, max_steps, task_description, repo_id, fps=20, save_images=True):
    """
    Collect demonstrations using v3.0-compatible format.

    Args:
        env: Gymnasium environment
        policy_fn: Policy function
        num_episodes: Number of episodes
        max_steps: Max steps per episode
        task_description: Task description
        repo_id: Dataset ID
        fps: Frames per second
        save_images: Whether to save rendered images

    Returns:
        collector, episodes_stats
    """
    collector = SimpleV3DatasetCollector(repo_id=repo_id, fps=fps, save_images=save_images)
    episodes_stats = []

    # Check if environment can render
    can_render = save_images and hasattr(env, 'render') and env.render_mode == 'rgb_array'

    if save_images and not can_render:
        print("Warning: save_images=True but environment doesn't support rgb_array rendering")
        print("         Images will not be saved.")

    print(f"\nCollecting {num_episodes} demonstrations (images: {save_images and can_render})...")

    for ep_idx in range(num_episodes):
        collector.start_episode()

        obs, info = env.reset()
        episode_reward = 0
        steps = 0

        for step in range(max_steps):
            action = policy_fn(obs)

            # Capture image if available
            image = None
            if can_render:
                image = env.render()

            collector.add_frame(obs, action, image=image)

            next_obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1
            obs = next_obs

            if terminated or truncated:
                break

        success = info.get('is_success', False)
        collector.save_episode(task=task_description, success=success)

        ep_stats = {
            'episode_idx': ep_idx,
            'total_reward': episode_reward,
            'length': steps,
            'success': success,
        }
        episodes_stats.append(ep_stats)

        print(f"Episode {ep_idx + 1}/{num_episodes}: "
              f"Reward = {episode_reward:.2f}, Steps = {steps}, Success = {success}")

    return collector, episodes_stats
