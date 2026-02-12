# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Physical AI research project focused on hand-object interaction in real-world environments using MuJoCo physics simulation. Includes both simulation of dexterous manipulation and training of AI models for hand control.

## Development Setup

This project uses `uv` for fast Python package management on Apple Silicon.

### Initial Setup

```bash
# Install dependencies (after network is available)
uv sync

# Activate the virtual environment
source .venv/bin/activate
```

### Dependencies

- **MuJoCo** (>=3.1.0): Core physics engine with native Apple Silicon support
- **dm_control** (>=1.0.14): DeepMind's control suite and MuJoCo wrapper
- **PyTorch** (>=2.0.0): Deep learning framework for training policies
- **numpy, matplotlib, imageio**: Utilities for data processing and visualization

## Project Structure

```
my_mujoco/
├── src/my_mujoco/       # Main package
│   ├── environment.py   # Base environment wrapper for hand-object tasks
│   ├── utils.py         # Utility functions (distance, grasp quality, etc.)
│   └── dataset_visualizer.py  # v3.0 dataset visualization tools
├── examples/            # Example scripts
│   ├── test_installation.py   # Verify dm_control installation
│   ├── hand_interaction.py    # Basic hand-object interaction demo
│   ├── train_simple.py        # Simple RL training example
│   └── lerobot/               # LeRobot dataset examples
│       ├── visualize_dataset_v3.py  # Visualize v3.0 datasets
│       └── train_so_arm100_v3_act.py  # Train ACT policy
├── models/              # MuJoCo XML model files (to be added)
├── assets/              # Additional assets (meshes, textures)
└── pyproject.toml       # Project configuration and dependencies
```

## Architecture

### Core Components

- **HandObjectEnv** (src/my_mujoco/environment.py): Base environment class that wraps MuJoCo physics
  - Provides `reset()`, `step()`, `render()` interface
  - Override `_compute_reward()` and `_check_done()` for specific tasks
  - Uses dm_control's Physics class for simulation

- **Utilities** (src/my_mujoco/utils.py): Helper functions for manipulation
  - Distance computation between objects
  - Grasp quality metrics based on contacts
  - Quaternion/rotation matrix conversions

- **DatasetV3Visualizer** (src/my_mujoco/dataset_visualizer.py): Dataset visualization tools
  - Comprehensive visualizations for LeRobot v3.0 datasets
  - Episode statistics (lengths, success rates, cumulative steps)
  - State and action distributions
  - Trajectory plots for states and actions
  - State-action correlation heatmaps
  - Generate full visualization reports with all plots

- **BatchVisualizer** (src/my_mujoco/batch_visualizer.py): Batch-level visualization tools
  - Visualize individual frames with detailed state/action information
  - Show episode context (progress, step number, success status)
  - Batch grid visualization for comparing multiple frames
  - Episode sequence visualization showing state/action evolution
  - Generate animation frames for creating videos
  - Optional environment rendering for visual feedback

### Extending the Codebase

To create a new hand-object task:
1. Create a MuJoCo XML model in `models/`
2. Subclass `HandObjectEnv` and implement reward/done logic
3. Add example script in `examples/` to demonstrate the task

### Motion Imitation

The codebase includes motion imitation utilities inspired by MimicKit and DeepMimic:
- **MotionClip** (src/my_mujoco/motion_imitation.py): Container for reference motion data
- **ImitationController**: PD controller for tracking reference motions
- **compute_imitation_reward()**: Reward function for motion matching
- Reference motion loading/saving in .npz format

Use motion imitation for:
- Learning natural hand movements from demonstrations
- Bootstrapping RL policies with reference trajectories
- Tracking complex manipulation motions

## Common Commands

### Test Installation
```bash
# Verify dm_control and MuJoCo are working
uv run python examples/test_installation.py
```

### Run Hand Interaction Demo
```bash
# Requires a model at models/hand_object.xml
uv run python examples/hand_interaction.py
```

### Training
```bash
# Simple training example (requires model)
uv run python examples/train_simple.py
```

### Running Single Scripts
```bash
# Use uv run to execute with proper environment
uv run python <script_name>.py
```

### Motion Imitation Demo
```bash
# Test motion imitation utilities
uv run python examples/motion_imitation_demo.py
```

### Visualization Demo (No Dependencies Required)
```bash
# Run comprehensive demo with visualizations
python3 examples/demo_with_visualization.py

# Output: 5 detailed plots in demo_output/ directory
# - Joint trajectories (target vs actual)
# - Performance metrics (error & reward)
# - Control torques
# - Phase space analysis
# - Summary statistics
```

### Dataset Visualization (v3.0)
```bash
# Visualize LeRobot v3.0 datasets with comprehensive plots
uv run python examples/lerobot/visualize_dataset_v3.py

# Visualize a custom dataset
uv run python examples/lerobot/visualize_dataset_v3.py --dataset /path/to/dataset

# Individual plot example
uv run python examples/lerobot/visualize_dataset_v3.py --individual

# Output: 6 visualization plots in dataset_path/visualizations/ directory
# - episode_statistics.png: Episode lengths, success rates, cumulative steps
# - state_distributions.png: Histograms for all state variables
# - action_distributions.png: Histograms for all actions
# - state_trajectories.png: State evolution over time (first 5 episodes)
# - action_trajectories.png: Action evolution over time (first 5 episodes)
# - state_action_correlation.png: Correlation heatmap between states and actions
```

### Batch-Level Visualization (v3.0)
```bash
# Visualize specific frames with detailed information (includes images if available)
uv run python examples/lerobot/visualize_batches_v3.py --frames 0 100 500

# Visualize a batch of frames in a grid
uv run python examples/lerobot/visualize_batches_v3.py --batch

# Visualize an episode sequence (10 evenly-spaced frames)
uv run python examples/lerobot/visualize_batches_v3.py --episode 5

# Generate animation frames for creating videos
uv run python examples/lerobot/visualize_batches_v3.py --animate 3

# Output: Frame visualizations in dataset_path/batch_viz/ directory
# Each frame shows: state values, action values, episode context, and images (if dataset has them)
# Images are automatically displayed if they were collected during dataset creation
```

### Collecting Datasets with Images
```bash
# The dataset collector automatically saves images if the environment has rgb_array rendering

# Example: Collect dataset with images
uv run python -c "
from examples.lerobot.so_arm100_env import SOARM100Env
from examples.lerobot.simple_v3_dataset import collect_demonstrations

env = SOARM100Env(task='reach', render_mode='rgb_array')  # Enable rendering!
collector, stats = collect_demonstrations(
    env, policy_fn, num_episodes=10, max_steps=500,
    task_description='Task name', repo_id='local/dataset_name',
    save_images=True  # Save images (default)
)
collector.finalize()
env.close()
"

# Images are stored in videos/episode_XXXXXX/frame_XXXXXX.png
# Batch visualizer will automatically load and display them
```

### Streaming Dataset Visualization
```bash
# CURRENT: Custom streaming visualizer (works now)
uv run python examples/lerobot/stream_dataset.py

# Stream specific episode at 30 FPS
uv run python examples/lerobot/stream_dataset.py --episode 0 --fps 30

# Show batch statistics (non-interactive)
uv run python examples/lerobot/stream_dataset.py --stats --batch-size 8

# NEW: Official LeRobot v3.0 streaming visualizer (requires lerobot >= 0.4.0)
# Works with both local datasets and Hugging Face Hub
uv run python examples/lerobot/streaming_visualizer.py --fps 20

# Stream from Hugging Face Hub (no local download needed)
uv run python examples/lerobot/streaming_visualizer.py \
    --repo-id yaak-ai/L2D-v3 --fps 30

# Process batches without visualization
uv run python examples/lerobot/streaming_visualizer.py \
    --process-batches --batch-size 16

# Features:
# - Real-time playback of episodes with images, states, and actions
# - Adjustable playback speed (FPS)
# - Batch-by-batch data loading
# - Interactive matplotlib visualization
# - Hub integration (official API only)
# - Memory-efficient streaming
```

### LeRobot v3.0 Upgrade
```bash
# Check current version
uv pip list | grep lerobot

# Upgrade to official v3.0 support (requires lerobot >= 0.4.0)
# Note: Currently at 0.1.0, upgrade when network available

# Local lerobot repo (already at 0.4.3) can be installed:
cd lerobot/
uv pip install -e .

# See docs/lerobot_upgrade_guide.md for details
```

### Example Dataset with Images
```bash
# Create a small test dataset with images (2 episodes, 100 frames total)
uv run python examples/lerobot/test_image_dataset.py

# This creates: results/lerobot/datasets_v3/test_with_images/
# - data/chunk-0000.parquet (states, actions)
# - videos/episode_000000/ (50 images)
# - videos/episode_000001/ (50 images)
# - meta/info.json (includes image metadata)

# Visualize it:
uv run python examples/lerobot/stream_dataset.py --episode 0
```

## MuJoCo Model Development

Place MuJoCo XML model files in the `models/` directory. Models should define:
- Hand articulation (joints, actuators)
- Object geometry and physics properties
- Contact parameters for realistic interaction
- Camera views for rendering

## Notes for Apple Silicon

- MuJoCo 3.0+ has native ARM64 support - no Rosetta needed
- PyTorch MPS (Metal Performance Shaders) backend available but CPU is often sufficient for small-scale training
- For large-scale training, consider cloud GPUs (vast.ai, Lambda Labs, etc.)
