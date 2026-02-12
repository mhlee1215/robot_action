# Batch-Level Dataset Visualization

Visualize individual frames and batches from LeRobot v3.0 datasets with detailed state/action information.

## Overview

The `BatchVisualizer` module provides frame-level visualizations for analyzing individual data points in datasets stored in the LeRobot v3.0 format (Parquet-based).

## Features

### 1. Individual Frame Visualization
Detailed visualization of a single frame showing:
- **State Values**: Bar plot of all state dimensions with values labeled
- **Action Values**: Bar plot of all action dimensions with values labeled
- **Episode Context**: Frame position in episode, progress percentage, success status
- **Statistics**: Min, max, mean values for states and actions
- **Optional Rendering**: Replay episode in environment to show visual frame

### 2. Batch Grid Visualization
View multiple frames in a grid layout:
- Heatmap representation of states for each frame
- Compare frames from different episodes
- Compact overview of dataset samples

### 3. Episode Sequence Visualization
Track state and action evolution over time:
- 10 evenly-spaced frames from a single episode
- Side-by-side state and action heatmaps
- Shows temporal patterns and behavior changes

### 4. Animation Frame Generation
Create frames for video animations:
- Generate one frame per timestep
- Consistent y-axis scaling across frames
- Ready for ffmpeg conversion to video

## Usage

### Command Line

```bash
# Visualize specific frames
uv run python examples/lerobot/visualize_batches_v3.py --frames 0 100 500

# Visualize a batch grid
uv run python examples/lerobot/visualize_batches_v3.py --batch

# Visualize episode sequence
uv run python examples/lerobot/visualize_batches_v3.py --episode 5

# Visualize with environment rendering (slower, shows robot)
uv run python examples/lerobot/visualize_batches_v3.py --frames 100 --render

# Generate animation frames
uv run python examples/lerobot/visualize_batches_v3.py --animate 3

# Convert animation frames to video
ffmpeg -framerate 20 -pattern_type glob -i 'batch_viz/animation_ep3/*.png' \
    -c:v libx264 -pix_fmt yuv420p episode_3.mp4
```

### Python API

```python
from my_mujoco.batch_visualizer import BatchVisualizer

# Create visualizer
viz = BatchVisualizer("path/to/dataset")

# Visualize a single frame
viz.visualize_frame(
    frame_idx=100,
    state_names=['Joint 0', 'Joint 1', ...],
    action_names=['Action 0', 'Action 1', ...],
    show_image=False,
    save=True
)

# Visualize a batch of frames
viz.visualize_batch(
    frame_indices=[0, 50, 100, 150, 200],
    save=True
)

# Visualize episode sequence
viz.visualize_episode_sequence(
    episode_idx=5,
    num_frames=10,
    state_names=['Joint 0', ...],
    save=True
)

# Generate animation frames
frame_paths = viz.create_state_evolution_animation_frames(
    episode_idx=3,
    state_names=['Joint 0', ...],
    save_frames=True
)
```

### With Environment Rendering

```python
from my_mujoco.batch_visualizer import BatchVisualizer
from so_arm100_env import SOARM100Env

# Create environment for rendering
env = SOARM100Env(task="reach", render_mode="rgb_array")

# Create visualizer with environment
viz = BatchVisualizer("path/to/dataset", env=env)

# Visualize frame with rendered image
viz.visualize_frame(
    frame_idx=100,
    state_names=['Joint 0', ...],
    action_names=['Action 0', ...],
    show_image=True,  # This will render the frame
    save=True
)

env.close()
```

## Output

All visualizations are saved as high-resolution PNG files (150 DPI) in the `batch_viz/` subdirectory of the dataset path.

### Example Output Structure

```
dataset_path/batch_viz/
├── frame_000000.png           # Individual frame visualizations
├── frame_000100.png
├── frame_000500.png
├── batch_0_to_1050.png        # Batch grid visualization
├── episode_5_sequence.png     # Episode sequence
└── animation_ep3/             # Animation frames
    ├── frame_0000.png
    ├── frame_0001.png
    └── ...
```

## Example: SO-ARM100 Dataset

For the SO-ARM100 reaching task, each frame visualization shows:

**State Space (22 dimensions):**
- Positions: J0-J5 (6 joint angles)
- Velocities: dJ0-dJ5 (6 joint velocities)
- End-effector: EE_X, EE_Y, EE_Z (3D position)
- Target: T_X, T_Y, T_Z (3D target position)
- Metadata: Distance, Time, Success, Reward

**Action Space (6 dimensions):**
- Joint commands: J0_cmd through J5_cmd

**Episode Context:**
- Episode index and task name
- Current step / total steps
- Progress percentage
- Success status

## Use Cases

### 1. Debugging Failed Episodes
```python
# Find failed episodes
failed_eps = viz.episodes[viz.episodes['success'] == False]

# Visualize critical frames from failed episode
ep_idx = failed_eps.iloc[0]['episode_idx']
viz.visualize_episode_sequence(ep_idx, num_frames=10, save=True)
```

### 2. Analyzing State Transitions
```python
# Visualize consecutive frames to see state changes
viz.visualize_batch(
    frame_indices=[100, 101, 102, 103, 104],
    save=True
)
```

### 3. Creating Training Videos
```python
# Generate animation frames for all episodes
for ep_idx in range(5):
    viz.create_state_evolution_animation_frames(
        episode_idx=ep_idx,
        save_frames=True
    )
```

### 4. Verifying Data Quality
```python
# Check random samples from dataset
import random
random_frames = random.sample(range(len(viz.data)), 10)

for frame_idx in random_frames:
    viz.visualize_frame(frame_idx, save=True)
```

## Requirements

- pandas
- numpy
- matplotlib
- seaborn
- pyarrow (for Parquet support)
- Optional: gymnasium environment for rendering

All requirements are included in the project's `pyproject.toml`.

## Performance Notes

- **Without rendering**: Very fast (~0.1s per frame)
- **With rendering**: Slower (~1-2s per frame) due to environment replay
- **Animation generation**: ~20-50s for 500 frames
- **Batch grids**: Fast, good for quick dataset overview

## Tips

1. **Use batch grids** for quick dataset overview
2. **Use individual frames** for detailed analysis
3. **Use episode sequences** to understand temporal behavior
4. **Enable rendering** only when you need visual confirmation
5. **Generate animations** to create shareable videos of learned behaviors
