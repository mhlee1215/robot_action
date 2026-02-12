# Dataset Visualization Module

Comprehensive visualization tools for LeRobot v3.0 datasets.

## Overview

The `DatasetV3Visualizer` module provides rich visualizations for analyzing datasets stored in the LeRobot v3.0 format (Parquet-based).

## Dataset v3.0 Format

The visualizer expects datasets with the following structure:
```
dataset_path/
├── data/
│   └── chunk-0000.parquet    # Contains observation.state and action data
├── meta/
│   ├── info.json             # Dataset metadata and feature schema
│   └── episodes.parquet      # Episode boundaries and statistics
└── videos/                   # Optional video recordings
```

## Features

### 1. Episode Statistics
- Episode length distribution and timeline
- Success rate analysis (pie chart)
- Cumulative steps collected

### 2. State Distributions
- Histograms for all state dimensions
- Mean values and ranges
- Distribution analysis across the entire dataset

### 3. Action Distributions
- Histograms for all action dimensions
- Mean values and ranges
- Distribution analysis across the entire dataset

### 4. State Trajectories
- Time-series plots of state evolution
- Overlay multiple episodes for comparison
- Customizable state dimension names

### 5. Action Trajectories
- Time-series plots of action evolution
- Overlay multiple episodes for comparison
- Customizable action dimension names

### 6. State-Action Correlation
- Correlation heatmap between all states and actions
- Identify relationships between observations and actions
- Useful for understanding policy behavior

## Usage

### Command Line

```bash
# Visualize default SO-ARM100 dataset
uv run python examples/lerobot/visualize_dataset_v3.py

# Visualize a custom dataset
uv run python examples/lerobot/visualize_dataset_v3.py --dataset /path/to/dataset

# Create individual plots only
uv run python examples/lerobot/visualize_dataset_v3.py --individual
```

### Python API

```python
from my_mujoco.dataset_visualizer import DatasetV3Visualizer

# Create visualizer
viz = DatasetV3Visualizer("path/to/dataset")

# Print summary statistics
viz.print_summary()

# Generate full report (all 6 plots)
viz.generate_full_report(
    state_names=['Joint 0', 'Joint 1', ...],
    action_names=['Action 0', 'Action 1', ...]
)

# Or create individual plots
viz.plot_episode_statistics(save=True)
viz.plot_state_distributions(save=True)
viz.plot_action_distributions(save=True)
viz.plot_trajectories(episode_indices=[0, 5, 10], save=True)
viz.plot_action_trajectories(save=True)
viz.plot_state_action_correlation(save=True)
```

## Output

All visualizations are saved as high-resolution PNG files (150 DPI) in the `visualizations/` subdirectory of the dataset path.

Example output:
```
dataset_path/visualizations/
├── episode_statistics.png
├── state_distributions.png
├── action_distributions.png
├── state_trajectories.png
├── action_trajectories.png
└── state_action_correlation.png
```

## Example: SO-ARM100 Dataset

For the SO-ARM100 reaching task dataset, the visualizer provides:

**State space (22 dimensions):**
- Joint positions (6)
- Joint velocities (6)
- End-effector position (3)
- Target position (3)
- Distance to target (1)
- Time step (1)
- Success flag (1)
- Reward (1)

**Action space (6 dimensions):**
- Joint position commands (6)

The visualization helps analyze:
- How well the policy learned to reach targets
- Distribution of joint angles and velocities
- Correlation between end-effector position and actions
- Success rates across episodes

## Requirements

- pandas
- numpy
- matplotlib
- seaborn
- pyarrow (for Parquet support)

All requirements are included in the project's `pyproject.toml`.

## Customization

You can customize visualizations by:
1. Providing custom state/action names
2. Selecting specific episodes to visualize
3. Modifying plot styles (seaborn themes)
4. Adjusting output resolution and format

See the `DatasetV3Visualizer` class documentation for full API details.
