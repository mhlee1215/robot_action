# Dataset Visualization Guide

Complete guide for visualizing LeRobot v3.0 datasets with images, states, and actions.

## Available Datasets

### 1. test_with_images (✅ Has Images)
- **Location**: `results/lerobot/datasets_v3/test_with_images/`
- **Size**: 2 episodes, 100 frames total
- **Images**: 50 images per episode (640x480 RGB)
- **Task**: SO-ARM100 reaching task
- **Use**: Perfect for testing visualization features

### 2. so_arm100_reach_v3 (❌ No Images)
- **Location**: `results/lerobot/datasets_v3/so_arm100_reach_v3/`
- **Size**: 20 episodes, 10,000 frames total
- **Images**: None (collected before image support was added)
- **Task**: SO-ARM100 reaching task
- **Use**: Dataset statistics and aggregate analysis

## Visualization Tools

### 1. Dataset-Level Visualizer (`DatasetV3Visualizer`)

**Purpose**: Aggregate statistics across entire dataset

**Features**:
- Episode statistics (lengths, success rates)
- State/action distributions
- Trajectory plots
- Correlation heatmaps

**Usage**:
```bash
uv run python examples/lerobot/visualize_dataset_v3.py
```

**Output**: 6 statistical plots in `visualizations/` directory

---

### 2. Batch-Level Visualizer (`BatchVisualizer`)

**Purpose**: Detailed per-frame visualization

**Features**:
- Individual frame details (states, actions, episode context)
- Automatic image loading if dataset has images
- Batch grid comparisons
- Episode sequence views

**Usage**:
```bash
# Visualize specific frames
uv run python examples/lerobot/visualize_batches_v3.py --frames 0 25 49

# Batch grid
uv run python examples/lerobot/visualize_batches_v3.py --batch

# Episode sequence
uv run python examples/lerobot/visualize_batches_v3.py --episode 0
```

**Output**: Frame visualizations in `batch_viz/` directory

---

### 3. Streaming Visualizer (`StreamingVisualizer`) ⭐ NEW

**Purpose**: Real-time playback and batch processing

**Features**:
- Stream through episodes like a video
- Adjustable playback speed (FPS)
- Batch-by-batch data loading
- Interactive matplotlib display
- **Shows images, states, and actions simultaneously**

**Usage**:
```bash
# Stream entire dataset
uv run python examples/lerobot/stream_dataset.py

# Stream specific episode at 30 FPS
uv run python examples/lerobot/stream_dataset.py --episode 0 --fps 30

# Show batch statistics
uv run python examples/lerobot/stream_dataset.py --stats --batch-size 8
```

**Output**: Interactive matplotlib window with live updates

---

## Quick Start Examples

### View Dataset with Images

```bash
# 1. Check what datasets you have
ls results/lerobot/datasets_v3/

# 2. Stream the test dataset with images
uv run python examples/lerobot/stream_dataset.py --episode 0

# 3. Visualize individual frames with images
uv run python examples/lerobot/show_dataset_with_images.py
```

### Create New Dataset with Images

```bash
# Create a test dataset with images
uv run python examples/lerobot/test_image_dataset.py

# This will create a dataset at:
# results/lerobot/datasets_v3/test_with_images/

# Then visualize it:
uv run python examples/lerobot/stream_dataset.py --episode 0
```

### Analyze Existing Dataset (No Images)

```bash
# Get aggregate statistics
uv run python examples/lerobot/visualize_dataset_v3.py

# View individual frames (no images will be shown)
uv run python examples/lerobot/visualize_batches_v3.py --frames 0 100
```

## Dataset Structure with Images

```
dataset_path/
├── data/
│   └── chunk-0000.parquet          # States and actions
├── meta/
│   ├── info.json                   # Dataset metadata (includes image info)
│   └── episodes.parquet            # Episode boundaries
├── videos/
│   ├── episode_000000/
│   │   ├── frame_000000.png        # First frame image
│   │   ├── frame_000001.png
│   │   └── ...
│   └── episode_000001/
│       └── ...
├── visualizations/                 # DatasetV3Visualizer output
│   ├── episode_statistics.png
│   ├── state_distributions.png
│   └── ...
└── batch_viz/                      # BatchVisualizer output
    ├── frame_000000.png
    ├── frame_000025.png
    └── ...
```

## Comparison Table

| Feature | Dataset Visualizer | Batch Visualizer | Streaming Visualizer |
|---------|-------------------|------------------|---------------------|
| **Speed** | Fast (aggregate) | Medium | Medium |
| **Shows Images** | ❌ | ✅ | ✅ |
| **Interactive** | ❌ | ❌ | ✅ |
| **Use Case** | Statistics | Frame inspection | Playback/streaming |
| **Output** | Static plots | Static plots | Live display |
| **Batch Processing** | ❌ | ✅ | ✅ |

## Performance Notes

### Dataset with Images
- **Storage**: ~22KB per image (640x480 PNG)
- **100 frames**: ~2.2 MB
- **10,000 frames**: ~220 MB

### Visualization Speed
- **Static plots**: ~0.1s per frame
- **Streaming**: Real-time at 20 FPS
- **Batch loading**: ~0.01s per batch of 8 frames

## Tips

1. **Use streaming visualizer** to watch episodes like videos
2. **Use batch visualizer** to inspect specific problematic frames
3. **Use dataset visualizer** to get aggregate statistics
4. **Enable images during collection** if you need visual debugging
5. **Disable images** if you only care about state/action data (saves storage)

## Troubleshooting

### "No images found in dataset"
- Dataset was collected without `render_mode='rgb_array'`
- Re-collect with `save_images=True` (default)

### "Window closed" during streaming
- This is normal - close window to stop streaming
- Use `Ctrl+C` to interrupt

### Images not displaying
- Check if `has_images: true` in `meta/info.json`
- Verify `videos/episode_XXXXXX/` directories exist
- Check image file permissions

## Next Steps

1. **Collect a larger dataset with images** for your actual task
2. **Use streaming visualizer** to debug policy behavior
3. **Create visualizations** for presentations/papers
4. **Batch process** data for training pipeline

For more details, see the individual documentation files in `docs/`.
