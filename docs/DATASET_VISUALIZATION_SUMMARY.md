# Dataset Visualization System - Complete Summary

## 🎯 What We Built

A comprehensive dataset visualization system for LeRobot v3.0 datasets with **images, states, and actions**.

## 📦 Available Datasets

### 1. test_with_images ✅ **HAS IMAGES**
- **Location**: `results/lerobot/datasets_v3/test_with_images/`
- **Size**: 2 episodes, 100 frames, 100 images
- **Format**: LeRobot v3.0 compatible
- **Images**: 640x480 RGB @ ~22KB each
- **Use this for**: Testing visualization features

### 2. so_arm100_reach_v3 (No images)
- **Location**: `results/lerobot/datasets_v3/so_arm100_reach_v3/`
- **Size**: 20 episodes, 10,000 frames
- **Format**: LeRobot v3.0 compatible
- **Use this for**: Aggregate statistics

## 🛠️ Visualization Tools

### Tool 1: Custom Streaming Visualizer (✅ Works Now)

**File**: `examples/lerobot/stream_dataset.py`
**Uses**: Custom `StreamingVisualizer` class

```bash
# Stream episode with images, states, and actions
uv run python examples/lerobot/stream_dataset.py --episode 0

# Show batch statistics
uv run python examples/lerobot/stream_dataset.py --stats
```

**Features**:
- ✅ Works with current setup (no upgrade needed)
- ✅ Shows images, states, and actions
- ✅ Adjustable FPS playback
- ✅ Batch processing
- ✅ Works with `test_with_images` dataset

---

### Tool 2: Official LeRobot Streaming Visualizer (⏳ After Upgrade)

**File**: `examples/lerobot/streaming_visualizer.py`
**Uses**: Official `StreamingLeRobotDataset` API

```bash
# Requires lerobot >= 0.4.0 upgrade

# Stream local dataset
uv run python examples/lerobot/streaming_visualizer.py \
    --repo-id local/test_with_images \
    --root results/lerobot/datasets_v3/test_with_images

# Stream from Hugging Face Hub (no download!)
uv run python examples/lerobot/streaming_visualizer.py \
    --repo-id yaak-ai/L2D-v3 --fps 30
```

**Features**:
- ⏳ Requires lerobot >= 0.4.0
- ✅ Hub integration
- ✅ Optimized performance
- ✅ Temporal windows support
- ✅ Official format guarantee

---

### Tool 3: Batch-Level Visualizer

**File**: `examples/lerobot/visualize_batches_v3.py`

```bash
# Visualize specific frames with images
uv run python examples/lerobot/visualize_batches_v3.py --frames 0 25 49

# Grid view
uv run python examples/lerobot/visualize_batches_v3.py --batch

# Episode sequence
uv run python examples/lerobot/visualize_batches_v3.py --episode 0
```

**Features**:
- ✅ Frame-by-frame inspection
- ✅ Automatic image loading
- ✅ Episode context
- ✅ Save individual frames

---

### Tool 4: Dataset Statistics Visualizer

**File**: `examples/lerobot/visualize_dataset_v3.py`

```bash
# Generate 6 statistical plots
uv run python examples/lerobot/visualize_dataset_v3.py
```

**Features**:
- ✅ Episode statistics
- ✅ State/action distributions
- ✅ Trajectory plots
- ✅ Correlation heatmaps

## 🚀 Quick Start

### Test With Dataset That Has Images

```bash
# 1. Check the dataset exists
ls results/lerobot/datasets_v3/test_with_images/videos/

# 2. Stream it with images
uv run python examples/lerobot/stream_dataset.py --episode 0

# 3. Visualize individual frames
uv run python examples/lerobot/visualize_batches_v3.py --frames 0 25 49

# 4. Show statistics
uv run python examples/lerobot/stream_dataset.py --stats
```

### Create New Dataset With Images

```bash
# Run the test script
uv run python examples/lerobot/test_image_dataset.py

# This creates: results/lerobot/datasets_v3/test_with_images/
# - 2 episodes
# - 100 frames
# - 100 images (50 per episode)
```

## 📊 What Each Tool Shows

### Streaming Visualizer
```
┌─────────────────────┬─────────────────────┐
│                     │                     │
│  Camera Image       │  State Values       │
│  (640x480)          │  (Bar Chart)        │
│                     │                     │
│                     ├─────────────────────┤
│                     │  Action Values      │
│                     │  (Bar Chart)        │
└─────────────────────┴─────────────────────┘
```

### Features Per Tool

| Tool | Images | States | Actions | Interactive | Batch |
|------|--------|--------|---------|-------------|-------|
| **Custom Stream** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Official Stream** | ✅ | ✅ | ✅ | ✅ | ✅ |
| **Batch Viz** | ✅ | ✅ | ✅ | ❌ | ✅ |
| **Stats Viz** | ❌ | ✅ | ✅ | ❌ | ❌ |

## 🔄 Upgrade Path

### Current (lerobot 0.1.0)
- ✅ Custom visualizers work
- ✅ Datasets are v3.0-compatible
- ✅ All features except Hub integration

### After Upgrade (lerobot >= 0.4.0)
- ✅ Official API support
- ✅ Hub integration
- ✅ Optimized streaming
- ✅ Temporal windows

**Upgrade when network available**:
```bash
uv pip install --upgrade lerobot
# or
cd lerobot/ && uv pip install -e .
```

## 📁 File Structure

```
my_mujoco/
├── src/my_mujoco/
│   ├── streaming_visualizer.py      # Custom streaming
│   └── batch_visualizer.py          # Batch visualization
├── examples/lerobot/
│   ├── stream_dataset.py            # ✅ USE THIS NOW
│   ├── streaming_visualizer.py      # After upgrade
│   ├── visualize_batches_v3.py      # Frame inspection
│   ├── visualize_dataset_v3.py      # Statistics
│   └── test_image_dataset.py        # Create test data
├── results/lerobot/datasets_v3/
│   ├── test_with_images/            # ✅ HAS IMAGES
│   │   ├── data/chunk-0000.parquet
│   │   ├── videos/episode_000000/
│   │   │   ├── frame_000000.png
│   │   │   └── ...
│   │   └── meta/
│   └── so_arm100_reach_v3/          # No images
└── docs/
    ├── visualization_guide.md       # Full guide
    ├── lerobot_upgrade_guide.md    # Upgrade instructions
    └── batch_visualization.md      # Batch tool docs
```

## 🎬 Demo Commands

```bash
# 1. Stream with images (RECOMMENDED)
uv run python examples/lerobot/stream_dataset.py --episode 0 --fps 20

# 2. Batch statistics
uv run python examples/lerobot/stream_dataset.py --stats --batch-size 8

# 3. Individual frames
uv run python examples/lerobot/visualize_batches_v3.py --frames 0 50 99

# 4. Episode sequence
uv run python examples/lerobot/visualize_batches_v3.py --episode 0

# 5. Dataset statistics
uv run python examples/lerobot/visualize_dataset_v3.py
```

## ✅ What Works Right Now

1. ✅ **Streaming visualization** with images, states, and actions
2. ✅ **Batch processing** and statistics
3. ✅ **Frame-level inspection** with automatic image loading
4. ✅ **Dataset with images** ready to use
5. ✅ **v3.0-compatible format** ready for upgrade

## 📚 Documentation

- **Quick Start**: This file
- **Full Guide**: `docs/visualization_guide.md`
- **Upgrade Guide**: `docs/lerobot_upgrade_guide.md`
- **Batch Details**: `docs/batch_visualization.md`
- **Main README**: `CLAUDE.md`

## 🎯 Use Cases

### 1. Debug Policy Behavior
```bash
# Stream episode to see what the robot is doing
uv run python examples/lerobot/stream_dataset.py --episode 0
```

### 2. Inspect Failed Episodes
```bash
# Find specific problem frames
uv run python examples/lerobot/visualize_batches_v3.py --frames 450 475 499
```

### 3. Analyze Dataset Quality
```bash
# Get statistics
uv run python examples/lerobot/stream_dataset.py --stats

# Or full plots
uv run python examples/lerobot/visualize_dataset_v3.py
```

### 4. Create Training Videos
```bash
# Stream at different speeds
uv run python examples/lerobot/stream_dataset.py --episode 0 --fps 60
```

## 🔧 Troubleshooting

### "No images found in dataset"
→ Use `test_with_images` dataset:
```bash
uv run python examples/lerobot/stream_dataset.py
```

### "Dataset not found"
→ Create test dataset first:
```bash
uv run python examples/lerobot/test_image_dataset.py
```

### "lerobot version too old" (for official API)
→ Upgrade when network available:
```bash
uv pip install --upgrade lerobot
```

## 🎉 Summary

You now have:
- ✅ **Dataset with images**: `test_with_images` (100 frames, 100 images)
- ✅ **4 visualization tools**: Streaming, batch, stats, and official API
- ✅ **v3.0-compatible format**: Ready for Hub when upgraded
- ✅ **Working examples**: Test and demonstrate all features

**Try it now**:
```bash
uv run python examples/lerobot/stream_dataset.py --episode 0
```

Enjoy your streaming dataset visualizer! 🚀
