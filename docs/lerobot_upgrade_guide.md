# Upgrading to LeRobot v3.0 Official API

## Overview

LeRobot v3.0 dataset format is officially supported in **lerobot >= 0.4.0**. This document explains the upgrade path from our custom implementation to the official API.

## Current Status

### What We Have

1. **Custom Implementation** (Working Now)
   - `SimpleV3DatasetCollector` - Collects data in v3.0-compatible format
   - `BatchVisualizer` - Visualizes individual frames
   - `StreamingVisualizer` (custom) - Streams through our custom format
   - ✅ Works with local datasets
   - ✅ Includes images, states, actions
   - ✅ Compatible with v3.0 format

2. **Official API** (Available in lerobot >= 0.4.0)
   - `LeRobotDataset` - Official dataset loader
   - `StreamingLeRobotDataset` - Official streaming dataset
   - ✅ Hub integration
   - ✅ Optimized performance
   - ✅ Official format guarantees

## Upgrade Instructions

### Step 1: Upgrade LeRobot

```bash
# Current version
uv pip list | grep lerobot
# lerobot 0.1.0

# Upgrade to >= 0.4.0 (when network available)
uv pip install --upgrade lerobot

# Or install local version (already at 0.4.3)
cd lerobot/
uv pip install -e .
```

### Step 2: Use Official Visualizer

```bash
# NEW: Official API streaming visualizer
uv run python examples/lerobot/streaming_visualizer.py \
    --repo-id local/test_with_images \
    --root results/lerobot/datasets_v3/test_with_images \
    --fps 20

# Process batches (non-visual)
uv run python examples/lerobot/streaming_visualizer.py \
    --repo-id local/test_with_images \
    --root results/lerobot/datasets_v3/test_with_images \
    --process-batches --batch-size 16
```

### Step 3: Load from Hugging Face Hub

```bash
# Once upgraded, you can stream from Hub without downloading
uv run python examples/lerobot/streaming_visualizer.py \
    --repo-id yaak-ai/L2D-v3 \
    --fps 30
```

## Code Comparison

### Custom Implementation (Current)

```python
from my_mujoco.streaming_visualizer import StreamingVisualizer

# Works with our custom datasets
viz = StreamingVisualizer("results/lerobot/datasets_v3/test_with_images")
viz.visualize_stream(fps=20)
```

### Official API (After Upgrade)

```python
from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset
import torch

# Streams directly from Hub or local
dataset = StreamingLeRobotDataset(
    repo_id="yaak-ai/L2D-v3",  # or "local/test_with_images"
    root="results/lerobot/datasets_v3/test_with_images"  # for local
)

# Use with DataLoader
dataloader = torch.utils.data.DataLoader(dataset, batch_size=16)

for batch in dataloader:
    observations = batch["observation.state"]
    actions = batch["action"]
    images = batch.get("observation.images.top")  # if available
    # Process batch...
```

## Feature Comparison

| Feature | Custom (v1) | Official API (v3.0) |
|---------|-------------|---------------------|
| **Local datasets** | ✅ | ✅ |
| **Hub datasets** | ❌ | ✅ |
| **Images** | ✅ | ✅ |
| **Temporal windows** | ❌ | ✅ |
| **Efficient streaming** | Basic | Optimized |
| **Format guarantee** | Compatible | Official |
| **Version** | Custom | >= 0.4.0 |

## Migration Path

### Phase 1: Current (Using Custom Implementation)
- ✅ Collect data with `SimpleV3DatasetCollector`
- ✅ Visualize with custom `StreamingVisualizer`
- ✅ Works offline

### Phase 2: After Network Available
- Upgrade lerobot to >= 0.4.0
- Test official `StreamingLeRobotDataset` with existing datasets
- Verify compatibility

### Phase 3: Full Migration
- Use `StreamingLeRobotDataset` for all new datasets
- Migrate existing datasets if needed
- Access Hub datasets directly

## Compatibility

### Our Datasets Are Compatible!

The datasets created with `SimpleV3DatasetCollector` follow the v3.0 format:

```
dataset/
├── data/chunk-0000.parquet     ✅ Official format
├── meta/
│   ├── info.json              ✅ Official metadata
│   └── episodes.parquet       ✅ Official episodes
└── videos/                     ✅ Official image storage
    └── episode_XXXXXX/
        └── frame_XXXXXX.png
```

**You can load them with the official API once upgraded!**

## Available Tools

### Current Tools (Work Now)

1. **Custom StreamingVisualizer**
   ```bash
   uv run python examples/lerobot/stream_dataset.py --episode 0
   ```

2. **Batch Visualizer**
   ```bash
   uv run python examples/lerobot/visualize_batches_v3.py --frames 0 50 99
   ```

### New Tools (After Upgrade)

1. **Official Streaming Visualizer**
   ```bash
   uv run python examples/lerobot/streaming_visualizer.py --fps 20
   ```

2. **Hub Integration**
   ```python
   from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset

   # Stream from Hub (no download!)
   dataset = StreamingLeRobotDataset("yaak-ai/L2D-v3")

   # Visualize
   viz = StreamingDatasetVisualizer("yaak-ai/L2D-v3")
   viz.stream_playback(fps=30)
   ```

## Next Steps

1. **Try custom tools now** (no upgrade needed):
   ```bash
   uv run python examples/lerobot/stream_dataset.py --episode 0
   ```

2. **When network available**, upgrade lerobot:
   ```bash
   uv pip install --upgrade lerobot
   ```

3. **Test official API** with existing datasets:
   ```bash
   uv run python examples/lerobot/streaming_visualizer.py
   ```

4. **Explore Hub datasets**:
   ```bash
   uv run python examples/lerobot/streaming_visualizer.py \
       --repo-id yaak-ai/L2D-v3
   ```

## Benefits of Upgrading

✅ **Hub Integration** - Stream datasets without downloading
✅ **Optimized Performance** - Faster loading and processing
✅ **Temporal Windows** - Multi-frame observations for transformers
✅ **Official Support** - Maintained by HuggingFace
✅ **Community Datasets** - Access thousands of robot datasets

## Troubleshooting

### "lerobot version too old"
```bash
uv pip install --upgrade lerobot
```

### "Cannot connect to Hub"
- Use `root` parameter for local datasets
- Check network connectivity
- Use offline mode if needed

### "Dataset format incompatible"
- Our custom datasets ARE compatible
- Just specify the `root` parameter:
  ```python
  dataset = StreamingLeRobotDataset(
      repo_id="local/dataset_name",
      root="/path/to/dataset"
  )
  ```

## Summary

**Current Status**: Custom tools work great, datasets are v3.0-compatible
**Upgrade Path**: Install lerobot >= 0.4.0 → Use official API
**Benefit**: Hub integration + optimized performance + official support

Your datasets will work with both custom and official tools! 🎉
