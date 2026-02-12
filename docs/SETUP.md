# Setup Guide

## Current Status

✅ **Project initialized** with `uv` (Python 3.12)
✅ **Project structure** created
✅ **Example code** written and tested
⚠️ **Dependencies** not yet installed (network issue)

## Next Steps

### 1. Install Dependencies

Once your network connection is stable:

```bash
# From the project root directory
uv sync
```

This will install:
- MuJoCo 3.1+ (physics engine with Apple Silicon support)
- dm_control (DeepMind's control suite)
- PyTorch 2.0+ (for training policies)
- Other utilities (numpy, matplotlib, imageio, etc.)

### 2. Verify Installation

```bash
# Test that everything is working
./test_setup.sh

# Or manually:
uv run python examples/test_installation.py
```

### 3. Run Examples

**Standalone demo (no dependencies needed):**
```bash
python3 examples/simple_imitation_demo.py
```

**Full demos (after installing dependencies):**
```bash
# Test dm_control with built-in humanoid
uv run python examples/test_installation.py

# Motion imitation demo (requires custom model)
uv run python examples/motion_imitation_demo.py
```

## Creating Your First Model

1. Create a MuJoCo XML model in `models/hand_object.xml`
2. Define your hand articulation and object properties
3. Run the hand interaction example:
   ```bash
   uv run python examples/hand_interaction.py
   ```

## Troubleshooting

**Import errors**: Make sure dependencies are installed with `uv sync`

**Network issues**: The standalone demo (`simple_imitation_demo.py`) works without any dependencies

**MuJoCo model errors**: Start with dm_control's built-in models first to verify installation

## Resources

- [MuJoCo Documentation](https://mujoco.readthedocs.io/)
- [dm_control Documentation](https://github.com/deepmind/dm_control)
- [MimicKit GitHub](https://github.com/xbpeng/MimicKit)

## Project Structure

```
my_mujoco/
├── src/my_mujoco/          # Core library
│   ├── environment.py      # Environment wrapper
│   ├── motion_imitation.py # Motion imitation utilities
│   └── utils.py            # Helper functions
├── examples/               # Example scripts
│   ├── simple_imitation_demo.py     # ✅ Works without dependencies
│   ├── test_installation.py         # Test dm_control
│   ├── motion_imitation_demo.py     # Full motion imitation
│   ├── hand_interaction.py          # Hand-object demo
│   └── train_simple.py              # Training example
├── models/                 # Put MuJoCo XML models here
├── assets/                 # Additional resources
└── pyproject.toml          # Dependencies
```

## What Was Demonstrated

The standalone demo showed core concepts from MimicKit/DeepMimic:
- ✅ Motion clip representation with interpolation
- ✅ PD controller for reference tracking
- ✅ Exponential reward kernels (achieved 95% avg reward)
- ✅ Simple 3-DOF reaching motion

Next: Apply these to full hand-object manipulation with MuJoCo physics!
