# my_mujoco

Physical AI training for hand-object interaction using MuJoCo.

## Overview

This project provides a framework for practicing physical AI with MuJoCo, focusing on dexterous hand manipulation and object interaction in simulated real-world environments. It includes environment wrappers, utilities, and example training scripts.

## Quick Start

### Prerequisites

- Python 3.12+
- `uv` package manager ([installation guide](https://github.com/astral-sh/uv))

### Installation

```bash
# Clone the repository
git clone <your-repo-url>
cd my_mujoco

# Install dependencies
uv sync

# Test installation
uv run python examples/test_installation.py
```

## Features

- **MuJoCo Integration**: Native Apple Silicon support with MuJoCo 3.1+
- **dm_control Wrapper**: Clean environment interface for RL training
- **Extensible Architecture**: Easy to add custom hand models and tasks
- **Training Examples**: Simple RL training loop demonstrations
- **Visualization**: Built-in rendering and video recording

## Project Structure

```
my_mujoco/
├── src/my_mujoco/       # Main package
├── examples/            # Example scripts and demos
├── models/              # MuJoCo XML models (add your own)
├── assets/              # Additional resources
└── pyproject.toml       # Dependencies and configuration
```

## Usage

### Running Examples

```bash
# Test dm_control installation
uv run python examples/test_installation.py

# Run hand-object interaction demo (requires model)
uv run python examples/hand_interaction.py

# Train a simple policy (requires model)
uv run python examples/train_simple.py

# Comprehensive visualization demo (no dependencies required!)
python3 examples/demo_with_visualization.py
```

The visualization demo generates 5 detailed plots showing:
- Joint trajectory tracking
- Performance metrics (error & reward curves)
- Control torques
- Phase space analysis
- Statistical summary

Results saved to `demo_output/` directory.

### Creating Custom Tasks

1. Create a MuJoCo XML model in `models/`
2. Subclass `HandObjectEnv` to define your task
3. Implement reward and termination conditions
4. Add training script in `examples/`

See `CLAUDE.md` for detailed architecture and development guidelines.

## License

MIT License
