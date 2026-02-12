# Examples

This directory contains organized examples for different libraries and use cases.

## Directory Structure

- **mujoco/** - MuJoCo physics simulation and motion imitation examples
- **rl_basics/** - Basic reinforcement learning examples (DQN, PPO)
- **spinningup/** - OpenAI Spinning Up RL algorithm implementations
- **lerobot/** - Hugging Face LeRobot examples for robot learning

## Quick Start

Navigate to the specific folder for the library you want to explore. Each folder contains a README with detailed instructions.

### MuJoCo Examples
```bash
cd mujoco
python test_installation.py
```

### RL Basics
```bash
cd rl_basics
python demo_cartpole.py
```

### Spinning Up
```bash
cd spinningup
python spinningup_ppo_simple.py
```

### LeRobot
```bash
cd lerobot
python lerobot_simple_example.py  # Introduction
python train_pendulum.py           # Pendulum training
python train_cartpole.py           # CartPole training
python train_robot_arm.py          # Robot arm reaching
python robot_arm_simple.py         # Robot arm demo
```

## Requirements

Make sure dependencies are installed:
```bash
uv sync
source .venv/bin/activate
```

## Results

Training results, plots, and saved models are stored in the `../results/` directory.
