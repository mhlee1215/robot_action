# LeRobot Comprehensive Guide

**State-of-the-art machine learning for real-world robotics**

This comprehensive guide compiles information from the official LeRobot documentation to help you get started with robot learning using LeRobot.

🤗 LeRobot aims to provide models, datasets, and tools for real-world robotics in PyTorch. The goal is to lower the barrier for entry to robotics so that everyone can contribute and benefit from sharing datasets and pretrained models.

---

## Table of Contents

1. [Introduction](#introduction)
2. [Installation](#installation)
3. [Core Concepts](#core-concepts)
4. [Available Policies](#available-policies)
5. [Supported Robots](#supported-robots)
6. [Environments](#environments)
7. [Training Workflow](#training-workflow)
8. [Data Collection](#data-collection)
9. [Evaluation](#evaluation)
10. [Quick Start Examples](#quick-start-examples)

---

## Introduction

LeRobot is Hugging Face's toolkit for robot learning that provides:
- **Pre-trained models**: State-of-the-art robot manipulation policies
- **Datasets**: Human-collected demonstrations for various tasks
- **Simulated environments**: Ready-to-use simulation environments
- **Hardware integration**: Support for real robot platforms
- **Community**: Share and discover models on Hugging Face Hub

### Key Features

✅ **Imitation Learning**: Learn from demonstrations (ACT, Diffusion Policy, etc.)
✅ **Reinforcement Learning**: Learn through interaction (TDMPC, etc.)
✅ **Real Robot Support**: Works with physical robots (Koch, SO-100, ALOHA, etc.)
✅ **Simulation**: Train in simulation before deploying to real robots
✅ **Hugging Face Integration**: Share models and datasets easily

**Join the community**: [Discord](https://discord.gg/s3KuuzsPFb)

---

## Installation

### Option 1: Using uv (Recommended for this project)

This project uses `uv` for fast Python package management. LeRobot has been added to the dependencies.

```bash
# Already in pyproject.toml
uv sync
```

If you need additional features:

```bash
# Install with specific environments
uv pip install 'lerobot[pusht]'        # PushT environment
uv pip install 'lerobot[aloha]'        # ALOHA environment
uv pip install 'lerobot[all]'          # All features
```

### Option 2: Using conda (Official Method)

If you prefer the official installation method:

```bash
# Install miniforge
wget "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-$(uname)-$(uname -m).sh"
bash Miniforge3-$(uname)-$(uname -m).sh

# Create environment
conda create -y -n lerobot python=3.10
conda activate lerobot

# Install ffmpeg
conda install ffmpeg -c conda-forge

# Install LeRobot
pip install lerobot
```

### Option 3: From Source (For Contributors)

```bash
git clone https://github.com/huggingface/lerobot.git
cd lerobot
pip install -e .
```

### Troubleshooting

If you encounter build errors, install additional dependencies:

**Linux:**
```bash
sudo apt-get install cmake build-essential python3-dev pkg-config \
    libavformat-dev libavcodec-dev libavdevice-dev libavutil-dev \
    libswscale-dev libswresample-dev libavfilter-dev
```

**macOS/Other**: See [Compiling PyAV](https://pyav.org/docs/develop/overview/installation.html#bring-your-own-ffmpeg)

### Optional Dependencies

LeRobot provides extras for specific functionalities:

```bash
# Simulations
pip install 'lerobot[aloha]'          # ALOHA simulation (gym-aloha)
pip install 'lerobot[pusht]'          # PushT simulation (gym-pusht)

# Motor Control
pip install 'lerobot[feetech]'        # Feetech SDK (SO-100/101, Moss)
pip install 'lerobot[dynamixel]'      # Dynamixel SDK (Koch v1.1)

# Experiment Tracking
wandb login                            # Weights & Biases
```

---

## Core Concepts

### 1. Datasets

LeRobot uses the `LeRobotDataset` format for storing robot demonstrations:

```python
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

# Load dataset from Hugging Face Hub
dataset = LeRobotDataset("lerobot/pusht")

print(f"Number of episodes: {dataset.num_episodes}")
print(f"Total steps: {len(dataset)}")

# Access a sample
sample = dataset[0]
print(f"Observation keys: {sample['observation'].keys()}")
print(f"Action shape: {sample['action'].shape}")
```

**Dataset Structure:**
- **Observations**: Robot state, images, proprioceptive data
- **Actions**: Robot commands (joint positions, velocities, etc.)
- **Rewards**: Optional reward signals
- **Episodes**: Grouped sequences of states and actions

### 2. Policies

Policies are neural networks that map observations to actions:

```python
from lerobot.common.policies.act.modeling_act import ACTPolicy

# Load pre-trained policy
policy = ACTPolicy.from_pretrained("lerobot/aloha_sim_insertion_scripted")

# Use for inference
observation = env.reset()[0]
action = policy.select_action(observation)
```

### 3. Environments

LeRobot supports various simulation environments:

- **gym-aloha**: Dual-arm manipulation tasks
- **gym-pusht**: 2D pushing task (great for testing)
- **Custom environments**: Via EnvHub (load from Hugging Face Hub)

```python
from lerobot.envs.factory import make_env

# Load environment
env = make_env("lerobot/pusht")
env = make_env("lerobot/aloha_sim_insertion_scripted")

# Or load custom environment from Hub
env = make_env("username/my-custom-env", trust_remote_code=True)
```

### 4. Teleoperation

Collect demonstrations using teleoperation devices:
- Leader-follower robot arms
- Keyboards
- Game controllers
- Phone teleoperation (experimental)

---

## Available Policies

### 1. ACT (Action Chunking with Transformers) ⭐ RECOMMENDED

**Best for beginners** - Fast, lightweight, and efficient.

**Overview:**
- Paper: [Learning Fine-Grained Bimanual Manipulation](https://arxiv.org/abs/2304.13705)
- Parameters: ~80M
- Training time: Few hours on single GPU
- Data requirement: Often succeeds with just 50 demonstrations

**Architecture:**
- Vision backbone: ResNet-18 for multiple camera views
- Transformer encoder: Synthesizes camera features, joint positions, latent variable
- Transformer decoder: Generates action sequences via cross-attention

**Training:**
```bash
lerobot-train \
  --dataset.repo_id=${HF_USER}/your_dataset \
  --policy.type=act \
  --output_dir=outputs/train/act_your_dataset \
  --policy.device=cuda \
  --wandb.enable=true \
  --policy.repo_id=${HF_USER}/act_policy
```

**Why ACT?**
- ✅ Fast training (hours, not days)
- ✅ Lightweight (80M params)
- ✅ Data efficient (50 demos often enough)
- ✅ Great for contact-rich manipulation

### 2. Diffusion Policy

**Best for complex, multi-modal behaviors.**

**Overview:**
- Paper: [Diffusion Policy](https://diffusion-policy.cs.columbia.edu)
- Uses diffusion models to generate action sequences
- Excellent for tasks with multiple solutions
- Handles multi-modality well

**Training:**
```bash
lerobot-train \
  --policy.type=diffusion \
  --dataset.repo_id=${HF_USER}/your_dataset
```

**When to use:**
- Complex manipulation with multiple valid solutions
- Tasks requiring smooth, continuous motions
- When you have sufficient compute resources

### 3. GROOT (GRaph-cOnditioned On-policy Training)

**Vision-language models for robotics.**

**Overview:**
- Integrates vision-language understanding
- Supports natural language task specification
- Can generalize to new instructions

### 4. TDMPC (Temporal Difference Model Predictive Control)

**Reinforcement learning based.**

**Overview:**
- Model-based RL approach
- Plans actions using learned world model
- Good for tasks with clear reward signals

### 5. VQ-BeT (Vector Quantized Behavior Transformer)

**Discrete action modeling.**

**Overview:**
- Uses vector quantization for actions
- Efficient for long-horizon tasks
- Good compression of action space

### 6. Walloss

**Weakly supervised policy learning.**

---

## Supported Robots

LeRobot supports various robot platforms:

### 1. Koch v1.1

Low-cost 5-DOF robot arm with Dynamixel motors.

**Setup:**
```bash
pip install 'lerobot[dynamixel]'
```

**Teleoperate:**
```bash
lerobot-teleoperate \
  --robot.type=koch_follower \
  --robot.port=/dev/ttyUSB0 \
  --robot.id=my_koch_arm \
  --teleop.type=koch_leader \
  --teleop.port=/dev/ttyUSB1 \
  --teleop.id=my_koch_leader
```

### 2. SO-100 / SO-101

Affordable robot arms with Feetech servos.

**Setup:**
```bash
pip install 'lerobot[feetech]'
```

**Teleoperate:**
```bash
lerobot-teleoperate \
  --robot.type=so100_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=my_so100 \
  --teleop.type=so100_leader \
  --teleop.port=/dev/ttyACM1
```

### 3. ALOHA

Dual-arm bimanual manipulation platform.

**Features:**
- Two 6-DOF arms
- Mobile base option
- Contact-rich manipulation

### 4. Moss

Affordable humanoid robot platform.

### 5. Custom Robots

Integrate your own robot by implementing the robot interface.

---

## Environments

### Simulation Environments

#### 1. PushT

2D pushing task - **great for testing and debugging**.

```bash
pip install 'lerobot[pusht]'
```

```python
from lerobot.envs.factory import make_env

env = make_env("lerobot/pusht")
obs = env.reset()
action = env.action_space.sample()
obs, reward, done, info = env.step(action)
```

#### 2. ALOHA Simulation

Dual-arm manipulation tasks:
- Insertion tasks
- Transfer cube
- Bimanual manipulation

```bash
pip install 'lerobot[aloha]'
```

```python
env = make_env("lerobot/aloha_sim_insertion_scripted")
```

### EnvHub: Load Environments from Hugging Face Hub

**What is EnvHub?**

EnvHub allows you to load custom simulation environments directly from Hugging Face Hub with a single line of code.

**Loading an environment:**
```python
from lerobot.envs.factory import make_env

# Load hub environment (requires trust_remote_code=True)
env = make_env("lerobot/cartpole-env", trust_remote_code=True)
```

⚠️ **Security**: Only use `trust_remote_code=True` with repositories you trust.

**Creating your own EnvHub package:**

1. Create `env.py` with `make_env` function:

```python
import gymnasium as gym

def make_env(n_envs: int = 1, use_async_envs: bool = False):
    def _make_single_env():
        return gym.make("CartPole-v1")

    env_cls = gym.vector.AsyncVectorEnv if use_async_envs else gym.vector.SyncVectorEnv
    vec_env = env_cls([_make_single_env for _ in range(n_envs)])

    return vec_env
```

2. Upload to Hugging Face Hub
3. Share with community!

---

## Training Workflow

### Complete Training Pipeline

#### Step 1: Set up Robot

Follow robot-specific setup guides for calibration.

#### Step 2: Collect Demonstrations

**Command-line:**
```bash
lerobot-record \
  --robot.type=so100_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=my_robot \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --teleop.type=so100_leader \
  --teleop.port=/dev/ttyACM1 \
  --dataset.repo_id=${HF_USER}/my_dataset \
  --dataset.num_episodes=50 \
  --dataset.single_task="Pick up cube"
```

**Python API:**
```python
from lerobot.robots.so_follower import SO100FollowerConfig, SO100Follower
from lerobot.teleoperators.so_leader import SO100LeaderConfig, SO100Leader

robot_config = SO100FollowerConfig(
    port="/dev/ttyACM0",
    id="my_robot"
)

teleop_config = SO100LeaderConfig(
    port="/dev/ttyACM1"
)

robot = SO100Follower(robot_config)
teleop_device = SO100Leader(teleop_config)

robot.connect()
teleop_device.connect()

while True:
    observation = robot.get_observation()
    action = teleop_device.get_action()
    robot.send_action(action)
```

#### Step 3: Train Policy

```bash
lerobot-train \
  --dataset.repo_id=${HF_USER}/my_dataset \
  --policy.type=act \
  --output_dir=outputs/train/my_policy \
  --job_name=my_training_run \
  --policy.device=cuda \
  --wandb.enable=true \
  --policy.repo_id=${HF_USER}/my_trained_policy
```

**Training tips:**
- Start with default hyperparameters
- Use batch size 8 for ACT on single GPU
- Expect few hours for 100k steps
- Monitor with Weights & Biases

#### Step 4: Evaluate Policy

```bash
lerobot-record \
  --robot.type=so100_follower \
  --robot.port=/dev/ttyACM0 \
  --robot.id=my_robot \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
  --display_data=true \
  --dataset.repo_id=${HF_USER}/eval_my_policy \
  --dataset.num_episodes=10 \
  --dataset.single_task="Pick up cube" \
  --policy.path=${HF_USER}/my_trained_policy
```

---

## Data Collection

### Teleoperation Workflow

1. **Calibrate robot**: Run calibration procedure for follower arm
2. **Set up cameras**: Configure camera feeds (see cameras guide)
3. **Teleoperate**: Practice with leader arm to get familiar
4. **Record episodes**: Collect 50-100 demonstrations
5. **Upload to Hub**: Share dataset with community

### Best Practices

**Data Quality:**
- ✅ Consistent starting positions
- ✅ Smooth, deliberate motions
- ✅ Complete task demonstrations
- ✅ Varied scenarios (different object positions)

**Data Quantity:**
- Minimum: 50 episodes (ACT often sufficient)
- Good: 100-200 episodes
- Excellent: 500+ episodes

**Recording Tips:**
- Use high-quality cameras (1080p, 30fps)
- Multiple viewpoints (wrist + overhead)
- Good lighting
- Clear workspace

---

## Evaluation

### Metrics

**Success Rate:**
- Most important metric for manipulation
- Track % of successful task completions

**Episode Length:**
- How many steps to complete task
- Shorter = more efficient

**Action Smoothness:**
- Measure action jerk/acceleration
- Smoother = more natural motion

### Visualization

Use `rerun` for real-time visualization:

```bash
lerobot-teleoperate \
  --display_data=true \
  --robot.cameras="..." \
  ...
```

### Evaluation Script

```python
from lerobot.common.policies.act.modeling_act import ACTPolicy
from lerobot.envs.factory import make_env

# Load policy and environment
policy = ACTPolicy.from_pretrained("lerobot/my_trained_policy")
env = make_env("lerobot/pusht")

# Evaluate
num_episodes = 10
success_count = 0

for ep in range(num_episodes):
    obs = env.reset()
    done = False

    while not done:
        action = policy.select_action(obs)
        obs, reward, done, info = env.step(action)

    if info.get('success', False):
        success_count += 1

success_rate = success_count / num_episodes
print(f"Success rate: {success_rate * 100:.1f}%")
```

---

## Quick Start Examples

### Example 1: Train ACT on PushT

```bash
# Install dependencies
pip install 'lerobot[pusht]'

# Train
lerobot-train \
  --dataset.repo_id=lerobot/pusht \
  --policy.type=act \
  --output_dir=outputs/pusht_act \
  --policy.device=cuda

# The policy will be saved and can be loaded later
```

### Example 2: Use Pre-trained Model

```python
from lerobot.common.policies.act.modeling_act import ACTPolicy
from lerobot.envs.factory import make_env

# Load pre-trained model
policy = ACTPolicy.from_pretrained("lerobot/aloha_sim_insertion_scripted")

# Load environment
env = make_env("lerobot/aloha_sim_insertion_scripted")

# Run policy
obs = env.reset()
for _ in range(1000):
    action = policy.select_action(obs)
    obs, reward, done, info = env.step(action)
    if done:
        break

env.close()
```

### Example 3: Record Custom Dataset

```bash
lerobot-record \
  --robot.type=koch_follower \
  --robot.port=/dev/ttyUSB0 \
  --robot.id=my_koch \
  --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 1920, height: 1080, fps: 30}}" \
  --teleop.type=koch_leader \
  --teleop.port=/dev/ttyUSB1 \
  --dataset.repo_id=${HF_USER}/koch_pickup_cube \
  --dataset.num_episodes=100 \
  --dataset.single_task="Pick up the cube and place it in the bin" \
  --display_data=true
```

### Example 4: Integrate Custom Robot (Python)

```python
from lerobot.robots.koch_follower import KochFollowerConfig, KochFollower
from lerobot.common.policies.act.modeling_act import ACTPolicy

# Configure robot
robot_config = KochFollowerConfig(
    port="/dev/ttyUSB0",
    id="my_robot"
)

# Load policy
policy = ACTPolicy.from_pretrained("my_user/my_trained_policy")

# Connect and run
robot = KochFollower(robot_config)
robot.connect()

while True:
    obs = robot.get_observation()
    action = policy.select_action(obs)
    robot.send_action(action)
```

---

## Resources

### Official Links

- **GitHub**: https://github.com/huggingface/lerobot
- **Documentation**: https://huggingface.co/docs/lerobot
- **Model Hub**: https://huggingface.co/lerobot
- **Discord**: https://discord.gg/s3KuuzsPFb

### Papers

**ACT:**
- Zhao et al. "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (2023)
- https://arxiv.org/abs/2304.13705

**Diffusion Policy:**
- Chi et al. "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion" (2024)
- https://diffusion-policy.cs.columbia.edu

### Community

- Join Discord for support and discussions
- Share your robots, datasets, and models on Hugging Face Hub
- Contribute to the open-source project

---

## Integration with This Project

This MuJoCo project has already integrated LeRobot concepts:

### Available Examples

**examples/lerobot/**
- `lerobot_simple_example.py` - Introduction to LeRobot
- `robot_arm_simple.py` - Custom 3-DOF robot arm environment
- `train_robot_arm.py` - LeRobot training workflow for robot arm
- `train_pendulum.py` - Pendulum reaching task
- `train_cartpole.py` - CartPole balancing task
- `lerobot_base.py` - Common base classes and utilities

### Running Examples

```bash
cd examples/lerobot

# Run robot arm demo
python robot_arm_simple.py

# Train robot arm policy
python train_robot_arm.py

# Train pendulum policy
python train_pendulum.py

# Train CartPole policy
python train_cartpole.py
```

### Results

Results are saved in `results/lerobot/`:
- Videos: Before/after training comparisons
- Plots: Training curves, performance metrics
- Datasets: Collected demonstration data

---

## Next Steps

1. **For Beginners:**
   - Start with PushT simulation environment
   - Train ACT policy on existing dataset
   - Evaluate and visualize results

2. **For Robot Owners:**
   - Set up and calibrate your robot
   - Collect 50+ demonstration episodes
   - Train ACT policy
   - Deploy to real robot

3. **For Researchers:**
   - Explore different policy architectures
   - Create custom environments with EnvHub
   - Share datasets and models on Hub
   - Contribute to the project

4. **For Integration:**
   - Adapt examples in `examples/lerobot/` to your needs
   - Create custom environments for your tasks
   - Train policies with your robot data
   - Deploy trained models

---

## Tips and Best Practices

### Training

- **Start simple**: Begin with ACT on a simple task
- **Monitor closely**: Use Weights & Biases for tracking
- **Iterate quickly**: Start with small datasets, scale up
- **Save checkpoints**: Training can take hours, save frequently

### Data Collection

- **Quality > Quantity**: 50 good demos beat 200 poor ones
- **Be consistent**: Same starting positions, similar motions
- **Multiple viewpoints**: Wrist + overhead cameras help
- **Varied scenarios**: Different object positions/orientations

### Deployment

- **Test in simulation first**: Validate before real robot
- **Start slow**: Reduce action magnitudes initially
- **Safety first**: Emergency stop button, workspace boundaries
- **Monitor closely**: Watch first few executions carefully

---

*This guide compiled from official LeRobot documentation (v0.4.0+). For latest updates, see: https://huggingface.co/docs/lerobot*
