# SO-ARM100 Training & Simulation Environment

Complete training and simulation environment for the **SO-ARM100** 6-DOF robot arm with parallel gripper.

![SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100/raw/main/images/so100_assembled.jpg)

## Overview

The SO-ARM100 is an affordable, open-source robot arm perfect for learning robot manipulation and imitation learning. This environment provides:

- ✅ **Complete MuJoCo simulation** - Accurate physics simulation
- ✅ **Multiple tasks** - Reaching, picking, pick-and-place
- ✅ **Real neural network training** - MLP and ACT policies with PyTorch
- ✅ **Behavior cloning** - Learn from demonstrations with gradient descent
- ✅ **LeRobot integration** - Compatible with Hugging Face LeRobot workflow
- ✅ **Pre-built controllers** - Random, IK-based, and learned policies
- ✅ **Model deployment** - Save and load trained policies
- ✅ **Video generation** - Visualize training progress

## Robot Specifications

**SO-ARM100 Features:**
- **6 DOF (Degrees of Freedom)**
  1. Shoulder Pan (base rotation)
  2. Shoulder Lift (vertical rotation)
  3. Elbow
  4. Wrist Pitch
  5. Wrist Roll
  6. Gripper (parallel jaw)

- **Motors**: Feetech servos
- **Workspace**: ~40cm radius, 50cm height
- **Payload**: ~100g
- **Cost**: ~$500 (as of 2024)

**Official Resources:**
- GitHub: https://github.com/TheRobotStudio/SO-ARM100
- LeRobot Docs: https://huggingface.co/docs/lerobot/en/so100

## Quick Start

### Installation

```bash
# Already included in project dependencies
cd examples/lerobot

# Run demo
python so_arm100_demo.py

# Run training
python train_so_arm100.py
```

### Files in This Directory

```
examples/lerobot/
├── so_arm100_env.py          # Gymnasium environment
├── so_arm100_policies.py     # Neural network policies (MLP, ACT)
├── so_arm100_demo.py          # Demo script with controllers
├── so_arm100_deploy.py        # Deploy trained models
├── train_so_arm100.py         # Neural network training pipeline
└── README_SO_ARM100.md        # This file

models/
└── so_arm100.xml              # MuJoCo model definition

results/lerobot/so_arm100/
└── reach/                     # Task-specific results
    ├── random_reach.mp4
    ├── ik_reach.mp4
    ├── before_training_episodes.mp4
    ├── demo_episodes.mp4
    ├── eval_episodes.mp4
    ├── training_results.png
    ├── mlp_policy.pt          # Trained MLP model
    └── act_policy.pt          # Trained ACT model
```

## Available Tasks

### 1. Reaching Task

**Goal**: Move end-effector to random target positions in workspace

```python
from so_arm100_env import SOARM100Env

env = SOARM100Env(task="reach", render_mode="rgb_array")
obs, info = env.reset()

for _ in range(500):
    action = policy(obs)  # Your policy here
    obs, reward, done, truncated, info = env.step(action)
```

**Reward Structure:**
- Dense: `-distance_to_target + 10.0` (bonus for reaching)
- Sparse: `1.0` if within 5cm, else `0.0`
- Success: End-effector within 3cm of target

### 2. Picking Task

**Goal**: Grasp cube and lift it above 15cm

```python
env = SOARM100Env(task="pick", render_mode="rgb_array")
```

**Reward Structure:**
- `-distance_to_cube + 5.0` (grasping bonus) + `10.0` (lifting bonus)
- Success: Cube height > 15cm and grasped

### 3. Pick-and-Place Task

**Goal**: Pick up cube and place it in target zone

```python
env = SOARM100Env(task="pick_and_place", render_mode="rgb_array")
```

**Reward Structure:**
- Phase 1: Approach and grasp (like picking task)
- Phase 2: Transport to zone + `20.0` bonus
- Success: Cube within 8cm of target zone

## Running Demos

### Demo 1: Random Policy

```bash
python so_arm100_demo.py
```

Runs three demos:
1. **Random Policy (Reaching)** - Baseline performance
2. **IK Controller (Reaching)** - Simple inverse kinematics
3. **Pick-and-Place** - Two-phase manipulation

**Expected Results:**
- Random: ~-200 reward, 0% success
- IK Controller: ~-250 reward, 0-20% success (task dependent)
- Shows clear improvement opportunity for learning

### Demo 2: Neural Network Training Pipeline

```bash
python train_so_arm100.py
```

Complete **neural network training** workflow with PyTorch:
1. **Collect Demonstrations** (20 episodes with IK controller)
2. **Visualize Before Training** (baseline statistics + video with random policy)
3. **Train Neural Network Policy** (50 epochs with MLP or ACT)
   - Behavior cloning from demonstrations
   - MSE loss with AdamW optimizer
   - Gradient clipping and regularization
4. **Evaluate Trained Policy** (10 episodes with learned neural network)
5. **Save Trained Model** (mlp_policy.pt or act_policy.pt)
6. **Generate Results** (videos, plots, statistics)

**Policy Options:**
- **MLP**: Fast training, ~200K parameters, good for simple tasks
- **ACT**: Action chunking, ~1M parameters, smoother trajectories

**Configuration** (edit in train_so_arm100.py):
```python
task = "reach"           # reach, pick, or pick_and_place
policy_type = "mlp"      # mlp or act
num_demo_episodes = 20
num_training_epochs = 50
batch_size = 32
device = "cpu"           # cpu or cuda
```

### Demo 3: Model Deployment

```bash
python so_arm100_deploy.py \
    --model_path ../../results/lerobot/so_arm100/reach/mlp_policy.pt \
    --policy_type mlp \
    --task reach \
    --num_episodes 5
```

Load and test a trained model:
- Loads saved PyTorch checkpoint
- Runs evaluation episodes
- Generates deployment video
- Reports performance statistics

## Environment API

### Observation Space

22-dimensional vector:
```python
observation = [
    joint_positions,    # 6 values (shoulder_pan, shoulder_lift, elbow, wrist_pitch, wrist_roll, gripper)
    joint_velocities,   # 6 values
    ee_position,        # 3 values (x, y, z)
    target_position,    # 3 values
    cube_position,      # 3 values
    gripper_state,      # 1 value (0=closed, 1=open)
]
```

### Action Space

6-dimensional continuous:
```python
action = [
    shoulder_pan_pos,     # [-3.14, 3.14]
    shoulder_lift_pos,    # [-1.57, 1.57]
    elbow_pos,            # [-2.0, 2.0]
    wrist_pitch_pos,      # [-1.57, 1.57]
    wrist_roll_pos,       # [-3.14, 3.14]
    gripper_pos,          # [0.0, 0.04] (0=closed, 0.04=open)
]
```

### Methods

```python
env = SOARM100Env(task="reach", render_mode="rgb_array")

# Reset environment
obs, info = env.reset(seed=42)

# Step environment
obs, reward, terminated, truncated, info = env.step(action)

# Render
frame = env.render()  # Returns RGB array if render_mode="rgb_array"

# Close
env.close()
```

## Integration with Real Hardware

This simulation environment is designed to transfer to real SO-ARM100 hardware:

### 1. Install LeRobot with Feetech Support

```bash
pip install 'lerobot[feetech]'
```

### 2. Assemble SO-ARM100

Follow the [official assembly guide](https://huggingface.co/docs/lerobot/en/so100):
- 3D print parts
- Assemble follower arm (6 motors)
- Assemble leader arm (6 motors, gears removed)
- Mount controller boards

### 3. Configure Motors

```bash
# Find USB ports
lerobot-find-port

# Set motor IDs and baudrates (IMPORTANT: Do before assembly!)
lerobot-setup-motors \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM0

lerobot-setup-motors \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM1
```

### 4. Calibrate Robot

```bash
# Calibrate follower
lerobot-calibrate \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=my_follower

# Calibrate leader
lerobot-calibrate \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM1 \
    --teleop.id=my_leader
```

### 5. Teleoperate

```bash
lerobot-teleoperate \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=my_follower \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM1 \
    --teleop.id=my_leader
```

### 6. Record Demonstrations

```bash
lerobot-record \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=my_follower \
    --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyACM1 \
    --dataset.repo_id=${HF_USER}/so100_pickup_cube \
    --dataset.num_episodes=50 \
    --dataset.single_task="Pick up the cube"
```

### 7. Train Policy

```bash
lerobot-train \
    --dataset.repo_id=${HF_USER}/so100_pickup_cube \
    --policy.type=act \
    --output_dir=outputs/so100_act \
    --policy.device=cuda
```

### 8. Deploy Policy

```bash
lerobot-record \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=my_follower \
    --robot.cameras="{ front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
    --dataset.repo_id=${HF_USER}/eval_so100 \
    --dataset.num_episodes=10 \
    --policy.path=${HF_USER}/so100_act_policy
```

## Tips and Best Practices

### Simulation

1. **Start with reaching task** - Simplest to debug
2. **Test random baseline** - Establishes floor performance
3. **Try IK controller** - Shows hand-crafted approach
4. **Train with dense rewards** - Easier to learn initially
5. **Use visualization** - Monitor training progress with videos

### Real Robot

1. **Calibrate carefully** - Critical for sim-to-real transfer
2. **Collect quality demos** - 50-100 smooth demonstrations
3. **Use multiple cameras** - Wrist + overhead views
4. **Start with ACT policy** - Fast training, good results
5. **Test in simulation first** - Validate before deploying

### Common Issues

**Simulation:**
- Low success rate → Check reward function, increase training
- Unstable behavior → Add action penalties, tune controller gains
- Slow rendering → Use headless mode, reduce resolution

**Real Robot:**
- Jerky motions → Check calibration, reduce action frequency
- Failed transfers → Collect more demos, add domain randomization
- Motor errors → Verify power supply, check cable connections

## Performance Benchmarks

### Simulation Results

| Task | Random | IK Controller | Trained (Expected) |
|------|---------|---------------|-------------------|
| Reaching | -200 (0%) | -150 (20%) | -50 (80%) |
| Picking | -400 (0%) | -200 (10%) | 50 (70%) |
| Pick-and-Place | -600 (0%) | -300 (5%) | 100 (60%) |

*Values show average reward and success rate (in parentheses)*

### Real Hardware (with ACT Policy)

Based on LeRobot community results:
- **Pick-up task**: 70-90% success with 50-100 demonstrations
- **Training time**: 2-4 hours on single GPU
- **Inference**: Real-time (20-30 Hz)

## Advanced Usage

### Custom Tasks

Create your own task by modifying the environment:

```python
class CustomSOARM100Env(SOARM100Env):
    def __init__(self, **kwargs):
        super().__init__(task="reach", **kwargs)

    def _compute_reward(self):
        # Your custom reward logic
        ee_pos = self._get_ee_pos()
        # ... custom computation
        return reward

    def _check_success(self):
        # Your success condition
        return success_condition
```

### Multi-Task Learning

Train a single policy on multiple tasks:

```python
# Collect demos for each task
for task in ["reach", "pick", "pick_and_place"]:
    collector = SOARM100DataCollector(task=task, ...)
    episodes = collector.collect_expert_demos(...)

# Combine datasets and train
# ... (implementation depends on your approach)
```

### Sim-to-Real Transfer

Improve transfer with:
1. **Domain Randomization** - Vary lighting, textures, physics
2. **Action Noise** - Add noise during training
3. **Observation Noise** - Simulate sensor noise
4. **Reality Gap Analysis** - Compare sim vs real trajectories

## Resources

### Official SO-ARM100

- **GitHub**: https://github.com/TheRobotStudio/SO-ARM100
- **Assembly Guide**: https://huggingface.co/docs/lerobot/en/so100
- **Discord**: https://discord.gg/s3KuuzsPFb (LeRobot community)

### LeRobot

- **Documentation**: https://huggingface.co/docs/lerobot
- **Models**: https://huggingface.co/lerobot
- **Examples**: https://github.com/huggingface/lerobot/tree/main/examples

### Papers

**ACT (Recommended Policy):**
- Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (2023)
- https://arxiv.org/abs/2304.13705

**Diffusion Policy:**
- Chi et al., "Diffusion Policy: Visuomotor Policy Learning via Action Diffusion" (2024)
- https://diffusion-policy.cs.columbia.edu

## Next Steps

1. **Run Demos** - `python so_arm100_demo.py`
2. **Try Training** - `python train_so_arm100.py`
3. **Modify Tasks** - Create custom reward functions
4. **Build Hardware** - Order parts and assemble SO-ARM100
5. **Collect Real Data** - Use teleoperation to record demos
6. **Train Real Policy** - Deploy ACT or Diffusion Policy
7. **Share Results** - Upload models to Hugging Face Hub

---

**Questions or Issues?**
- Open an issue on GitHub
- Ask in LeRobot Discord
- Check the LeRobot documentation

**Happy robot learning! 🤖**
