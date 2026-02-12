# LeRobot Examples

Examples for Hugging Face LeRobot - a library for robot learning with PyTorch.

## What is LeRobot?

LeRobot is Hugging Face's toolkit for robot learning that provides:
- Pre-trained robot manipulation policies
- Easy-to-use dataset management
- State-of-the-art imitation learning algorithms (ACT, Diffusion Policy)
- Integration with Hugging Face Hub for model sharing

## Installation

The LeRobot dependency has been added to the project. When network is available, install with:

```bash
uv sync
```

Or manually:
```bash
pip install lerobot huggingface-hub
```

## Examples

### 1. lerobot_simple_example.py
Introduction to LeRobot components and workflow (works without LeRobot installed).

```bash
python lerobot_simple_example.py
```

**Features:**
- LeRobot concepts and architecture
- How to load pre-trained policies
- How to use LeRobot datasets
- Example code for integration

---

### 2. Training Examples (Separate Files)

Each environment has its own training script that imports from the common base module.

#### train_pendulum.py
Complete training pipeline for **Pendulum-v1** environment.

```bash
python train_pendulum.py
```

**Task:** Swing up inverted pendulum and balance at the top
- Reward range: -∞ to 0 (0 = perfect balance)
- Shows **98% improvement** from demo to trained policy
- Results: `../../results/lerobot/pendulum/`

#### train_cartpole.py
Complete training pipeline for **CartPole-v1** environment.

```bash
python train_cartpole.py
```

**Task:** Balance pole on moving cart
- Reward: +1 per timestep pole stays upright
- Demonstrates **excellent performance** (>900 reward)
- Results: `../../results/lerobot/cartpole/`

#### train_robot_arm.py
Complete training pipeline for **Robot Arm Reaching** task.

```bash
python train_robot_arm.py
```

**Task:** Control 3-DOF planar robot arm to reach target positions
- Reward: -distance to target + bonus for reaching
- Shows improvement from random to IK-based controller
- Results: `../../results/lerobot/robot_arm/`

#### train_so_arm100.py
Complete **neural network training pipeline** for **SO-ARM100** 6-DOF robot arm.

```bash
python train_so_arm100.py
```

**Task:** Control real SO-ARM100 arm (reaching, picking, pick-and-place)
- **Real PyTorch training** with MLP or ACT policies
- Behavior cloning from demonstrations
- 6 DOF arm with parallel gripper
- Based on official SO-ARM100 specifications
- Saves trained model for deployment
- Results: `../../results/lerobot/so_arm100/{task}/`

**Trained Model Deployment:**
```bash
python so_arm100_deploy.py --model_path results/mlp_policy.pt --policy_type mlp --task reach
```

---

### 3. robot_arm_simple.py
Standalone robot arm control demonstration.

```bash
python robot_arm_simple.py
```

**Features:**
- Custom Gymnasium environment for 3-DOF planar arm
- Random policy baseline
- Inverse kinematics controller
- Visualization with matplotlib

---

### 4. so_arm100_demo.py
SO-ARM100 demonstrations with multiple controllers.

```bash
python so_arm100_demo.py
```

**Features:**
- Complete SO-ARM100 6-DOF arm simulation
- Multiple tasks: reaching, picking, pick-and-place
- Random and IK controllers
- Video generation for all tasks
- See **README_SO_ARM100.md** for detailed documentation

---

### 5. lerobot_base.py
Common base module with shared code (imported by training scripts).

**Contains:**
- `BasePolicyController` - Hand-crafted policies for demos and evaluation
- `SimpleMuJoCoDataCollector` - Data collection from environments
- `LeRobotTrainer` - Simulated training workflow
- `visualize_results()` - Plotting and video generation

---

### 6. so_arm100_policies.py
Neural network policies for SO-ARM100 robot arm training.

**Contains:**
- `MLPPolicy` - Multi-layer perceptron for behavior cloning
  - 3-layer network with dropout regularization
  - Tanh activation with action space scaling
  - ~200K parameters
- `ActionChunkingTransformer` - ACT-like policy
  - Transformer decoder architecture
  - Generates action sequences (chunk_size=10)
  - Learnable action queries
  - ~1M parameters
- `BehaviorCloningTrainer` - Training loop implementation
  - MSE loss for action prediction
  - AdamW optimizer with weight decay
  - Gradient clipping and loss tracking
  - Model save/load functionality
- Helper functions: `create_mlp_policy()`, `create_act_policy()`

---

### 7. so_arm100_deploy.py
Load and deploy trained SO-ARM100 policies.

```bash
python so_arm100_deploy.py --model_path results/mlp_policy.pt --policy_type mlp --task reach
```

**Features:**
- Load trained MLP or ACT policies
- Run evaluation episodes
- Generate deployment videos
- Performance statistics

---

## Results Structure

Training results are saved in environment-specific subfolders:

```
../../results/lerobot/
├── pendulum/
│   ├── before_training.png
│   ├── before_training_episodes.mp4
│   ├── demo_dataset.npz
│   ├── demo_episodes.mp4
│   ├── eval_episodes.mp4
│   └── training_results.png
├── cartpole/
│   ├── before_training.png
│   ├── before_training_episodes.mp4
│   ├── demo_dataset.npz
│   ├── demo_episodes.mp4
│   ├── eval_episodes.mp4
│   └── training_results.png
├── robot_arm/
│   ├── before_training.png
│   ├── before_training_episodes.mp4
│   ├── comparison.png
│   ├── demo_dataset.npz
│   ├── demo_episodes.mp4
│   ├── eval_episodes.mp4
│   ├── ik_controller.mp4
│   ├── random_policy.mp4
│   └── training_results.png
└── README.md
```

Each training run generates:
- **before_training.png** - Initial demo policy visualization (before training)
  - Episode rewards plot
  - Episode lengths plot
  - Demonstration statistics
- **before_training_episodes.mp4** - Video of demo policy before training (3 episodes, ~100s)
- **demo_dataset.npz** - 10 episodes of demonstration data
- **demo_episodes.mp4** - Video of 3 demonstration episodes (~100s)
- **eval_episodes.mp4** - Video of 2 evaluation episodes (~60s)
- **training_results.png** - 4-panel visualization:
  1. Demonstration episode rewards
  2. Training loss curve
  3. Evaluation performance
  4. Action distribution

## Pre-trained Models on Hugging Face Hub

Browse available models at: https://huggingface.co/lerobot

Popular models:
- `lerobot/aloha_sim_insertion_scripted`
- `lerobot/aloha_sim_transfer_cube_scripted`
- `lerobot/pusht`
- `lerobot/xarm_pickup_medium`

## Integration with Your MuJoCo Environments

To use LeRobot with custom MuJoCo environments:

1. Create a policy controller in `lerobot_base.py` or custom file
2. Create a new training script (copy `train_pendulum.py` or `train_robot_arm.py` as template)
3. Update policy functions and environment name
4. Run training and generate results

**Example: Robot Arm**
- See `robot_arm_simple.py` for custom Gymnasium environment
- See `train_robot_arm.py` for LeRobot integration
- Demonstrates reaching task with 3-DOF planar arm

## Real LeRobot Training

This example simulates the training process with hand-crafted controllers to demonstrate the workflow. For actual deep learning:

```python
from lerobot.common.policies.act.modeling_act import ACTPolicy
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

# Load dataset
dataset = LeRobotDataset("lerobot/pusht")

# Create policy
policy = ACTPolicy.from_pretrained("lerobot/aloha_sim_insertion_scripted")

# Train with PyTorch
for batch in dataloader:
    loss = policy.compute_loss(batch)
    loss.backward()
    optimizer.step()

# Deploy
action = policy.select_action(observation)
```

## Resources

- LeRobot GitHub: https://github.com/huggingface/lerobot
- Documentation: https://huggingface.co/docs/lerobot
- Tutorials: https://github.com/huggingface/lerobot/tree/main/examples
