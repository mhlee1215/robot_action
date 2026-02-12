# Available LeRobot Policies

This document lists all available policies in LeRobot and their use cases.

## Policy Overview

LeRobot provides several state-of-the-art robot learning policies. Each has different strengths and is suited for different tasks.

### 1. ACT (Action Chunking Transformer) ⭐ **RECOMMENDED for SO-ARM100**

**Path**: `lerobot.policies.act`
**Config**: `ACTConfig`
**Use case**: Imitation learning with smooth, multi-step action sequences

**Features**:
- Action chunking for temporal consistency
- Transformer-based architecture
- Excellent for manipulation tasks
- Fast training (2-4 hours on GPU)
- **Best for SO-ARM100**: Proven to work well with 6-DOF arms

**When to use**:
- You have 50-100+ demonstrations
- Task requires smooth, coordinated motions
- You want fast training and good results

**Configuration**:
```python
from lerobot.policies import ACTConfig
from lerobot.policies.factory import make_policy

config = ACTConfig(
    input_shapes={
        "observation.state": [22],  # SO-ARM100 state dim
        "action": [6],              # SO-ARM100 action dim
    },
    output_shapes={
        "action": [6],
    },
    chunk_size=10,           # Number of actions to predict
    n_action_steps=10,       # Actions to execute before next prediction
    dim_model=256,           # Transformer hidden size
    n_heads=8,               # Attention heads
    n_encoder_layers=4,      # Transformer encoder layers
    n_decoder_layers=1,      # Transformer decoder layers
)

policy = make_policy(config)
```

### 2. Diffusion Policy

**Path**: `lerobot.policies.diffusion`
**Config**: `DiffusionConfig`
**Use case**: High-quality action generation via diffusion

**Features**:
- State-of-the-art quality
- Smoother actions than ACT
- Slower training and inference
- Requires more compute

**When to use**:
- You need the highest quality results
- You have GPU resources
- Training time is not a constraint

### 3. VQ-BeT (Vector Quantized Behavior Transformer)

**Path**: `lerobot.policies.vqbet`
**Config**: `VQBeTConfig`
**Use case**: Efficient discrete action representation

**Features**:
- Discretizes action space with VQ-VAE
- Good for multi-modal action distributions
- Memory efficient

**When to use**:
- You have limited GPU memory
- Actions have multi-modal distributions
- You want compact representations

### 4. TD-MPC (Temporal Difference Model Predictive Control)

**Path**: `lerobot.policies.tdmpc`
**Config**: `TDMPCConfig`
**Use case**: Model-based RL with planning

**Features**:
- Model-based reinforcement learning
- Learns environment dynamics
- Can do online RL (no demonstrations needed)

**When to use**:
- You want to do RL, not imitation learning
- You can interact with the environment online
- You need sample-efficient learning

### 5. SAC (Soft Actor-Critic)

**Path**: `lerobot.policies.sac`
**Config**: `SACConfig`
**Use case**: Off-policy RL

**Features**:
- Off-policy RL algorithm
- No demonstrations needed
- Learns from trial and error

**When to use**:
- You want pure RL (no demonstrations)
- You have a reward function
- You can run many episodes

### 6. PI0 (Policy Improvement Zero)

**Path**: `lerobot.policies.pi0`
**Config**: `PI0Config`
**Use case**: Vision-based policies with transformers

**Features**:
- Designed for vision + proprioception
- Transformer-based
- Good for complex visual tasks

**When to use**:
- You have camera observations
- Task requires visual understanding

### 7. PI0.5 (Policy Improvement 0.5)

**Path**: `lerobot.policies.pi05`
**Config**: `PI05Config`
**Use case**: Improved version of PI0

**Features**:
- Enhanced PI0 architecture
- Better performance
- Still vision-focused

### 8. Groot

**Path**: `lerobot.policies.groot`
**Config**: `GrootConfig`
**Use case**: Large-scale generalist policies

**Features**:
- Multi-task learning
- Large transformer models
- Requires significant compute

### 9. SmolVLA (Small Vision-Language-Action)

**Path**: `lerobot.policies.smolvla`
**Config**: `SmolVLAConfig`
**Use case**: Language-conditioned vision policies

**Features**:
- Combines vision, language, and actions
- Natural language task conditioning
- Smaller than full VLA models

### 10. XVLA (Cross-embodiment VLA)

**Path**: `lerobot.policies.xvla`
**Config**: `XVLAConfig`
**Use case**: Multi-robot vision-language policies

**Features**:
- Works across different robot types
- Language conditioning
- Vision-based

### 11. WallX

**Path**: `lerobot.policies.wall_x`
**Config**: `WallXConfig`
**Use case**: Specialized wall manipulation

**Features**:
- Domain-specific for wall tasks
- Optimized architecture

### 12. SARM (Scalable Adaptive Robot Manipulation)

**Path**: `lerobot.policies.sarm`
**Config**: `SARMConfig`
**Use case**: Scalable manipulation policies

## Recommended Policy for SO-ARM100

### For Pure State-Based Learning (No Vision)

**ACT (Action Chunking Transformer)** - Best choice

```python
from lerobot.policies import ACTConfig
from lerobot.policies.factory import make_policy

config = ACTConfig(
    input_shapes={
        "observation.state": [22],  # SO-ARM100 state
        "action": [6],              # 6-DOF + gripper
    },
    output_shapes={
        "action": [6],
    },
    chunk_size=10,
    n_action_steps=10,
)

policy = make_policy(config)
```

### For Vision-Based Learning (With Cameras)

**Diffusion Policy** or **PI0**

```python
from lerobot.policies import DiffusionConfig
from lerobot.policies.factory import make_policy

config = DiffusionConfig(
    input_shapes={
        "observation.state": [22],
        "observation.images.front": [3, 480, 640],  # Camera image
        "action": [6],
    },
    output_shapes={
        "action": [6],
    },
)

policy = make_policy(config)
```

### For Reinforcement Learning (No Demonstrations)

**TD-MPC** or **SAC**

```python
from lerobot.policies import TDMPCConfig
from lerobot.policies.factory import make_policy

config = TDMPCConfig(
    input_shapes={
        "observation.state": [22],
        "action": [6],
    },
    output_shapes={
        "action": [6],
    },
)

policy = make_policy(config)
```

## Training Workflow

### 1. Behavior Cloning (Imitation Learning)

For tasks where you have demonstrations:

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies import ACTConfig
from lerobot.policies.factory import make_policy
import torch

# Load dataset
dataset = LeRobotDataset("local/so_arm100_reach_demos")

# Create policy
policy = make_policy(ACTConfig(...))

# Create optimizer
optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-4)

# Training loop
for epoch in range(num_epochs):
    for batch in dataloader:
        # Forward pass
        output = policy(batch)

        # Compute loss
        loss = torch.nn.functional.mse_loss(
            output["action"],
            batch["action"]
        )

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
```

### 2. Reinforcement Learning

For tasks where you learn from scratch:

```python
from lerobot.policies import SACConfig
from lerobot.policies.factory import make_policy

# Create policy
policy = make_policy(SACConfig(...))

# RL training loop
for episode in range(num_episodes):
    obs = env.reset()

    while not done:
        # Select action
        action = policy.select_action(obs)

        # Step environment
        next_obs, reward, done, info = env.step(action)

        # Store transition
        policy.add_transition(obs, action, reward, next_obs, done)

        # Update policy
        if len(policy.replay_buffer) > batch_size:
            policy.update()

        obs = next_obs
```

## Summary Table

| Policy | Type | Best For | Training Speed | Quality | Compute |
|--------|------|----------|----------------|---------|---------|
| **ACT** | Imitation | Manipulation | Fast | High | Low-Med |
| Diffusion | Imitation | High quality | Slow | Highest | High |
| VQ-BeT | Imitation | Multi-modal | Med | Med-High | Low-Med |
| TD-MPC | RL | Model-based | Med | Med-High | Med |
| SAC | RL | Off-policy | Fast | Med | Low |
| PI0/PI0.5 | Imitation | Vision+State | Med | High | Med-High |
| Groot | Multi-task | Generalist | Very slow | High | Very high |
| SmolVLA | Imitation | Lang+Vision | Slow | High | High |

**For SO-ARM100 simulation (state-only)**: Use **ACT** ✅
**For SO-ARM100 with cameras**: Use **Diffusion** or **PI0**
**For SO-ARM100 RL**: Use **TD-MPC** or **SAC**
