# Spinning Up Examples - PyTorch Implementation

This directory contains simplified, educational implementations of Deep RL algorithms based on OpenAI Spinning Up, adapted for Gymnasium and modern Python 3.12.

## Overview

These implementations are:
- **Self-contained**: Minimal dependencies, no complex abstractions
- **Educational**: Clear code that matches algorithm theory
- **Modern**: Uses Gymnasium (not old gym), PyTorch 2.0+, Python 3.12
- **MuJoCo-ready**: Works with both discrete and continuous control tasks

## Files

### Core Algorithms

1. **`spinningup_vpg_simple.py`** - Vanilla Policy Gradient (VPG)
   - Simplest policy gradient algorithm
   - Good for learning fundamentals
   - Uses GAE-Lambda for advantage estimation

2. **`spinningup_ppo_simple.py`** - Proximal Policy Optimization (PPO)
   - State-of-the-art policy gradient algorithm
   - More stable than VPG due to clipped objective
   - Recommended for most applications

3. **`spinningup_continuous.py`** - Continuous Control Demo
   - Shows PPO on MuJoCo environments
   - Model saving/loading utilities
   - Multi-environment comparison

## Quick Start

### Discrete Control (CartPole)

```bash
# Train VPG on CartPole
uv run python examples/spinningup_vpg_simple.py

# Train PPO on CartPole
uv run python examples/spinningup_ppo_simple.py
```

### Continuous Control (MuJoCo)

```bash
# Train PPO on InvertedPendulum
uv run python examples/spinningup_continuous.py

# Train on different environment
uv run python examples/spinningup_continuous.py Hopper-v5

# Compare multiple environments
uv run python -c "from examples.spinningup_continuous import compare_environments; compare_environments()"
```

## Algorithm Details

### VPG (Vanilla Policy Gradient)

**Key features:**
- Policy gradient: ∇J(θ) = E[∇log π(a|s) A(s,a)]
- GAE-Lambda for advantage estimation
- Separate policy and value networks
- Single update per batch of data

**When to use:**
- Learning RL fundamentals
- Simple environments
- Baseline for comparison

**Typical performance:**
- CartPole-v1: ~200-500 reward (perfect is 500)
- Training time: ~5-10 minutes on CPU

### PPO (Proximal Policy Optimization)

**Key features:**
- Clipped surrogate objective: L^CLIP(θ) = E[min(r_t(θ)A_t, clip(r_t(θ), 1±ε)A_t)]
- Multiple epochs of updates per batch
- KL divergence monitoring for stability
- Early stopping if policy changes too much

**When to use:**
- Production RL applications
- Continuous control tasks
- When training stability matters

**Typical performance:**
- CartPole-v1: ~500 reward (solves environment)
- InvertedPendulum-v5: ~1000 reward
- Training time: ~10-20 minutes on CPU

## Hyperparameters

### Common Parameters

```python
hidden_sizes=(64, 64)      # Network architecture
gamma=0.99                 # Discount factor
lam=0.97                   # GAE-Lambda parameter
steps_per_epoch=4000       # Samples per update
epochs=50                  # Number of updates
```

### VPG-specific

```python
pi_lr=3e-4                 # Policy learning rate
vf_lr=1e-3                 # Value function learning rate
train_v_iters=80           # Value updates per epoch
```

### PPO-specific

```python
clip_ratio=0.2             # PPO clipping parameter (ε)
train_pi_iters=80          # Policy updates per epoch
train_v_iters=80           # Value updates per epoch
target_kl=0.01             # KL divergence threshold
```

## MuJoCo Environments

These algorithms work with any Gymnasium MuJoCo environment:

### Easy (Good for testing)
- `InvertedPendulum-v5` - Balance a pendulum
- `InvertedDoublePendulum-v5` - Balance double pendulum

### Medium (Standard benchmarks)
- `Hopper-v5` - 2D hopping robot
- `Walker2d-v5` - 2D walking robot
- `HalfCheetah-v5` - 2D running robot

### Hard (Research-level)
- `Ant-v5` - 4-legged robot
- `Humanoid-v5` - 3D humanoid walking

## Customization

### Creating Your Own Training Script

```python
from spinningup_ppo_simple import train_ppo

# Train on custom environment
ac = train_ppo(
    env_name="YourEnv-v0",
    hidden_sizes=(128, 128),  # Larger network
    epochs=100,
    steps_per_epoch=8000,     # More samples
    gamma=0.995,              # Longer horizon
)

# Use the trained agent
import gymnasium as gym
env = gym.make("YourEnv-v0")
obs, _ = env.reset()
action = ac.act(obs)
```

### Modifying Networks

Edit the `mlp()` function or actor/critic classes:

```python
def mlp(sizes, activation=nn.ReLU, output_activation=nn.Identity):
    # Use ReLU instead of Tanh
    layers = []
    for j in range(len(sizes) - 1):
        act = activation if j < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)
```

## Differences from Original Spinning Up

| Aspect | Original | This Implementation |
|--------|----------|-------------------|
| Environment API | gym 0.15 | Gymnasium 0.29+ |
| Python Version | 3.6 | 3.12 |
| MPI Support | Yes | No (simplified) |
| Logging | Custom EpochLogger | Simple print statements |
| TensorFlow | Supported | Not included (PyTorch only) |
| Package Management | pip | uv |

## Performance Tips

### CPU vs GPU
- These algorithms are CPU-bound (lots of environment interaction)
- GPU helps with larger networks or parallel environments
- For single-environment training, CPU is often sufficient

### Speeding Up Training
1. **Increase `steps_per_epoch`**: More samples per update
2. **Use multiple environments**: Parallelize data collection
3. **Tune learning rates**: Higher LR = faster learning (but less stable)
4. **Reduce network size**: Smaller networks train faster

### Debugging

If training isn't working:

1. **Check episode returns**: Should increase over time
2. **Monitor KL divergence** (PPO): Should stay below `target_kl`
3. **Check clip fraction** (PPO): Should be 0.1-0.3
4. **Verify environment**: Test with random policy first

```python
import gymnasium as gym
env = gym.make("YourEnv-v0")
obs, _ = env.reset()

# Random policy test
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, terminated, truncated, _ = env.step(action)
    print(f"Reward: {reward}")
    if terminated or truncated:
        break
```

## References

- **Spinning Up in Deep RL**: https://spinningup.openai.com/
- **PPO Paper**: https://arxiv.org/abs/1707.06347
- **GAE Paper**: https://arxiv.org/abs/1506.02438
- **Gymnasium Docs**: https://gymnasium.farama.org/

## Citation

If you use this code, please cite the original Spinning Up:

```bibtex
@article{SpinningUp2018,
    author = {Achiam, Joshua},
    title = {{Spinning Up in Deep Reinforcement Learning}},
    year = {2018}
}
```

## License

Based on OpenAI Spinning Up (MIT License)
