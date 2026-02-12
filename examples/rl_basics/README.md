# RL Beginner Examples

Practical RL examples following the **RL Beginner Guide** - your "MNIST" for Reinforcement Learning.

## Quick Start

```bash
# Run the interactive launcher
uv run python examples/rl_beginner_launcher.py

# Or run examples directly
uv run python examples/cartpole_ppo.py      # Start here!
uv run python examples/cartpole_dqn.py      # Alternative algorithm
uv run python examples/mountaincar_dqn.py   # Sparse rewards challenge
```

## What You'll Learn

### 1. CartPole PPO - The "MNIST of RL" ⭐ **START HERE**

**Environment:**
- State: 4D (cart position, cart velocity, pole angle, pole angular velocity)
- Action: 2 (push left or push right)
- Goal: Keep pole balanced for 500 steps

**Key Concepts:**
- Policy gradient methods
- Advantage estimation (GAE)
- Actor-critic architecture
- PPO clipping

**Why start here:**
- Extremely fast to train (5 minutes)
- Clear success condition
- Perfect for algorithm debugging
- Most widely used algorithm in practice

**What you'll see:**
```
Training PPO on CartPole-v1
Observation dim: 4, Action dim: 2
------------------------------------------------------------
Step   2048 | Episodes:   25 | Reward:   23.84 | Length:   23.8
Step   4096 | Episodes:   47 | Reward:   46.40 | Length:   46.4
...
Step  50000 | Episodes:  254 | Reward:  500.00 | Length:  500.0
```

### 2. CartPole DQN - Alternative Algorithm

**Same environment as #1, different algorithm**

**Key Concepts:**
- Q-learning and Q-functions
- Experience replay buffer
- Target networks for stability
- Epsilon-greedy exploration

**Why try this:**
- Simpler than PPO for discrete actions
- Foundational algorithm (2015 DQN paper)
- Good contrast with policy gradient methods

### 3. MountainCar DQN - Sparse Rewards Challenge

**Environment:**
- State: 2D (position, velocity)
- Action: 3 (push left, neutral, push right)
- Goal: Reach the flag on the right hill

**The Challenge:**
- Car doesn't have enough power to climb directly
- Must learn to swing back and forth to build momentum
- Only get reward when reaching the goal (sparse!)

**Key Concepts:**
- Sparse vs dense rewards
- Exploration vs exploitation tradeoff
- Reward shaping techniques
- Why greedy policies fail

**What makes it hard:**
- Naive greedy policy fails (needs to go backwards first!)
- Requires sustained exploration to discover solution
- Tests patience and understanding of RL fundamentals

## Learning Path

```
Step 1: CartPole PPO
└─> Master basics: policy gradients, value functions, training loops

Step 2: CartPole DQN
└─> Alternative approach: Q-learning, experience replay

Step 3: MountainCar DQN
└─> Handle challenges: sparse rewards, exploration

Next Steps (per the guide):
- LunarLander (more realistic dynamics)
- MuJoCo Hopper (continuous control, this repo!)
- Stable-Baselines3 (production-ready implementations)
```

## Files and Outputs

Each example creates:
- **Training script**: Self-contained, readable implementation
- **Training curves**: PNG plots showing learning progress
- **Saved model**: .pt file with trained weights

```
examples/
├── rl_beginner_launcher.py    # Interactive menu
├── cartpole_ppo.py            # PPO implementation
├── cartpole_dqn.py            # DQN implementation
└── mountaincar_dqn.py         # Sparse rewards example

# Generated outputs:
cartpole_ppo_training.png      # Training curves
cartpole_ppo_agent.pt          # Saved model
cartpole_dqn_training.png
cartpole_dqn_agent.pt
mountaincar_training.png
mountaincar_policy.png         # Policy visualization
mountaincar_dqn_agent.pt
```

## Code Philosophy (CleanRL Style)

Following the RL Beginner Guide's recommendation:

✅ **One algorithm = one file**
- No complex abstractions
- Easy to debug and modify
- Code mirrors mathematical equations

✅ **Minimal dependencies**
- Just Gymnasium, PyTorch, NumPy, Matplotlib
- No heavy frameworks for learning phase

✅ **Educational focus**
- Heavily commented
- Clear variable names
- Follows paper equations

## Common Issues

### "Agent not learning on MountainCar"
- This is normal! Sparse rewards are hard
- Takes ~50k steps before first success
- Try adjusting epsilon decay or reward shaping

### "Training too slow"
- CartPole should take ~5 minutes
- MountainCar takes ~10 minutes
- If much slower, check CPU usage

### "Want to visualize the agent"
- Set `render=True` in `evaluate_agent()`
- Requires display (won't work in headless mode)

## Hyperparameter Tuning

Once you understand the basics, try modifying:

**PPO:**
- `clip_epsilon`: 0.1 to 0.3 (lower = more conservative updates)
- `lr`: 1e-4 to 1e-3 (learning rate)
- `gae_lambda`: 0.9 to 0.99 (bias-variance tradeoff)

**DQN:**
- `epsilon_decay`: How fast to reduce exploration
- `buffer_size`: Larger = more diverse experience
- `target_update_freq`: How often to update target network

## Next Steps

After mastering these environments:

1. **Try Stable-Baselines3** for production implementations
2. **Move to MuJoCo** (already in this repo!) for continuous control
3. **Read CleanRL implementations** for more algorithms
4. **Join the community** at /r/reinforcementlearning

## References

- [Gymnasium](https://gymnasium.farama.org/) - Standard RL environment API
- [CleanRL](https://github.com/vwxyzjn/cleanrl) - Single-file RL implementations
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/) - Production RL
- [Spinning Up](https://spinningup.openai.com/) - RL educational resource

---

**Remember:** CartPole is to RL what MNIST is to deep learning. Master it, understand it, then move on. Don't get stuck in tutorial hell - these are simple enough to experiment with!
