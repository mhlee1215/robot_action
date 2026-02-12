# RL Algorithms Comparison - Quick Reference

## PPO vs DQN: When to Use Each

### PPO (Proximal Policy Optimization)

**Best for:**
- ✅ Continuous action spaces (robot control, MuJoCo)
- ✅ When you want stable, reliable learning
- ✅ Production systems (most deployed RL uses PPO)
- ✅ Complex tasks with high-dimensional states

**Pros:**
- Works for both discrete AND continuous actions
- Very stable (clipping prevents destructive updates)
- Sample efficient with good hyperparameters
- Industry standard (OpenAI, DeepMind use it)

**Cons:**
- More complex to understand
- More hyperparameters to tune
- Requires understanding of policy gradients

**Key Innovation:**
- Clips policy updates to prevent catastrophic changes
- "Trust region" approach without complex math

**CartPole Performance:**
- Solves in ~20k-30k steps
- Very stable learning curve

---

### DQN (Deep Q-Network)

**Best for:**
- ✅ Discrete action spaces (Atari games, CartPole)
- ✅ When you want something simple to understand
- ✅ Learning Q-learning fundamentals
- ✅ Environments with clear state-action values

**Pros:**
- Simpler algorithm conceptually
- Easy to debug (just approximate Q-function)
- Works well for discrete actions
- Foundational algorithm to understand

**Cons:**
- Only works for discrete actions
- Can be unstable without tricks
- Requires large replay buffer for complex tasks
- Slower than PPO on some tasks

**Key Innovations:**
- Experience replay (breaks correlation)
- Target network (stabilizes learning)

**CartPole Performance:**
- Solves in ~15k-25k steps
- Can be unstable with bad hyperparameters

---

## Algorithm Comparison Table

| Feature | PPO | DQN |
|---------|-----|-----|
| **Action Space** | Continuous & Discrete | Discrete only |
| **Learning Type** | On-policy | Off-policy |
| **Memory** | No replay buffer | Large replay buffer |
| **Stability** | Very stable | Moderate |
| **Complexity** | Higher | Lower |
| **Sample Efficiency** | Good | Moderate |
| **Industry Use** | Very common | Less common (replaced by variants) |

---

## When Each Algorithm Shines

### Use PPO when:
```python
# Continuous control (robot arms, locomotion)
env = gym.make("Hopper-v4")  # MuJoCo environment
action_space = Box(...)      # Continuous actions

# Complex tasks requiring stable learning
# Most real-world robotics applications
```

### Use DQN when:
```python
# Discrete actions (game playing, grid worlds)
env = gym.make("CartPole-v1")
action_space = Discrete(2)   # Left or Right

# Learning Q-learning fundamentals
# Atari games, board games
```

---

## Learning Progression

```
Stage 1: Understand Q-Learning
└─> Start with DQN on CartPole
    - Simpler conceptually
    - Visualize Q-values easily
    - Understand value functions

Stage 2: Master Policy Gradients
└─> Move to PPO on CartPole
    - Understand policy optimization
    - Learn about advantage estimation
    - More general approach

Stage 3: Continuous Control
└─> PPO on MuJoCo (Hopper, etc.)
    - Real robotics applications
    - PPO is the only choice here
    - Industry-relevant skills
```

---

## Modern RL Landscape (2024-2025)

**Most Used Algorithms:**

1. **PPO** - General purpose, production systems
2. **SAC** (Soft Actor-Critic) - Continuous control, maximum entropy
3. **TD3** (Twin Delayed DDPG) - Continuous control, deterministic
4. **DQN variants** (Rainbow, C51) - Atari, discrete actions

**Why these examples teach DQN and PPO:**
- PPO: Industry standard, must-know algorithm
- DQN: Foundational, great for learning concepts
- Together: Cover both value-based and policy-based approaches

---

## Hyperparameter Sensitivity

### PPO Hyperparameters (ordered by importance)

1. **`learning_rate`** (1e-4 to 1e-3)
   - Too high: unstable, policy collapse
   - Too low: very slow learning

2. **`clip_epsilon`** (0.1 to 0.3)
   - Core innovation of PPO
   - 0.2 is usually good default

3. **`gae_lambda`** (0.9 to 0.99)
   - Bias-variance tradeoff in advantages
   - Higher = less bias, more variance

4. **`num_epochs`** (3 to 10)
   - How many times to reuse data
   - Too high: overfitting, policy oscillation

### DQN Hyperparameters (ordered by importance)

1. **`learning_rate`** (1e-4 to 1e-3)
   - Similar to PPO

2. **`epsilon_decay`** (critical!)
   - Too fast: agent doesn't explore enough
   - Too slow: wastes time on random actions

3. **`buffer_size`** (10k to 1M)
   - Larger = more diverse experience
   - But requires more memory

4. **`target_update_freq`** (100 to 1000)
   - How often to update target network
   - Too frequent: unstable
   - Too rare: slow learning

---

## Debugging Tips

### PPO Not Learning?
1. Check advantage normalization (should be mean=0, std=1)
2. Try smaller `clip_epsilon` (0.1 instead of 0.2)
3. Increase `num_epochs` (10 instead of 5)
4. Verify GAE computation (common bug!)

### DQN Not Learning?
1. Check epsilon is decaying properly
2. Ensure enough exploration before training starts
3. Verify target network is updating
4. Check replay buffer is being used correctly

### Both Algorithms:
- **Reward scale matters!** Normalize rewards if too large/small
- **Network size:** 64-128 hidden units usually sufficient for CartPole
- **Batch size:** 32-128 is typical
- **Seed your runs** to verify it's not just lucky/unlucky

---

## Code Implementation Differences

### PPO Structure
```python
# Collect trajectory
for step in rollout:
    action = policy(state)
    store(state, action, reward)

# Compute advantages with GAE
advantages = compute_gae(rewards, values)

# Update policy with clipped objective
for epoch in epochs:
    for batch in minibatches:
        loss = ppo_loss(batch)
        optimize(loss)
```

### DQN Structure
```python
# Collect experience
action = epsilon_greedy(state)
store_in_replay(state, action, reward, next_state)

# Sample and learn
batch = replay_buffer.sample()
current_q = q_network(state)[action]
target_q = reward + gamma * max(q_target(next_state))
loss = mse(current_q, target_q)
optimize(loss)

# Update target network periodically
if step % update_freq == 0:
    target_network = q_network.copy()
```

---

## Further Reading

### PPO
- Original paper: "Proximal Policy Optimization Algorithms" (Schulman et al., 2017)
- OpenAI Spinning Up PPO guide
- CleanRL PPO implementation

### DQN
- Original paper: "Playing Atari with Deep RL" (Mnih et al., 2013)
- Nature DQN: "Human-level control through deep RL" (Mnih et al., 2015)
- Rainbow DQN: Combines 6 improvements

### General RL
- Sutton & Barto: "Reinforcement Learning: An Introduction" (free online)
- OpenAI Spinning Up
- DeepMind lecture series

---

**Bottom Line:** Start with DQN to understand Q-learning, then master PPO for real applications. Both are valuable to know!
