"""
Simplified VPG (Vanilla Policy Gradient) implementation
Based on OpenAI Spinning Up's PyTorch implementation
Adapted for Gymnasium and modern Python 3.12

This is a clean, educational implementation of VPG with GAE-Lambda.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.distributions.categorical import Categorical
from torch.distributions.normal import Normal
import gymnasium as gym
import scipy.signal
from typing import Tuple


def discount_cumsum(x: np.ndarray, discount: float) -> np.ndarray:
    """
    Compute discounted cumulative sums of vectors.

    Input:  [x0, x1, x2]
    Output: [x0 + discount*x1 + discount^2*x2, x1 + discount*x2, x2]
    """
    return scipy.signal.lfilter([1], [1, float(-discount)], x[::-1], axis=0)[::-1]


def mlp(sizes, activation=nn.Tanh, output_activation=nn.Identity):
    """Build a multi-layer perceptron."""
    layers = []
    for j in range(len(sizes) - 1):
        act = activation if j < len(sizes) - 2 else output_activation
        layers += [nn.Linear(sizes[j], sizes[j+1]), act()]
    return nn.Sequential(*layers)


class VPGBuffer:
    """
    Buffer for storing trajectories and computing advantages with GAE-Lambda.
    """
    def __init__(self, obs_dim: int, act_dim: int, size: int, gamma: float = 0.99, lam: float = 0.95):
        self.obs_buf = np.zeros((size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros((size, act_dim), dtype=np.float32)
        self.adv_buf = np.zeros(size, dtype=np.float32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.ret_buf = np.zeros(size, dtype=np.float32)
        self.val_buf = np.zeros(size, dtype=np.float32)
        self.logp_buf = np.zeros(size, dtype=np.float32)
        self.gamma = gamma
        self.lam = lam
        self.ptr = 0
        self.path_start_idx = 0
        self.max_size = size

    def store(self, obs, act, rew, val, logp):
        """Store one timestep of agent-environment interaction."""
        assert self.ptr < self.max_size
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.val_buf[self.ptr] = val
        self.logp_buf[self.ptr] = logp
        self.ptr += 1

    def finish_path(self, last_val: float = 0):
        """
        Compute GAE-Lambda advantages and rewards-to-go when trajectory ends.
        """
        path_slice = slice(self.path_start_idx, self.ptr)
        rews = np.append(self.rew_buf[path_slice], last_val)
        vals = np.append(self.val_buf[path_slice], last_val)

        # GAE-Lambda advantage calculation
        deltas = rews[:-1] + self.gamma * vals[1:] - vals[:-1]
        self.adv_buf[path_slice] = discount_cumsum(deltas, self.gamma * self.lam)

        # Rewards-to-go (targets for value function)
        self.ret_buf[path_slice] = discount_cumsum(rews, self.gamma)[:-1]

        self.path_start_idx = self.ptr

    def get(self):
        """Get all buffer data with normalized advantages."""
        assert self.ptr == self.max_size
        self.ptr, self.path_start_idx = 0, 0

        # Normalize advantages
        adv_mean = np.mean(self.adv_buf)
        adv_std = np.std(self.adv_buf)
        self.adv_buf = (self.adv_buf - adv_mean) / (adv_std + 1e-8)

        data = dict(
            obs=self.obs_buf,
            act=self.act_buf,
            ret=self.ret_buf,
            adv=self.adv_buf,
            logp=self.logp_buf
        )
        return {k: torch.as_tensor(v, dtype=torch.float32) for k, v in data.items()}


class CategoricalActor(nn.Module):
    """Actor for discrete action spaces."""
    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Tuple[int] = (64, 64)):
        super().__init__()
        self.logits_net = mlp([obs_dim] + list(hidden_sizes) + [act_dim])

    def forward(self, obs, act=None):
        logits = self.logits_net(obs)
        pi = Categorical(logits=logits)
        logp_a = None
        if act is not None:
            logp_a = pi.log_prob(act)
        return pi, logp_a


class GaussianActor(nn.Module):
    """Actor for continuous action spaces."""
    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes: Tuple[int] = (64, 64)):
        super().__init__()
        log_std = -0.5 * np.ones(act_dim, dtype=np.float32)
        self.log_std = nn.Parameter(torch.as_tensor(log_std))
        self.mu_net = mlp([obs_dim] + list(hidden_sizes) + [act_dim])

    def forward(self, obs, act=None):
        mu = self.mu_net(obs)
        std = torch.exp(self.log_std)
        pi = Normal(mu, std)
        logp_a = None
        if act is not None:
            logp_a = pi.log_prob(act).sum(axis=-1)
        return pi, logp_a


class Critic(nn.Module):
    """Value function network."""
    def __init__(self, obs_dim: int, hidden_sizes: Tuple[int] = (64, 64)):
        super().__init__()
        self.v_net = mlp([obs_dim] + list(hidden_sizes) + [1])

    def forward(self, obs):
        return torch.squeeze(self.v_net(obs), -1)


class ActorCritic(nn.Module):
    """Combined actor-critic network."""
    def __init__(self, observation_space, action_space, hidden_sizes: Tuple[int] = (64, 64)):
        super().__init__()

        obs_dim = observation_space.shape[0]

        # Choose actor based on action space
        if isinstance(action_space, gym.spaces.Box):
            self.pi = GaussianActor(obs_dim, action_space.shape[0], hidden_sizes)
        elif isinstance(action_space, gym.spaces.Discrete):
            self.pi = CategoricalActor(obs_dim, action_space.n, hidden_sizes)

        # Value function
        self.v = Critic(obs_dim, hidden_sizes)

    def step(self, obs):
        """Select action and compute value for given observation."""
        with torch.no_grad():
            obs_tensor = torch.as_tensor(obs, dtype=torch.float32)
            pi, _ = self.pi(obs_tensor)
            a = pi.sample()
            logp_a = self.pi(obs_tensor, a)[1]
            v = self.v(obs_tensor)
        return a.numpy(), v.numpy(), logp_a.numpy()

    def act(self, obs):
        """Select action only (for evaluation)."""
        return self.step(obs)[0]


def train_vpg(
    env_name: str = "CartPole-v1",
    hidden_sizes: Tuple[int] = (64, 64),
    seed: int = 0,
    steps_per_epoch: int = 4000,
    epochs: int = 50,
    gamma: float = 0.99,
    pi_lr: float = 3e-4,
    vf_lr: float = 1e-3,
    train_v_iters: int = 80,
    lam: float = 0.97,
    max_ep_len: int = 1000,
):
    """
    Train an agent using Vanilla Policy Gradient (VPG).

    Args:
        env_name: Gymnasium environment name
        hidden_sizes: Network architecture
        seed: Random seed
        steps_per_epoch: Steps of interaction per epoch
        epochs: Number of epochs to train
        gamma: Discount factor
        pi_lr: Policy learning rate
        vf_lr: Value function learning rate
        train_v_iters: Value function training iterations per epoch
        lam: GAE-Lambda parameter
        max_ep_len: Maximum episode length
    """
    # Set random seeds
    torch.manual_seed(seed)
    np.random.seed(seed)

    # Create environment
    env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]

    # Get action dimension
    if isinstance(env.action_space, gym.spaces.Box):
        act_dim = env.action_space.shape[0]
    elif isinstance(env.action_space, gym.spaces.Discrete):
        act_dim = 1  # Single discrete action

    # Create actor-critic
    ac = ActorCritic(env.observation_space, env.action_space, hidden_sizes)

    # Create buffer
    buf = VPGBuffer(obs_dim, act_dim, steps_per_epoch, gamma, lam)

    # Create optimizers
    pi_optimizer = Adam(ac.pi.parameters(), lr=pi_lr)
    vf_optimizer = Adam(ac.v.parameters(), lr=vf_lr)

    # Training loop
    obs, _ = env.reset(seed=seed)
    ep_ret, ep_len = 0, 0

    for epoch in range(epochs):
        # Collect experience
        for t in range(steps_per_epoch):
            a, v, logp = ac.step(obs)

            next_obs, r, terminated, truncated, _ = env.step(a.item() if act_dim == 1 else a)
            done = terminated or truncated
            ep_ret += r
            ep_len += 1

            # Store experience
            buf.store(obs, a, r, v, logp)
            obs = next_obs

            timeout = (ep_len == max_ep_len)
            terminal = done or timeout
            epoch_ended = (t == steps_per_epoch - 1)

            if terminal or epoch_ended:
                if epoch_ended and not terminal:
                    print(f'Warning: trajectory cut off at {ep_len} steps.')

                # Bootstrap value if not terminal
                if timeout or epoch_ended:
                    _, v, _ = ac.step(obs)
                else:
                    v = 0

                buf.finish_path(v)

                if terminal:
                    print(f"Epoch {epoch}, Episode Return: {ep_ret:.2f}, Episode Length: {ep_len}")

                obs, _ = env.reset()
                ep_ret, ep_len = 0, 0

        # Update policy and value function
        data = buf.get()

        # Policy gradient update
        pi_optimizer.zero_grad()
        _, logp = ac.pi(data['obs'], data['act'])
        loss_pi = -(logp * data['adv']).mean()
        loss_pi.backward()
        pi_optimizer.step()

        # Value function updates
        for _ in range(train_v_iters):
            vf_optimizer.zero_grad()
            v = ac.v(data['obs'])
            loss_v = ((v - data['ret']) ** 2).mean()
            loss_v.backward()
            vf_optimizer.step()

        print(f"Epoch {epoch} complete - Policy Loss: {loss_pi.item():.4f}, Value Loss: {loss_v.item():.4f}")

    env.close()
    return ac


if __name__ == "__main__":
    # Train VPG on CartPole
    print("Training VPG on CartPole-v1")
    print("=" * 50)

    ac = train_vpg(
        env_name="CartPole-v1",
        hidden_sizes=(32, 32),
        epochs=50,
        steps_per_epoch=4000,
        gamma=0.99,
        pi_lr=3e-4,
        vf_lr=1e-3,
    )

    print("\nTraining complete! Testing trained policy...")

    # Test the trained policy
    env = gym.make("CartPole-v1", render_mode="rgb_array")
    obs, _ = env.reset()
    total_reward = 0

    for _ in range(500):
        action = ac.act(obs)
        obs, reward, terminated, truncated, _ = env.step(action.item())
        total_reward += reward
        if terminated or truncated:
            break

    print(f"Test Episode Reward: {total_reward}")
    env.close()
