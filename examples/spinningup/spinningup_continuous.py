"""
Continuous Control Example using PPO
Based on OpenAI Spinning Up - adapted for Gymnasium + MuJoCo

This example demonstrates training PPO on continuous control tasks.
Works with any MuJoCo environment available through Gymnasium.
"""

import numpy as np
import torch
import matplotlib.pyplot as plt
from spinningup_ppo_simple import train_ppo, ActorCritic
import gymnasium as gym


def train_and_visualize_continuous(
    env_name: str = "InvertedPendulum-v5",
    epochs: int = 100,
    steps_per_epoch: int = 4000,
    save_path: str = None,
):
    """
    Train PPO on a continuous control task and visualize results.

    Popular MuJoCo environments:
    - InvertedPendulum-v5: Simple pendulum balancing
    - InvertedDoublePendulum-v5: Double pendulum (harder)
    - Hopper-v5: 2D hopping robot
    - Walker2d-v5: 2D walking robot
    - HalfCheetah-v5: 2D running robot
    - Ant-v5: 4-legged robot
    - Humanoid-v5: 3D humanoid (very challenging)
    """
    print(f"Training PPO on {env_name}")
    print("=" * 60)

    # Track training progress
    episode_returns = []
    episode_lengths = []

    # Define a custom training loop with logging
    torch.manual_seed(0)
    np.random.seed(0)

    env = gym.make(env_name)
    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    print(f"Environment: {env_name}")
    print(f"Observation dim: {obs_dim}")
    print(f"Action dim: {act_dim}")
    print(f"Action space: {env.action_space}")
    print()

    # Train the agent
    ac = train_ppo(
        env_name=env_name,
        hidden_sizes=(64, 64),
        epochs=epochs,
        steps_per_epoch=steps_per_epoch,
        gamma=0.99,
        clip_ratio=0.2,
        pi_lr=3e-4,
        vf_lr=1e-3,
        train_pi_iters=80,
        train_v_iters=80,
        target_kl=0.01,
    )

    # Evaluate the trained policy
    print("\n" + "=" * 60)
    print("Evaluating trained policy...")
    print("=" * 60)

    eval_episodes = 10
    eval_returns = []

    for ep in range(eval_episodes):
        obs, _ = env.reset()
        ep_ret = 0
        ep_len = 0

        for _ in range(1000):
            action = ac.act(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            ep_ret += reward
            ep_len += 1

            if terminated or truncated:
                break

        eval_returns.append(ep_ret)
        print(f"  Episode {ep + 1}: Return = {ep_ret:.2f}, Length = {ep_len}")

    mean_return = np.mean(eval_returns)
    std_return = np.std(eval_returns)

    print(f"\nEvaluation Results ({eval_episodes} episodes):")
    print(f"  Mean Return: {mean_return:.2f} ± {std_return:.2f}")
    print(f"  Min Return: {np.min(eval_returns):.2f}")
    print(f"  Max Return: {np.max(eval_returns):.2f}")

    # Save the model if requested
    if save_path:
        torch.save({
            'actor_critic': ac.state_dict(),
            'env_name': env_name,
            'hidden_sizes': (64, 64),
        }, save_path)
        print(f"\nModel saved to {save_path}")

    env.close()
    return ac, eval_returns


def load_and_test(model_path: str, env_name: str = None, render: bool = False):
    """
    Load a trained model and test it.

    Args:
        model_path: Path to saved model checkpoint
        env_name: Environment name (if None, uses saved env_name)
        render: Whether to render the environment
    """
    # Load checkpoint
    checkpoint = torch.load(model_path)

    if env_name is None:
        env_name = checkpoint['env_name']

    # Create environment
    render_mode = "human" if render else "rgb_array"
    env = gym.make(env_name, render_mode=render_mode)

    # Create actor-critic and load weights
    ac = ActorCritic(
        env.observation_space,
        env.action_space,
        hidden_sizes=checkpoint['hidden_sizes']
    )
    ac.load_state_dict(checkpoint['actor_critic'])
    ac.eval()

    # Run test episodes
    obs, _ = env.reset()
    total_reward = 0
    steps = 0

    print(f"Testing on {env_name}...")

    for _ in range(1000):
        action = ac.act(obs)
        obs, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        steps += 1

        if terminated or truncated:
            break

    print(f"Test Episode: Return = {total_reward:.2f}, Steps = {steps}")

    env.close()
    return total_reward


def compare_environments():
    """
    Compare PPO performance across multiple continuous control tasks.
    """
    envs = [
        "InvertedPendulum-v5",
        "InvertedDoublePendulum-v5",
        "Hopper-v5",
    ]

    results = {}

    for env_name in envs:
        print(f"\n{'=' * 60}")
        print(f"Training on {env_name}")
        print(f"{'=' * 60}\n")

        try:
            _, eval_returns = train_and_visualize_continuous(
                env_name=env_name,
                epochs=50,
                steps_per_epoch=4000,
            )
            results[env_name] = eval_returns
        except Exception as e:
            print(f"Error training on {env_name}: {e}")
            results[env_name] = None

    # Plot comparison
    plt.figure(figsize=(10, 6))

    for env_name, returns in results.items():
        if returns is not None:
            plt.bar(env_name, np.mean(returns), yerr=np.std(returns), capsize=5)

    plt.xlabel("Environment")
    plt.ylabel("Average Return")
    plt.title("PPO Performance Comparison")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig("ppo_comparison.png")
    print("\nComparison plot saved to ppo_comparison.png")


if __name__ == "__main__":
    import sys

    # Example usage
    if len(sys.argv) > 1:
        env_name = sys.argv[1]
    else:
        # Default: simple pendulum task
        env_name = "InvertedPendulum-v5"

    # Train and evaluate
    ac, eval_returns = train_and_visualize_continuous(
        env_name=env_name,
        epochs=100,
        steps_per_epoch=4000,
        save_path=f"{env_name.replace('-', '_').lower()}_ppo.pt"
    )

    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)
    print("\nTo test the trained model, run:")
    print(f"  python -c \"from spinningup_continuous import load_and_test; "
          f"load_and_test('{env_name.replace('-', '_').lower()}_ppo.pt', render=True)\"")
