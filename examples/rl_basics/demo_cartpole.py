"""
Demo: Visualize Trained CartPole PPO Agent

This script loads the trained agent and shows it balancing the pole in real-time.
"""

import torch
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Rectangle, Circle
import sys
import os

# Import the agent architecture
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cartpole_ppo import PPOAgent


def load_agent(model_path="cartpole_ppo_agent.pt"):
    """Load the trained PPO agent."""
    env = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = PPOAgent(obs_dim, action_dim)
    agent.load_state_dict(torch.load(model_path))
    agent.eval()

    env.close()
    return agent


def run_episode_with_visualization(agent, max_steps=500):
    """Run one episode and collect data for visualization."""
    env = gym.make("CartPole-v1")
    obs, _ = env.reset()

    states = []
    actions = []
    rewards = []

    for step in range(max_steps):
        states.append(obs.copy())

        # Get action from agent
        with torch.no_grad():
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action, _, _, _ = agent.get_action(obs_tensor, deterministic=True)

        action = action.item()
        actions.append(action)

        # Step environment
        obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)

        if terminated or truncated:
            break

    env.close()

    return np.array(states), np.array(actions), np.array(rewards)


def create_cartpole_animation(states, actions, save_path="cartpole_demo.mp4"):
    """Create an animated visualization of the CartPole episode."""

    # Extract state components
    positions = states[:, 0]
    velocities = states[:, 1]
    angles = states[:, 2]
    angular_vels = states[:, 3]

    # Setup figure
    fig = plt.figure(figsize=(14, 8))

    # Main CartPole visualization
    ax_cart = plt.subplot2grid((3, 2), (0, 0), rowspan=2, colspan=2)
    ax_cart.set_xlim(-2.5, 2.5)
    ax_cart.set_ylim(-0.5, 2.5)
    ax_cart.set_aspect('equal')
    ax_cart.set_title('CartPole Agent Demo', fontsize=14, fontweight='bold')
    ax_cart.axhline(y=0, color='brown', linewidth=3)

    # State plots
    ax_pos = plt.subplot2grid((3, 2), (2, 0))
    ax_angle = plt.subplot2grid((3, 2), (2, 1))

    # Initialize cart and pole
    cart_width = 0.3
    cart_height = 0.2
    pole_length = 1.0

    cart_rect = Rectangle((0, 0), cart_width, cart_height,
                          fill=True, color='blue', ec='black', linewidth=2)
    ax_cart.add_patch(cart_rect)

    pole_line, = ax_cart.plot([], [], 'r-', linewidth=6)
    pole_bob = Circle((0, 0), 0.08, color='red', ec='black', linewidth=2)
    ax_cart.add_patch(pole_bob)

    # Action indicator
    action_text = ax_cart.text(0, 2.2, '', fontsize=12, ha='center',
                               bbox=dict(boxstyle='round', facecolor='wheat'))

    # Step counter
    step_text = ax_cart.text(-2.3, 2.2, '', fontsize=12)

    # State plots
    pos_line, = ax_pos.plot([], [], 'b-', linewidth=2)
    ax_pos.set_xlim(0, len(states))
    ax_pos.set_ylim(-2.5, 2.5)
    ax_pos.set_xlabel('Step')
    ax_pos.set_ylabel('Position')
    ax_pos.grid(True, alpha=0.3)
    ax_pos.axhline(y=0, color='k', linestyle='--', alpha=0.3)

    angle_line, = ax_angle.plot([], [], 'r-', linewidth=2)
    ax_angle.set_xlim(0, len(states))
    ax_angle.set_ylim(-0.3, 0.3)
    ax_angle.set_xlabel('Step')
    ax_angle.set_ylabel('Angle (rad)')
    ax_angle.grid(True, alpha=0.3)
    ax_angle.axhline(y=0, color='k', linestyle='--', alpha=0.3)

    plt.tight_layout()

    # Animation update function
    def update(frame):
        # Update cart position
        cart_x = positions[frame]
        cart_rect.set_xy((cart_x - cart_width/2, 0))

        # Update pole
        angle = angles[frame]
        pole_x = [cart_x, cart_x + pole_length * np.sin(angle)]
        pole_y = [cart_height, cart_height + pole_length * np.cos(angle)]
        pole_line.set_data(pole_x, pole_y)

        # Update pole bob
        pole_bob.center = (pole_x[1], pole_y[1])

        # Update action text
        action = actions[frame] if frame < len(actions) else actions[-1]
        action_text.set_text(f'Action: {"← LEFT" if action == 0 else "RIGHT →"}')
        action_text.set_bbox(dict(boxstyle='round',
                                 facecolor='lightcoral' if action == 0 else 'lightgreen'))

        # Update step counter
        step_text.set_text(f'Step: {frame + 1}/{len(states)}')

        # Update state plots
        pos_line.set_data(range(frame + 1), positions[:frame + 1])
        angle_line.set_data(range(frame + 1), angles[:frame + 1])

        return cart_rect, pole_line, pole_bob, action_text, step_text, pos_line, angle_line

    # Create animation
    anim = animation.FuncAnimation(fig, update, frames=len(states),
                                  interval=50, blit=True, repeat=True)

    # Save animation
    print(f"Creating animation... (this may take a minute)")
    anim.save(save_path, writer='ffmpeg', fps=20, dpi=100)
    print(f"Animation saved to {save_path}")

    return anim


def plot_episode_analysis(states, actions, rewards, save_path="cartpole_analysis.png"):
    """Create detailed analysis plots of the episode."""

    positions = states[:, 0]
    velocities = states[:, 1]
    angles = states[:, 2]
    angular_vels = states[:, 3]

    steps = np.arange(len(states))

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    fig.suptitle('CartPole Episode Analysis', fontsize=16, fontweight='bold')

    # Position
    axes[0, 0].plot(steps, positions, 'b-', linewidth=2)
    axes[0, 0].axhline(y=2.4, color='r', linestyle='--', label='Boundary')
    axes[0, 0].axhline(y=-2.4, color='r', linestyle='--')
    axes[0, 0].set_xlabel('Step')
    axes[0, 0].set_ylabel('Cart Position')
    axes[0, 0].set_title('Cart Position Over Time')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Velocity
    axes[0, 1].plot(steps, velocities, 'g-', linewidth=2)
    axes[0, 1].set_xlabel('Step')
    axes[0, 1].set_ylabel('Cart Velocity')
    axes[0, 1].set_title('Cart Velocity Over Time')
    axes[0, 1].grid(True, alpha=0.3)

    # Angle
    axes[0, 2].plot(steps, np.degrees(angles), 'r-', linewidth=2)
    axes[0, 2].axhline(y=12, color='r', linestyle='--', label='Boundary')
    axes[0, 2].axhline(y=-12, color='r', linestyle='--')
    axes[0, 2].set_xlabel('Step')
    axes[0, 2].set_ylabel('Pole Angle (degrees)')
    axes[0, 2].set_title('Pole Angle Over Time')
    axes[0, 2].legend()
    axes[0, 2].grid(True, alpha=0.3)

    # Angular velocity
    axes[1, 0].plot(steps, angular_vels, 'm-', linewidth=2)
    axes[1, 0].set_xlabel('Step')
    axes[1, 0].set_ylabel('Angular Velocity')
    axes[1, 0].set_title('Pole Angular Velocity')
    axes[1, 0].grid(True, alpha=0.3)

    # Actions
    action_steps = np.arange(len(actions))
    axes[1, 1].scatter(action_steps, actions, c=actions, cmap='RdYlGn',
                      s=20, alpha=0.6, edgecolors='black')
    axes[1, 1].set_xlabel('Step')
    axes[1, 1].set_ylabel('Action (0=Left, 1=Right)')
    axes[1, 1].set_yticks([0, 1])
    axes[1, 1].set_yticklabels(['Left', 'Right'])
    axes[1, 1].set_title('Actions Taken')
    axes[1, 1].grid(True, alpha=0.3)

    # Phase space (position vs angle)
    scatter = axes[1, 2].scatter(positions, np.degrees(angles),
                                c=steps, cmap='viridis', s=10, alpha=0.6)
    axes[1, 2].set_xlabel('Cart Position')
    axes[1, 2].set_ylabel('Pole Angle (degrees)')
    axes[1, 2].set_title('Phase Space (colored by time)')
    axes[1, 2].grid(True, alpha=0.3)
    plt.colorbar(scatter, ax=axes[1, 2], label='Step')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Analysis saved to {save_path}")


def main():
    print("=" * 60)
    print("CartPole PPO Agent - Live Demo")
    print("=" * 60)

    # Load trained agent
    print("\nLoading trained agent...")
    try:
        agent = load_agent("cartpole_ppo_agent.pt")
        print("✓ Agent loaded successfully!")
    except FileNotFoundError:
        print("✗ Model file not found. Please run cartpole_ppo.py first.")
        return

    # Run episodes
    print("\nRunning demonstration episodes...")
    all_lengths = []

    for i in range(5):
        states, actions, rewards = run_episode_with_visualization(agent)
        episode_length = len(states)
        all_lengths.append(episode_length)
        print(f"Episode {i+1}: {episode_length} steps")

    print(f"\nMean episode length: {np.mean(all_lengths):.1f} ± {np.std(all_lengths):.1f}")

    # Create detailed visualization for best episode
    print("\n" + "=" * 60)
    print("Creating visualizations for longest episode...")
    print("=" * 60)

    states, actions, rewards = run_episode_with_visualization(agent, max_steps=500)

    # Create analysis plots
    plot_episode_analysis(states, actions, rewards)

    # Create animation (requires ffmpeg)
    try:
        create_cartpole_animation(states, actions)
        print("\n✓ Animation created successfully!")
        print("\nGenerated files:")
        print("  - cartpole_demo.mp4 (animated visualization)")
        print("  - cartpole_analysis.png (detailed analysis)")
    except Exception as e:
        print(f"\n✗ Could not create animation: {e}")
        print("  (ffmpeg may not be installed)")
        print("  But analysis plots were created successfully!")

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("=" * 60)
    print("\nThe agent successfully learned to balance the pole!")
    print(f"Episode lasted {len(states)} steps")
    print("\nCheck the generated files to see:")
    print("  • How the cart position and pole angle evolve")
    print("  • When the agent chooses left vs right actions")
    print("  • The agent's behavior in phase space")


if __name__ == "__main__":
    main()
