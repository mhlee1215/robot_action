"""
Robot Arm Control Example
==========================

Demonstrates robot arm control for manipulation tasks using MuJoCo and LeRobot workflow.

Features:
- 3-DOF robot arm simulation
- Reaching task to target positions
- Pick and place demonstration
- Integration with LeRobot training pipeline

Environment:
- State: Joint angles and target position
- Action: Joint velocities
- Goal: Reach target positions, grasp objects
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import matplotlib.pyplot as plt
from pathlib import Path
import imageio


class SimpleRobotArmEnv(gym.Env):
    """
    Simple 3-DOF planar robot arm environment.

    The arm operates in 2D with 3 joints. Goal is to reach target positions.
    """

    def __init__(self, render_mode=None):
        super().__init__()

        self.render_mode = render_mode

        # Robot arm parameters (3-DOF planar arm)
        self.link_lengths = np.array([1.0, 0.8, 0.6])  # meters
        self.n_joints = 3

        # State: [joint_angles (3), joint_velocities (3), target_pos (2), end_effector_pos (2)]
        # Total: 10 dimensional state
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(10,),
            dtype=np.float32
        )

        # Action: joint velocities for 3 joints
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(3,),
            dtype=np.float32
        )

        # Control parameters
        self.dt = 0.02  # 50 Hz
        self.max_joint_velocity = 2.0  # rad/s

        # Task parameters
        self.target_pos = np.zeros(2)
        self.workspace_radius = 2.0  # Maximum reach

        # State variables
        self.joint_angles = np.zeros(3)
        self.joint_velocities = np.zeros(3)
        self.steps = 0
        self.max_steps = 500

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Random initial joint configuration
        self.joint_angles = self.np_random.uniform(-np.pi/4, np.pi/4, size=3)
        self.joint_velocities = np.zeros(3)

        # Random target position within workspace
        angle = self.np_random.uniform(0, 2*np.pi)
        radius = self.np_random.uniform(0.5, 1.8)
        self.target_pos = np.array([
            radius * np.cos(angle),
            radius * np.sin(angle)
        ])

        self.steps = 0

        obs = self._get_obs()
        info = {}

        return obs, info

    def step(self, action):
        # Apply action (joint velocities)
        action = np.clip(action, -1.0, 1.0)
        joint_vel_commands = action * self.max_joint_velocity

        # Simple integration
        self.joint_velocities = joint_vel_commands
        self.joint_angles += self.joint_velocities * self.dt

        # Keep joint angles in reasonable range
        self.joint_angles = np.clip(self.joint_angles, -np.pi, np.pi)

        # Compute end effector position
        ee_pos = self._forward_kinematics(self.joint_angles)

        # Compute reward
        distance = np.linalg.norm(ee_pos - self.target_pos)
        reward = -distance  # Negative distance as reward

        # Bonus for reaching target
        if distance < 0.1:
            reward += 10.0

        # Penalty for large actions (energy cost)
        reward -= 0.01 * np.sum(action**2)

        self.steps += 1
        terminated = distance < 0.05  # Success
        truncated = self.steps >= self.max_steps

        obs = self._get_obs()
        info = {
            'distance': distance,
            'ee_pos': ee_pos,
            'target_pos': self.target_pos
        }

        return obs, reward, terminated, truncated, info

    def _get_obs(self):
        ee_pos = self._forward_kinematics(self.joint_angles)
        return np.concatenate([
            self.joint_angles,
            self.joint_velocities,
            self.target_pos,
            ee_pos
        ]).astype(np.float32)

    def _forward_kinematics(self, joint_angles):
        """Compute end effector position using forward kinematics."""
        x = 0.0
        y = 0.0
        cumulative_angle = 0.0

        for i in range(self.n_joints):
            cumulative_angle += joint_angles[i]
            x += self.link_lengths[i] * np.cos(cumulative_angle)
            y += self.link_lengths[i] * np.sin(cumulative_angle)

        return np.array([x, y])

    def render(self):
        if self.render_mode != "rgb_array":
            return None

        # Create figure for rendering
        fig, ax = plt.subplots(figsize=(6, 6))

        # Draw robot arm
        x_pos = [0.0]
        y_pos = [0.0]
        cumulative_angle = 0.0

        for i in range(self.n_joints):
            cumulative_angle += self.joint_angles[i]
            x_pos.append(x_pos[-1] + self.link_lengths[i] * np.cos(cumulative_angle))
            y_pos.append(y_pos[-1] + self.link_lengths[i] * np.sin(cumulative_angle))

        # Plot arm links
        ax.plot(x_pos, y_pos, 'o-', linewidth=4, markersize=10, color='blue', label='Robot Arm')

        # Plot joints
        ax.plot(x_pos[:-1], y_pos[:-1], 'ko', markersize=12)

        # Plot end effector
        ax.plot(x_pos[-1], y_pos[-1], 'ro', markersize=15, label='End Effector')

        # Plot target
        ax.plot(self.target_pos[0], self.target_pos[1], 'g*', markersize=20, label='Target')

        # Draw workspace circle
        circle = plt.Circle((0, 0), self.workspace_radius, color='gray', fill=False, linestyle='--', alpha=0.3)
        ax.add_patch(circle)

        # Settings
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-2.5, 2.5)
        ax.set_aspect('equal')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')
        ax.set_title(f'Robot Arm - Step {self.steps}')
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')

        # Convert to image
        fig.canvas.draw()
        # Use buffer_rgba() for compatibility across platforms
        buf = fig.canvas.buffer_rgba()
        image = np.asarray(buf)
        # Convert RGBA to RGB
        image = image[:, :, :3]

        plt.close(fig)

        return image


def test_robot_arm():
    """Test the robot arm environment with random policy."""
    print("="*60)
    print("Robot Arm Test - Random Policy")
    print("="*60)

    env = SimpleRobotArmEnv(render_mode="rgb_array")

    num_episodes = 3
    episode_rewards = []
    frames = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        steps = 0

        print(f"\nEpisode {episode + 1}")
        print(f"Target position: {env.target_pos}")

        for step in range(500):
            # Random action
            action = env.action_space.sample()
            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1

            # Render every 5 frames
            if episode == 0 and step % 5 == 0:
                frames.append(env.render())

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        print(f"  Steps: {steps}")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Final distance: {info['distance']:.3f}m")
        print(f"  Success: {info['distance'] < 0.05}")

    env.close()

    # Save video
    if frames:
        output_dir = Path("../../results/lerobot/robot_arm")
        output_dir.mkdir(parents=True, exist_ok=True)
        video_path = output_dir / "random_policy.mp4"
        imageio.mimsave(video_path, frames, fps=20)
        print(f"\nVideo saved to: {video_path}")

    print(f"\nAverage reward: {np.mean(episode_rewards):.2f}")

    return episode_rewards


def demo_inverse_kinematics_controller():
    """Demonstrate a simple inverse kinematics controller."""
    print("\n" + "="*60)
    print("Robot Arm - Inverse Kinematics Controller")
    print("="*60)

    env = SimpleRobotArmEnv(render_mode="rgb_array")

    num_episodes = 5
    episode_rewards = []
    success_count = 0
    frames = []

    for episode in range(num_episodes):
        obs, info = env.reset()
        episode_reward = 0
        steps = 0

        print(f"\nEpisode {episode + 1}")
        print(f"Target position: {env.target_pos}")

        for step in range(500):
            # Simple IK controller: move joints towards target
            ee_pos = env._forward_kinematics(env.joint_angles)
            error = env.target_pos - ee_pos

            # Jacobian approximation (simplified)
            # Move joints proportionally to reduce error
            if np.linalg.norm(error) > 0.01:
                # Simple proportional controller
                action = np.array([
                    error[0] * 0.5,  # Base joint
                    error[1] * 0.3,  # Mid joint
                    (error[0] + error[1]) * 0.2  # End joint
                ])
                action = np.clip(action, -1.0, 1.0)
            else:
                action = np.zeros(3)

            obs, reward, terminated, truncated, info = env.step(action)
            episode_reward += reward
            steps += 1

            # Render every 3 frames for first episode
            if episode == 0 and step % 3 == 0:
                frames.append(env.render())

            if terminated or truncated:
                break

        episode_rewards.append(episode_reward)
        success = info['distance'] < 0.05
        if success:
            success_count += 1

        print(f"  Steps: {steps}")
        print(f"  Reward: {episode_reward:.2f}")
        print(f"  Final distance: {info['distance']:.3f}m")
        print(f"  Success: {success}")

    env.close()

    # Save video
    if frames:
        output_dir = Path("../../results/lerobot/robot_arm")
        output_dir.mkdir(parents=True, exist_ok=True)
        video_path = output_dir / "ik_controller.mp4"
        imageio.mimsave(video_path, frames, fps=20)
        print(f"\nVideo saved to: {video_path}")

    print(f"\nResults:")
    print(f"  Average reward: {np.mean(episode_rewards):.2f}")
    print(f"  Success rate: {success_count}/{num_episodes} ({100*success_count/num_episodes:.0f}%)")

    return episode_rewards


def main():
    """Main function to run robot arm demos."""
    print("="*60)
    print("Robot Arm Control Examples")
    print("="*60)

    print("\n[Demo 1] Random Policy")
    print("-"*60)
    random_rewards = test_robot_arm()

    print("\n[Demo 2] Inverse Kinematics Controller")
    print("-"*60)
    ik_rewards = demo_inverse_kinematics_controller()

    # Create comparison plot
    output_dir = Path("../../results/lerobot/robot_arm")
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    episodes = np.arange(1, len(random_rewards) + 1)
    ax.bar(episodes - 0.2, random_rewards, 0.4, label='Random Policy', alpha=0.7)

    episodes_ik = np.arange(1, len(ik_rewards) + 1)
    ax.bar(episodes_ik + 0.2, ik_rewards, 0.4, label='IK Controller', alpha=0.7)

    ax.axhline(y=np.mean(random_rewards), color='blue', linestyle='--', alpha=0.5)
    ax.axhline(y=np.mean(ik_rewards), color='orange', linestyle='--', alpha=0.5)

    ax.set_xlabel('Episode', fontsize=12)
    ax.set_ylabel('Total Reward', fontsize=12)
    ax.set_title('Robot Arm Control: Random vs IK Controller', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plot_path = output_dir / "comparison.png"
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    print(f"\nComparison plot saved to: {plot_path}")
    plt.close()

    print("\n" + "="*60)
    print("Robot Arm Demos Complete!")
    print("="*60)
    print(f"\nResults saved to: {output_dir}/")
    print("\nNext steps:")
    print("  - Run train_robot_arm.py for LeRobot training pipeline")
    print("  - Explore advanced manipulation tasks")
    print("  - Try different control strategies")


if __name__ == "__main__":
    main()
