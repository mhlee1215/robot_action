"""
Standalone motion imitation example (no dependencies required).

This demonstrates the core concepts from MimicKit/DeepMimic:
- Motion clip representation
- PD tracking controller
- Imitation reward computation
"""

import numpy as np


class SimpleMotionClip:
    """Lightweight motion clip for demonstration."""

    def __init__(self, positions, velocities, dt=0.01):
        self.positions = np.array(positions)
        self.velocities = np.array(velocities)
        self.dt = dt
        self.num_frames = len(positions)
        self.duration = self.num_frames * dt

    def get_frame(self, t):
        """Get interpolated frame at time t."""
        t = np.clip(t, 0, self.duration - self.dt)
        idx = t / self.dt
        i0 = int(np.floor(idx))
        i1 = min(i0 + 1, self.num_frames - 1)
        alpha = idx - i0

        pos = (1 - alpha) * self.positions[i0] + alpha * self.positions[i1]
        vel = (1 - alpha) * self.velocities[i0] + alpha * self.velocities[i1]
        return pos, vel


def create_reaching_motion(num_frames=100):
    """
    Create a simple reaching motion for a 3-DOF arm.

    This simulates a hand reaching forward to grasp an object.
    """
    t = np.linspace(0, 1, num_frames)

    # 3 joints: shoulder, elbow, wrist
    positions = np.zeros((num_frames, 3))
    velocities = np.zeros((num_frames, 3))

    # Shoulder: reaches forward
    positions[:, 0] = 0.8 * np.sin(np.pi * t / 2)  # 0 to 0.8 rad
    velocities[:, 0] = 0.8 * (np.pi / 2) * np.cos(np.pi * t / 2) / num_frames

    # Elbow: bends
    positions[:, 1] = -1.2 * t  # 0 to -1.2 rad (flexion)
    velocities[:, 1] = -1.2 / num_frames * np.ones(num_frames)

    # Wrist: slight extension
    positions[:, 2] = 0.3 * np.sin(np.pi * t)
    velocities[:, 2] = 0.3 * np.pi * np.cos(np.pi * t) / num_frames

    return SimpleMotionClip(positions, velocities)


def pd_controller(current_pos, target_pos, current_vel, target_vel, kp=100, kd=10):
    """
    PD controller for tracking.

    Args:
        current_pos, target_pos: Current and target positions
        current_vel, target_vel: Current and target velocities
        kp: Proportional gain
        kd: Derivative gain

    Returns:
        Control torque
    """
    pos_error = target_pos - current_pos
    vel_error = target_vel - current_vel
    torque = kp * pos_error + kd * vel_error
    return torque


def compute_reward(current_pos, target_pos, current_vel, target_vel):
    """
    Compute imitation reward (DeepMimic style).

    Uses exponential kernels to reward similarity.
    """
    pos_diff = np.sum((current_pos - target_pos) ** 2)
    vel_diff = np.sum((current_vel - target_vel) ** 2)

    pos_reward = np.exp(-2.0 * pos_diff)
    vel_reward = np.exp(-0.1 * vel_diff)

    reward = 0.7 * pos_reward + 0.3 * vel_reward
    return reward


def simulate_tracking():
    """Simulate tracking a reference motion with PD control."""
    print("=" * 60)
    print("Motion Imitation Demo - MimicKit/DeepMimic Style")
    print("=" * 60)

    # Create reference motion
    print("\n1. Creating reference reaching motion...")
    motion = create_reaching_motion(num_frames=100)
    print(f"   Motion duration: {motion.duration:.2f}s")
    print(f"   Degrees of freedom: {motion.positions.shape[1]}")

    # Simulate tracking
    print("\n2. Simulating PD tracking...")
    dt = 0.01
    num_steps = 200
    mass = 1.0  # Simple point mass dynamics

    # Initialize state (with some error)
    current_pos = np.array([0.1, -0.1, 0.05])
    current_vel = np.zeros(3)

    tracking_errors = []
    rewards = []

    for step in range(num_steps):
        t = step * dt

        # Get reference motion
        target_pos, target_vel = motion.get_frame(t)

        # Compute control
        torque = pd_controller(current_pos, target_pos, current_vel, target_vel)

        # Simple physics integration (Euler)
        acceleration = torque / mass
        current_vel += acceleration * dt
        current_pos += current_vel * dt

        # Compute metrics
        error = np.linalg.norm(current_pos - target_pos)
        reward = compute_reward(current_pos, target_pos, current_vel, target_vel)

        tracking_errors.append(error)
        rewards.append(reward)

        # Print progress
        if step % 40 == 0:
            print(f"   Step {step:3d}: error={error:.4f}, reward={reward:.4f}")

    # Results
    print("\n3. Results:")
    print(f"   Mean tracking error: {np.mean(tracking_errors):.4f} rad")
    print(f"   Max tracking error:  {np.max(tracking_errors):.4f} rad")
    print(f"   Mean reward:         {np.mean(rewards):.4f}")
    print(f"   Final reward:        {rewards[-1]:.4f}")

    # Show final state
    print("\n4. Final state:")
    target_pos, target_vel = motion.get_frame(motion.duration - dt)
    print(f"   Target position: {target_pos}")
    print(f"   Current position: {current_pos}")
    print(f"   Position error: {np.linalg.norm(current_pos - target_pos):.4f} rad")

    print("\n" + "=" * 60)
    print("Demo complete!")
    print("\nKey concepts demonstrated:")
    print("  - Motion clip representation with interpolation")
    print("  - PD controller for reference tracking")
    print("  - Exponential reward kernels for imitation")
    print("\nNext steps:")
    print("  - Run 'uv sync' to install full dependencies")
    print("  - Create MuJoCo models for hand-object tasks")
    print("  - Use examples/motion_imitation_demo.py with actual physics")
    print("=" * 60)


if __name__ == "__main__":
    simulate_tracking()
