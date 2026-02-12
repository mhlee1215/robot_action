"""
Comprehensive motion imitation demo with visualization.

Demonstrates MimicKit/DeepMimic-style motion imitation with:
- Motion tracking visualization
- Reward curves
- Joint trajectory plots
- Error analysis

No dependencies required - uses only standard library + matplotlib.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import os


class MotionClip:
    """Motion clip with temporal interpolation."""

    def __init__(self, positions, velocities, dt=0.01):
        self.positions = np.array(positions)
        self.velocities = np.array(velocities)
        self.dt = dt
        self.num_frames = len(positions)
        self.duration = self.num_frames * dt
        self.num_dof = positions.shape[1]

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


def create_complex_motion(num_frames=200, num_dof=5):
    """
    Create a complex reaching and grasping motion.

    Simulates a 5-DOF hand: shoulder, elbow, wrist, finger1, finger2
    """
    t = np.linspace(0, 2, num_frames)

    positions = np.zeros((num_frames, num_dof))
    velocities = np.zeros((num_frames, num_dof))

    # Phase 1: Reaching (t < 1.0)
    # Phase 2: Grasping (t >= 1.0)

    for i in range(num_frames):
        time = t[i]

        if time < 1.0:  # Reaching phase
            # Shoulder: reach forward
            positions[i, 0] = 0.9 * np.sin(np.pi * time / 2)
            velocities[i, 0] = 0.9 * (np.pi / 2) * np.cos(np.pi * time / 2)

            # Elbow: bend
            positions[i, 1] = -1.4 * time
            velocities[i, 1] = -1.4

            # Wrist: slight extension
            positions[i, 2] = 0.4 * np.sin(np.pi * time)
            velocities[i, 2] = 0.4 * np.pi * np.cos(np.pi * time)

            # Fingers: open
            positions[i, 3] = 0.2 * (1 - time)
            positions[i, 4] = 0.2 * (1 - time)
            velocities[i, 3] = -0.2
            velocities[i, 4] = -0.2

        else:  # Grasping phase
            phase_time = time - 1.0

            # Hold position
            positions[i, 0] = 0.9
            positions[i, 1] = -1.4
            positions[i, 2] = 0.0
            velocities[i, 0] = 0.0
            velocities[i, 1] = 0.0
            velocities[i, 2] = 0.0

            # Close fingers
            grasp_progress = min(1.0, phase_time / 0.5)
            positions[i, 3] = -0.8 * grasp_progress
            positions[i, 4] = -0.8 * grasp_progress
            if phase_time < 0.5:
                velocities[i, 3] = -0.8 / 0.5
                velocities[i, 4] = -0.8 / 0.5
            else:
                velocities[i, 3] = 0.0
                velocities[i, 4] = 0.0

    return MotionClip(positions, velocities)


def pd_controller(current_pos, target_pos, current_vel, target_vel, kp=100, kd=10):
    """PD controller for motion tracking."""
    pos_error = target_pos - current_pos
    vel_error = target_vel - current_vel
    torque = kp * pos_error + kd * vel_error
    return torque


def compute_reward(current_pos, target_pos, current_vel, target_vel):
    """Compute imitation reward with exponential kernels."""
    pos_diff = np.sum((current_pos - target_pos) ** 2)
    vel_diff = np.sum((current_vel - target_vel) ** 2)

    pos_reward = np.exp(-2.0 * pos_diff)
    vel_reward = np.exp(-0.1 * vel_diff)

    return 0.7 * pos_reward + 0.3 * vel_reward


def simulate_tracking(motion_clip, num_steps=400, noise_level=0.05):
    """
    Simulate motion tracking with visualization data collection.

    Args:
        motion_clip: Reference motion
        num_steps: Number of simulation steps
        noise_level: Amount of noise to add (for realism)

    Returns:
        Dictionary with tracking data
    """
    dt = 0.01
    mass = 1.0

    # Initialize state with some error
    current_pos = motion_clip.positions[0] + np.random.randn(motion_clip.num_dof) * 0.1
    current_vel = np.zeros(motion_clip.num_dof)

    # Storage
    times = []
    positions_actual = []
    positions_target = []
    velocities_actual = []
    velocities_target = []
    errors = []
    rewards = []
    torques = []

    print("\nSimulating motion tracking...")
    for step in range(num_steps):
        t = step * dt

        # Get reference
        target_pos, target_vel = motion_clip.get_frame(t)

        # Add some process noise
        current_pos += np.random.randn(motion_clip.num_dof) * noise_level * dt

        # Compute control
        torque = pd_controller(current_pos, target_pos, current_vel, target_vel)

        # Physics integration
        acceleration = torque / mass
        current_vel += acceleration * dt
        current_pos += current_vel * dt

        # Compute metrics
        error = np.linalg.norm(current_pos - target_pos)
        reward = compute_reward(current_pos, target_pos, current_vel, target_vel)

        # Store data
        times.append(t)
        positions_actual.append(current_pos.copy())
        positions_target.append(target_pos.copy())
        velocities_actual.append(current_vel.copy())
        velocities_target.append(target_vel.copy())
        errors.append(error)
        rewards.append(reward)
        torques.append(torque.copy())

        if step % 80 == 0:
            print(f"  Step {step:3d}/{num_steps}: error={error:.4f}, reward={reward:.4f}")

    return {
        'times': np.array(times),
        'positions_actual': np.array(positions_actual),
        'positions_target': np.array(positions_target),
        'velocities_actual': np.array(velocities_actual),
        'velocities_target': np.array(velocities_target),
        'errors': np.array(errors),
        'rewards': np.array(rewards),
        'torques': np.array(torques),
    }


def visualize_results(data, motion_clip, save_dir='demo_output'):
    """
    Create comprehensive visualizations of tracking results.

    Args:
        data: Dictionary from simulate_tracking()
        motion_clip: Reference motion clip
        save_dir: Directory to save plots
    """
    os.makedirs(save_dir, exist_ok=True)

    joint_names = ['Shoulder', 'Elbow', 'Wrist', 'Finger 1', 'Finger 2']

    print("\nGenerating visualizations...")

    # Figure 1: Joint Trajectories
    fig1, axes = plt.subplots(motion_clip.num_dof, 1, figsize=(12, 10))
    fig1.suptitle('Joint Trajectories: Target vs Actual', fontsize=14, fontweight='bold')

    for i in range(motion_clip.num_dof):
        ax = axes[i] if motion_clip.num_dof > 1 else axes
        ax.plot(data['times'], data['positions_target'][:, i], 'b-', label='Target', linewidth=2)
        ax.plot(data['times'], data['positions_actual'][:, i], 'r--', label='Actual', linewidth=1.5, alpha=0.8)
        ax.set_ylabel(f'{joint_names[i]}\n(rad)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right')

        # Highlight reaching vs grasping phase
        ax.axvline(x=2.0, color='gray', linestyle=':', alpha=0.5)
        if i == 0:
            ax.text(1.0, ax.get_ylim()[1] * 0.9, 'Reaching', ha='center', fontsize=9, style='italic')
            ax.text(3.0, ax.get_ylim()[1] * 0.9, 'Grasping', ha='center', fontsize=9, style='italic')

    axes[-1].set_xlabel('Time (s)', fontsize=11)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/1_joint_trajectories.png', dpi=150)
    print(f"  ✓ Saved: {save_dir}/1_joint_trajectories.png")

    # Figure 2: Tracking Error and Reward
    fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    fig2.suptitle('Tracking Performance', fontsize=14, fontweight='bold')

    ax1.plot(data['times'], data['errors'], 'r-', linewidth=2)
    ax1.set_ylabel('Tracking Error (rad)', fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.axhline(y=np.mean(data['errors']), color='orange', linestyle='--',
                label=f'Mean: {np.mean(data["errors"]):.4f}')
    ax1.legend()
    ax1.axvline(x=2.0, color='gray', linestyle=':', alpha=0.5)

    ax2.plot(data['times'], data['rewards'], 'g-', linewidth=2)
    ax2.set_ylabel('Reward', fontsize=11)
    ax2.set_xlabel('Time (s)', fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=np.mean(data['rewards']), color='blue', linestyle='--',
                label=f'Mean: {np.mean(data["rewards"]):.4f}')
    ax2.legend()
    ax2.axvline(x=2.0, color='gray', linestyle=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/2_performance_metrics.png', dpi=150)
    print(f"  ✓ Saved: {save_dir}/2_performance_metrics.png")

    # Figure 3: Control Torques
    fig3, axes = plt.subplots(motion_clip.num_dof, 1, figsize=(12, 10))
    fig3.suptitle('Control Torques', fontsize=14, fontweight='bold')

    for i in range(motion_clip.num_dof):
        ax = axes[i] if motion_clip.num_dof > 1 else axes
        ax.plot(data['times'], data['torques'][:, i], linewidth=1.5)
        ax.set_ylabel(f'{joint_names[i]}\n(N⋅m)', fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.axvline(x=2.0, color='gray', linestyle=':', alpha=0.5)

    axes[-1].set_xlabel('Time (s)', fontsize=11)
    plt.tight_layout()
    plt.savefig(f'{save_dir}/3_control_torques.png', dpi=150)
    print(f"  ✓ Saved: {save_dir}/3_control_torques.png")

    # Figure 4: Phase Space (Position vs Velocity) for first joint
    fig4, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig4.suptitle('Phase Space Analysis (Selected Joints)', fontsize=14, fontweight='bold')

    joints_to_plot = [0, 1, 3, 4]  # Shoulder, Elbow, Finger1, Finger2
    for idx, joint_idx in enumerate(joints_to_plot):
        ax = axes[idx // 2, idx % 2]

        # Plot phase space
        ax.plot(data['positions_target'][:, joint_idx], data['velocities_target'][:, joint_idx],
                'b-', label='Target', linewidth=2, alpha=0.7)
        ax.plot(data['positions_actual'][:, joint_idx], data['velocities_actual'][:, joint_idx],
                'r--', label='Actual', linewidth=1.5, alpha=0.7)

        # Mark start and end
        ax.plot(data['positions_target'][0, joint_idx], data['velocities_target'][0, joint_idx],
                'go', markersize=10, label='Start')
        ax.plot(data['positions_target'][-1, joint_idx], data['velocities_target'][-1, joint_idx],
                'ro', markersize=10, label='End')

        ax.set_xlabel(f'{joint_names[joint_idx]} Position (rad)', fontsize=10)
        ax.set_ylabel(f'{joint_names[joint_idx]} Velocity (rad/s)', fontsize=10)
        ax.set_title(joint_names[joint_idx], fontsize=11)
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/4_phase_space.png', dpi=150)
    print(f"  ✓ Saved: {save_dir}/4_phase_space.png")

    # Figure 5: Summary Statistics
    fig5, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig5.suptitle('Summary Statistics', fontsize=14, fontweight='bold')

    # Error histogram
    axes[0, 0].hist(data['errors'], bins=30, color='red', alpha=0.7, edgecolor='black')
    axes[0, 0].axvline(np.mean(data['errors']), color='blue', linestyle='--',
                       linewidth=2, label=f'Mean: {np.mean(data["errors"]):.4f}')
    axes[0, 0].set_xlabel('Tracking Error (rad)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].set_title('Error Distribution')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)

    # Reward histogram
    axes[0, 1].hist(data['rewards'], bins=30, color='green', alpha=0.7, edgecolor='black')
    axes[0, 1].axvline(np.mean(data['rewards']), color='blue', linestyle='--',
                       linewidth=2, label=f'Mean: {np.mean(data["rewards"]):.4f}')
    axes[0, 1].set_xlabel('Reward')
    axes[0, 1].set_ylabel('Frequency')
    axes[0, 1].set_title('Reward Distribution')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    # Per-joint error
    joint_errors = np.mean(np.abs(data['positions_actual'] - data['positions_target']), axis=0)
    axes[1, 0].bar(range(motion_clip.num_dof), joint_errors, color='purple', alpha=0.7)
    axes[1, 0].set_xticks(range(motion_clip.num_dof))
    axes[1, 0].set_xticklabels(joint_names, rotation=45)
    axes[1, 0].set_ylabel('Mean Absolute Error (rad)')
    axes[1, 0].set_title('Per-Joint Tracking Error')
    axes[1, 0].grid(True, alpha=0.3, axis='y')

    # Cumulative reward
    cumulative_reward = np.cumsum(data['rewards'])
    axes[1, 1].plot(data['times'], cumulative_reward, linewidth=2, color='darkgreen')
    axes[1, 1].set_xlabel('Time (s)')
    axes[1, 1].set_ylabel('Cumulative Reward')
    axes[1, 1].set_title('Cumulative Reward Over Time')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].axvline(x=2.0, color='gray', linestyle=':', alpha=0.5)

    plt.tight_layout()
    plt.savefig(f'{save_dir}/5_summary_statistics.png', dpi=150)
    print(f"  ✓ Saved: {save_dir}/5_summary_statistics.png")

    plt.close('all')


def print_results_summary(data):
    """Print detailed results summary."""
    print("\n" + "=" * 70)
    print("TRACKING RESULTS SUMMARY")
    print("=" * 70)

    print("\nPerformance Metrics:")
    print(f"  Mean Tracking Error:     {np.mean(data['errors']):.6f} rad")
    print(f"  Std Tracking Error:      {np.std(data['errors']):.6f} rad")
    print(f"  Max Tracking Error:      {np.max(data['errors']):.6f} rad")
    print(f"  Min Tracking Error:      {np.min(data['errors']):.6f} rad")

    print(f"\n  Mean Reward:             {np.mean(data['rewards']):.6f}")
    print(f"  Std Reward:              {np.std(data['rewards']):.6f}")
    print(f"  Min Reward:              {np.min(data['rewards']):.6f}")
    print(f"  Max Reward:              {np.max(data['rewards']):.6f}")
    print(f"  Final Reward:            {data['rewards'][-1]:.6f}")

    print(f"\n  Total Cumulative Reward: {np.sum(data['rewards']):.2f}")

    # Phase analysis
    reaching_phase = data['times'] < 2.0
    grasping_phase = ~reaching_phase

    print("\nPhase Analysis:")
    print(f"  Reaching Phase Error:    {np.mean(data['errors'][reaching_phase]):.6f} rad")
    print(f"  Grasping Phase Error:    {np.mean(data['errors'][grasping_phase]):.6f} rad")
    print(f"  Reaching Phase Reward:   {np.mean(data['rewards'][reaching_phase]):.6f}")
    print(f"  Grasping Phase Reward:   {np.mean(data['rewards'][grasping_phase]):.6f}")

    print("\n" + "=" * 70)


def main():
    """Main demo function."""
    print("=" * 70)
    print("MOTION IMITATION DEMO WITH VISUALIZATION")
    print("MimicKit/DeepMimic Style")
    print("=" * 70)

    # Create motion
    print("\n1. Creating reference motion (reaching + grasping)...")
    motion = create_complex_motion(num_frames=200, num_dof=5)
    print(f"   Duration: {motion.duration:.2f}s")
    print(f"   DOF: {motion.num_dof}")
    print(f"   Phases: Reaching (0-2s), Grasping (2-4s)")

    # Simulate tracking
    print("\n2. Simulating PD tracking...")
    data = simulate_tracking(motion, num_steps=400, noise_level=0.02)

    # Print results
    print_results_summary(data)

    # Create visualizations
    print("\n3. Creating visualizations...")
    visualize_results(data, motion, save_dir='demo_output')

    print("\n" + "=" * 70)
    print("DEMO COMPLETE!")
    print("=" * 70)
    print("\nGenerated files in 'demo_output/':")
    print("  1. 1_joint_trajectories.png    - Target vs actual joint positions")
    print("  2. 2_performance_metrics.png   - Error and reward over time")
    print("  3. 3_control_torques.png       - Applied control signals")
    print("  4. 4_phase_space.png           - Phase space analysis")
    print("  5. 5_summary_statistics.png    - Statistical summary")
    print("\nKey Concepts Demonstrated:")
    print("  ✓ Motion clip representation with temporal interpolation")
    print("  ✓ PD controller for reference motion tracking")
    print("  ✓ Exponential reward kernels (DeepMimic style)")
    print("  ✓ Complex multi-phase motion (reaching + grasping)")
    print("  ✓ Comprehensive performance analysis")
    print("=" * 70)


if __name__ == "__main__":
    main()
