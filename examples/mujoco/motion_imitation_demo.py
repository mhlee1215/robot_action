"""
Example: Motion imitation for hand manipulation.

Demonstrates how to:
1. Load reference motion data
2. Track reference motions with a PD controller
3. Compute imitation rewards
4. Train a policy to imitate the reference motion

Inspired by frameworks like MimicKit and DeepMimic.

NOTE: Run 'uv sync' first to install dependencies.
"""

import sys
import os

# Add src to path for local imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

try:
    import numpy as np
    from my_mujoco.environment import HandObjectEnv
    from my_mujoco.motion_imitation import (
        MotionClip,
        ImitationController,
        compute_imitation_reward,
        save_motion_to_file
    )
except ImportError as e:
    print("=" * 60)
    print("ERROR: Missing dependencies")
    print("=" * 60)
    print(f"\n{e}\n")
    print("Please install dependencies first:")
    print("  uv sync")
    print("\nOr run the standalone demo instead:")
    print("  python3 examples/simple_imitation_demo.py")
    print("=" * 60)
    sys.exit(1)


def create_sample_motion(num_frames=100, num_dof=20):
    """
    Create a simple reference motion for testing.

    In practice, you would load this from motion capture data or demonstrations.

    Args:
        num_frames: Number of frames in the motion
        num_dof: Number of degrees of freedom

    Returns:
        MotionClip object
    """
    # Create a simple sinusoidal motion
    t = np.linspace(0, 2 * np.pi, num_frames)
    joint_positions = np.zeros((num_frames, num_dof))
    joint_velocities = np.zeros((num_frames, num_dof))

    for i in range(num_dof):
        # Different frequency and phase for each joint
        freq = 1.0 + 0.1 * i
        phase = 0.2 * i
        joint_positions[:, i] = 0.3 * np.sin(freq * t + phase)
        joint_velocities[:, i] = 0.3 * freq * np.cos(freq * t + phase)

    return MotionClip(joint_positions, joint_velocities, timestep=0.01)


def test_pd_tracking(env, motion_clip, num_steps=200):
    """
    Test PD controller for tracking reference motion.

    Args:
        env: HandObjectEnv instance
        motion_clip: MotionClip with reference motion
        num_steps: Number of simulation steps

    Returns:
        Tracking error statistics
    """
    # Create PD controller
    kp = np.ones(env.physics.model.nu) * 100.0  # Proportional gains
    kd = np.ones(env.physics.model.nu) * 10.0   # Derivative gains
    controller = ImitationController(kp, kd, action_scale=1.0)

    # Reset environment
    env.reset()
    errors = []

    print("Testing PD tracking...")
    for step in range(num_steps):
        # Get reference motion at current time
        time = step * env.physics.timestep
        target_pos, target_vel = motion_clip.get_frame(time)

        # Get current state
        current_pos = env.physics.data.qpos[:len(target_pos)]
        current_vel = env.physics.data.qvel[:len(target_vel)]

        # Compute control action
        action = controller.compute_action(current_pos, target_pos, current_vel, target_vel)

        # Step environment
        env.step(action)

        # Track error
        error = np.linalg.norm(current_pos - target_pos)
        errors.append(error)

        if step % 50 == 0:
            print(f"Step {step}: tracking error = {error:.4f}")

    mean_error = np.mean(errors)
    max_error = np.max(errors)
    print("\nTracking results:")
    print(f"  Mean error: {mean_error:.4f}")
    print(f"  Max error: {max_error:.4f}")

    return errors


def train_imitation_policy(env, motion_clip, num_episodes=50):
    """
    Simple training loop for learning to imitate a reference motion.

    Args:
        env: HandObjectEnv instance
        motion_clip: MotionClip with reference motion
        num_episodes: Number of training episodes

    Returns:
        Training statistics
    """
    import torch
    import torch.nn as nn

    # Simple policy network
    obs_dim = len(env.reset())
    act_dim = env.physics.model.nu

    policy = nn.Sequential(
        nn.Linear(obs_dim, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, act_dim),
        nn.Tanh()
    )

    # optimizer = torch.optim.Adam(policy.parameters(), lr=3e-4)

    print("\nTraining imitation policy...")
    print("(Note: This is a simplified demo. Use proper RL libraries for production.)")

    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = 0.0

        # Random starting time in the motion clip
        start_time = np.random.uniform(0, motion_clip.duration * 0.5)

        for step in range(200):
            # Get reference motion
            time = start_time + step * env.physics.timestep
            target_pos, target_vel = motion_clip.get_frame(time)

            # Get current state
            current_pos = env.physics.data.qpos[:len(target_pos)]
            current_vel = env.physics.data.qvel[:len(target_vel)]

            # Get action from policy
            obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
            action = policy(obs_tensor).squeeze(0).detach().numpy()

            # Step environment
            obs, _, done, _ = env.step(action)

            # Compute imitation reward
            reward = compute_imitation_reward(current_pos, target_pos, current_vel, target_vel)
            episode_reward += reward

            if done:
                break

        # Log progress
        if episode % 10 == 0:
            print(f"Episode {episode}: reward = {episode_reward:.2f}")

        # Simple policy update (behavior cloning style)
        # In practice, use proper RL algorithms like PPO or SAC
        # Commented out to avoid unused variable warning
        # if episode > 0:
        #     obs_tensor = torch.FloatTensor(np.array(obs_list))
        #     optimizer.zero_grad()
        #     ... (implement actual training logic)

    return policy


def main():
    """Main function."""
    # TODO: Replace with your actual model path
    model_path = "models/hand_object.xml"

    print("Creating sample reference motion...")
    motion_clip = create_sample_motion(num_frames=100, num_dof=20)

    # Save motion for later use
    save_motion_to_file(motion_clip, "reference_motion.npz")
    print("Saved reference motion to reference_motion.npz")

    print("\nTo test with actual environment:")
    print("1. Create a MuJoCo model at", model_path)
    print("2. Uncomment the code below")

    # Uncomment when you have a model:
    # env = HandObjectEnv(model_path)
    # test_pd_tracking(env, motion_clip)
    # train_imitation_policy(env, motion_clip)


if __name__ == "__main__":
    main()
