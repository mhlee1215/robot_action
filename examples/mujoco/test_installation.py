"""
Simple example demonstrating dm_control with a basic hand model.

This example shows how to:
1. Load a MuJoCo model
2. Run a simple simulation
3. Visualize the results
"""

from dm_control import mujoco
from dm_control.suite import humanoid_CMU
import numpy as np
import matplotlib.pyplot as plt


def test_dm_control():
    """Test basic dm_control functionality."""
    print("Testing dm_control installation...")

    # Load a simple environment from dm_control suite
    env = humanoid_CMU.stand()

    # Reset the environment
    time_step = env.reset()
    print(f"Observation shape: {time_step.observation['position'].shape}")

    # Run a few steps
    print("\nRunning 100 steps with random actions...")
    for i in range(100):
        action = np.random.uniform(-1, 1, env.action_spec().shape)
        time_step = env.step(action)

        if i % 20 == 0:
            print(f"Step {i}: reward = {time_step.reward:.4f}")

    print("\nTest completed successfully!")


def render_demo():
    """Render and save a visualization."""
    print("\nRendering visualization...")

    # Create environment
    env = humanoid_CMU.stand()
    time_step = env.reset()

    # Collect frames
    frames = []
    for _ in range(50):
        action = np.random.uniform(-0.1, 0.1, env.action_spec().shape)
        time_step = env.step(action)

        # Render frame
        frame = env.physics.render(camera_id=0, width=320, height=240)
        frames.append(frame)

    # Display first and last frame
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(frames[0])
    axes[0].set_title("First Frame")
    axes[0].axis('off')

    axes[1].imshow(frames[-1])
    axes[1].set_title("Last Frame")
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig('demo_visualization.png')
    print("Saved visualization to demo_visualization.png")


if __name__ == "__main__":
    test_dm_control()
    render_demo()
