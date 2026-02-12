"""
Basic environment wrapper for MuJoCo hand-object interaction tasks.
"""

import numpy as np
from dm_control import mujoco
from dm_control.rl import control


class HandObjectEnv:
    """Base environment for hand-object interaction tasks."""

    def __init__(self, model_path: str, action_repeat: int = 1):
        """
        Initialize the hand-object environment.

        Args:
            model_path: Path to MuJoCo XML model file
            action_repeat: Number of times to repeat each action
        """
        self.model_path = model_path
        self.action_repeat = action_repeat

        # Load MuJoCo model
        self.physics = mujoco.Physics.from_xml_path(model_path)

    def reset(self):
        """Reset the environment to initial state."""
        self.physics.reset()
        return self._get_obs()

    def step(self, action):
        """
        Take a step in the environment.

        Args:
            action: Action to take (numpy array)

        Returns:
            observation, reward, done, info
        """
        # Apply action for action_repeat steps
        for _ in range(self.action_repeat):
            self.physics.set_control(action)
            self.physics.step()

        obs = self._get_obs()
        reward = self._compute_reward()
        done = self._check_done()
        info = {}

        return obs, reward, done, info

    def _get_obs(self):
        """Get current observation from the environment."""
        # Combine joint positions and velocities
        qpos = self.physics.data.qpos.copy()
        qvel = self.physics.data.qvel.copy()
        return np.concatenate([qpos, qvel])

    def _compute_reward(self):
        """Compute reward for current state."""
        # Override this in specific task implementations
        return 0.0

    def _check_done(self):
        """Check if episode is done."""
        # Override this in specific task implementations
        return False

    def render(self, camera_id=0, width=640, height=480):
        """
        Render the current state.

        Args:
            camera_id: ID of the camera to render from
            width: Width of rendered image
            height: Height of rendered image

        Returns:
            RGB image as numpy array
        """
        return self.physics.render(camera_id=camera_id, width=width, height=height)
