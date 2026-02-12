"""
SO-ARM100 Gymnasium Environment
================================

Complete simulation environment for the SO-ARM100 6-DOF robot arm with gripper.

Features:
- 6-DOF arm (shoulder_pan, shoulder_lift, elbow, wrist_pitch, wrist_roll, gripper)
- Multiple tasks: reaching, pick-and-place
- MuJoCo physics simulation
- LeRobot compatible

Based on the official SO-ARM100 specifications from TheRobotStudio.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces
import mujoco
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Dict, Any, Tuple


class SOARM100Env(gym.Env):
    """
    SO-ARM100 robot arm environment.

    6 DOF arm with parallel gripper for manipulation tasks.
    """

    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 50}

    def __init__(
        self,
        task="reach",
        render_mode: Optional[str] = None,
        max_episode_steps: int = 500,
        reward_type: str = "dense",
    ):
        """
        Initialize SO-ARM100 environment.

        Args:
            task: Task type ("reach", "pick", "place", "pick_and_place")
            render_mode: Rendering mode ("human" or "rgb_array")
            max_episode_steps: Maximum steps per episode
            reward_type: "dense" or "sparse"
        """
        super().__init__()

        self.task = task
        self.render_mode = render_mode
        self.max_episode_steps = max_episode_steps
        self.reward_type = reward_type

        # Load MuJoCo model
        model_path = Path(__file__).parent.parent / "models" / "so_arm100.xml"
        if not model_path.exists():
            model_path = Path(__file__).parent.parent.parent / "models" / "so_arm100.xml"

        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)

        # Get important IDs
        self.ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self.cube_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "cube")
        self.target_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "target")

        # Action space: 6 joint positions + gripper
        self.action_space = spaces.Box(
            low=np.array([-3.14, -1.57, -2.0, -1.57, -3.14, 0.0]),
            high=np.array([3.14, 1.57, 2.0, 1.57, 3.14, 0.04]),
            dtype=np.float32,
        )

        # Observation space: joint positions (6) + joint velocities (6) +
        # ee_pos (3) + target_pos (3) + cube_pos (3) + gripper_state (1)
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(22,),
            dtype=np.float32,
        )

        # Task-specific parameters
        self.target_pos = np.zeros(3)
        self.initial_cube_pos = np.array([0.25, 0, 0.1])
        self.target_zone_pos = np.array([-0.25, 0.25, 0.05])

        self.steps = 0
        self.object_grasped = False

        # Rendering
        if self.render_mode == "rgb_array":
            self.renderer = mujoco.Renderer(self.model, height=480, width=640)

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset the environment."""
        super().reset(seed=seed)

        # Reset simulation
        mujoco.mj_resetData(self.model, self.data)

        # Set initial joint configuration (home position)
        self.data.qpos[:6] = np.array([0, 0.5, -1.0, 0.5, 0, 0.02])

        # Reset cube position
        cube_qpos_idx = 7  # After 6 joint positions + 1 for base
        self.data.qpos[cube_qpos_idx:cube_qpos_idx + 3] = self.initial_cube_pos
        self.data.qpos[cube_qpos_idx + 3:cube_qpos_idx + 7] = np.array([1, 0, 0, 0])  # quaternion

        # Set target position based on task
        if self.task == "reach":
            # Random target in reachable workspace
            angle = self.np_random.uniform(0, 2 * np.pi)
            radius = self.np_random.uniform(0.15, 0.35)
            z = self.np_random.uniform(0.1, 0.4)
            self.target_pos = np.array([
                radius * np.cos(angle),
                radius * np.sin(angle),
                z
            ])
        elif self.task in ["pick", "pick_and_place"]:
            # Target near cube for picking
            self.target_pos = self.initial_cube_pos + np.array([0, 0, 0.05])
        elif self.task == "place":
            # Target at placing zone
            self.target_pos = self.target_zone_pos + np.array([0, 0, 0.1])

        # Update target mocap position
        self.data.mocap_pos[0] = self.target_pos

        # Forward simulation
        mujoco.mj_forward(self.model, self.data)

        self.steps = 0
        self.object_grasped = False

        obs = self._get_obs()
        info = {}

        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step."""
        # Clip action to valid range
        action = np.clip(action, self.action_space.low, self.action_space.high)

        # Set control
        self.data.ctrl[:] = action

        # Step simulation
        mujoco.mj_step(self.model, self.data)

        # Get observation
        obs = self._get_obs()

        # Compute reward
        reward = self._compute_reward()

        # Check termination
        terminated = self._check_success()
        truncated = self.steps >= self.max_episode_steps

        self.steps += 1

        # Info
        info = {
            "is_success": terminated,
            "ee_pos": self._get_ee_pos(),
            "target_pos": self.target_pos,
            "distance": np.linalg.norm(self._get_ee_pos() - self.target_pos),
        }

        return obs, reward, terminated, truncated, info

    def _get_obs(self) -> np.ndarray:
        """Get current observation."""
        # Joint positions and velocities
        joint_pos = self.data.qpos[:6].copy()
        joint_vel = self.data.qvel[:6].copy()

        # End-effector position
        ee_pos = self._get_ee_pos()

        # Target position
        target_pos = self.target_pos.copy()

        # Cube position
        cube_pos = self._get_cube_pos()

        # Gripper state (0 = closed, 1 = open)
        gripper_state = np.array([self.data.qpos[5]])

        obs = np.concatenate([
            joint_pos,          # 6
            joint_vel,          # 6
            ee_pos,             # 3
            target_pos,         # 3
            cube_pos,           # 3
            gripper_state,      # 1
        ])

        return obs.astype(np.float32)

    def _get_ee_pos(self) -> np.ndarray:
        """Get end-effector position."""
        return self.data.site_xpos[self.ee_site_id].copy()

    def _get_cube_pos(self) -> np.ndarray:
        """Get cube position."""
        cube_body_idx = self.cube_body_id
        return self.data.xpos[cube_body_idx].copy()

    def _compute_reward(self) -> float:
        """Compute reward based on task."""
        ee_pos = self._get_ee_pos()
        cube_pos = self._get_cube_pos()

        if self.task == "reach":
            # Distance to target
            distance = np.linalg.norm(ee_pos - self.target_pos)

            if self.reward_type == "dense":
                reward = -distance
                # Bonus for reaching
                if distance < 0.05:
                    reward += 10.0
            else:  # sparse
                reward = 1.0 if distance < 0.05 else 0.0

            # Small penalty for large actions
            reward -= 0.001 * np.sum(self.data.ctrl ** 2)

        elif self.task == "pick":
            # Encourage reaching cube and grasping
            distance_to_cube = np.linalg.norm(ee_pos - cube_pos)

            reward = -distance_to_cube

            # Check if grasping
            gripper_closed = self.data.qpos[5] < 0.01
            if distance_to_cube < 0.05 and gripper_closed:
                reward += 5.0
                self.object_grasped = True

            # Bonus for lifting cube
            if cube_pos[2] > 0.15:
                reward += 10.0

        elif self.task == "pick_and_place":
            # Two-stage task
            distance_to_cube = np.linalg.norm(ee_pos - cube_pos)
            distance_to_zone = np.linalg.norm(cube_pos[:2] - self.target_zone_pos[:2])

            if not self.object_grasped:
                # Phase 1: Pick up cube
                reward = -distance_to_cube
                gripper_closed = self.data.qpos[5] < 0.01
                if distance_to_cube < 0.05 and gripper_closed:
                    reward += 5.0
                    self.object_grasped = True
            else:
                # Phase 2: Place cube in target zone
                reward = -distance_to_zone
                if distance_to_zone < 0.08:
                    reward += 20.0

        else:
            reward = 0.0

        return reward

    def _check_success(self) -> bool:
        """Check if task is successfully completed."""
        ee_pos = self._get_ee_pos()
        cube_pos = self._get_cube_pos()

        if self.task == "reach":
            distance = np.linalg.norm(ee_pos - self.target_pos)
            return distance < 0.03

        elif self.task == "pick":
            # Successfully lifted cube
            return cube_pos[2] > 0.15 and self.object_grasped

        elif self.task == "pick_and_place":
            # Cube in target zone
            distance_to_zone = np.linalg.norm(cube_pos[:2] - self.target_zone_pos[:2])
            return distance_to_zone < 0.08 and cube_pos[2] < 0.12

        return False

    def render(self):
        """Render the environment."""
        if self.render_mode == "rgb_array":
            self.renderer.update_scene(self.data)
            return self.renderer.render()
        return None

    def close(self):
        """Clean up resources."""
        if hasattr(self, 'renderer'):
            self.renderer.close()


# Convenience functions to create specific task environments
def make_reach_env(**kwargs):
    """Create reaching task environment."""
    return SOARM100Env(task="reach", **kwargs)


def make_pick_env(**kwargs):
    """Create picking task environment."""
    return SOARM100Env(task="pick", **kwargs)


def make_pick_and_place_env(**kwargs):
    """Create pick-and-place task environment."""
    return SOARM100Env(task="pick_and_place", **kwargs)


# Register environments with Gymnasium
try:
    gym.register(
        id="SOARM100-Reach-v0",
        entry_point="so_arm100_env:make_reach_env",
        max_episode_steps=500,
    )
    gym.register(
        id="SOARM100-Pick-v0",
        entry_point="so_arm100_env:make_pick_env",
        max_episode_steps=500,
    )
    gym.register(
        id="SOARM100-PickPlace-v0",
        entry_point="so_arm100_env:make_pick_and_place_env",
        max_episode_steps=500,
    )
except gym.error.Error:
    # Already registered
    pass
