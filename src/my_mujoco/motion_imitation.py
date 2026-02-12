"""
Motion imitation utilities for learning from reference motions.

Inspired by MimicKit and similar motion imitation frameworks.
Useful for learning natural hand movements from demonstrations.
"""

import numpy as np
from scipy.spatial.transform import Rotation


class MotionClip:
    """Container for motion capture data."""

    def __init__(self, joint_positions, joint_velocities, timestep=0.01):
        """
        Initialize a motion clip.

        Args:
            joint_positions: Array of shape (T, n_joints, 3) or (T, n_dof)
            joint_velocities: Array of shape (T, n_joints, 3) or (T, n_dof)
            timestep: Time between frames in seconds
        """
        self.joint_positions = np.array(joint_positions)
        self.joint_velocities = np.array(joint_velocities)
        self.timestep = timestep
        self.num_frames = len(joint_positions)
        self.duration = self.num_frames * timestep

    def get_frame(self, time):
        """
        Get motion data at a specific time (with interpolation).

        Args:
            time: Time in seconds

        Returns:
            positions, velocities at the given time
        """
        # Clamp time to clip duration
        time = np.clip(time, 0, self.duration - self.timestep)

        # Find frame indices for interpolation
        frame_idx = time / self.timestep
        idx0 = int(np.floor(frame_idx))
        idx1 = min(idx0 + 1, self.num_frames - 1)
        alpha = frame_idx - idx0

        # Linear interpolation
        pos = (1 - alpha) * self.joint_positions[idx0] + alpha * self.joint_positions[idx1]
        vel = (1 - alpha) * self.joint_velocities[idx0] + alpha * self.joint_velocities[idx1]

        return pos, vel


def compute_imitation_reward(current_pose, target_pose, current_vel, target_vel,
                             pos_weight=0.65, vel_weight=0.1, end_eff_weight=0.25):
    """
    Compute imitation reward based on pose and velocity matching.

    Based on motion imitation reward formulations from DeepMimic and similar work.

    Args:
        current_pose: Current joint positions
        target_pose: Target joint positions from reference motion
        current_vel: Current joint velocities
        target_vel: Target joint velocities
        pos_weight: Weight for position matching
        vel_weight: Weight for velocity matching
        end_eff_weight: Weight for end-effector matching

    Returns:
        reward: Scalar reward value (0-1)
    """
    # Position reward (exponential kernel)
    pos_diff = np.sum((current_pose - target_pose) ** 2)
    pos_reward = np.exp(-2.0 * pos_diff)

    # Velocity reward
    vel_diff = np.sum((current_vel - target_vel) ** 2)
    vel_reward = np.exp(-0.1 * vel_diff)

    # Combine rewards
    reward = pos_weight * pos_reward + vel_weight * vel_reward

    return reward


def compute_pose_distance(pose1, pose2, joint_weights=None):
    """
    Compute weighted distance between two poses.

    Args:
        pose1: First pose (joint angles or positions)
        pose2: Second pose
        joint_weights: Optional weights for each joint (defaults to uniform)

    Returns:
        Weighted distance between poses
    """
    if joint_weights is None:
        joint_weights = np.ones(len(pose1))

    diff = pose1 - pose2
    weighted_dist = np.sqrt(np.sum(joint_weights * diff ** 2))

    return weighted_dist


class ImitationController:
    """
    PD controller for tracking reference motions.

    Useful for bootstrapping imitation learning.
    """

    def __init__(self, kp, kd, action_scale=1.0):
        """
        Initialize PD controller.

        Args:
            kp: Proportional gains (per joint)
            kd: Derivative gains (per joint)
            action_scale: Scale factor for output actions
        """
        self.kp = np.array(kp)
        self.kd = np.array(kd)
        self.action_scale = action_scale

    def compute_action(self, current_pos, target_pos, current_vel, target_vel):
        """
        Compute control action to track target pose.

        Args:
            current_pos: Current joint positions
            target_pos: Target joint positions
            current_vel: Current joint velocities
            target_vel: Target joint velocities

        Returns:
            Control action (torques or position commands)
        """
        pos_error = target_pos - current_pos
        vel_error = target_vel - current_vel

        action = self.kp * pos_error + self.kd * vel_error
        action = np.clip(action * self.action_scale, -1, 1)

        return action


def load_motion_from_file(filepath):
    """
    Load motion data from file.

    Args:
        filepath: Path to motion file (numpy .npz format)

    Returns:
        MotionClip object

    Expected file format:
        - joint_positions: (T, n_dof) array
        - joint_velocities: (T, n_dof) array
        - timestep: scalar
    """
    data = np.load(filepath)
    return MotionClip(
        joint_positions=data['joint_positions'],
        joint_velocities=data['joint_velocities'],
        timestep=data.get('timestep', 0.01)
    )


def save_motion_to_file(motion_clip, filepath):
    """
    Save motion data to file.

    Args:
        motion_clip: MotionClip object
        filepath: Output file path (.npz format)
    """
    np.savez(
        filepath,
        joint_positions=motion_clip.joint_positions,
        joint_velocities=motion_clip.joint_velocities,
        timestep=motion_clip.timestep
    )
