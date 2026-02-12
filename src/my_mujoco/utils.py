"""
Utilities for hand-object interaction tasks.
"""

import numpy as np


def compute_distance(pos1, pos2):
    """
    Compute Euclidean distance between two positions.

    Args:
        pos1: First position (x, y, z)
        pos2: Second position (x, y, z)

    Returns:
        Euclidean distance
    """
    return np.linalg.norm(np.array(pos1) - np.array(pos2))


def compute_grasp_quality(finger_contacts, object_contact):
    """
    Compute grasp quality based on finger contacts.

    Args:
        finger_contacts: List of finger contact positions
        object_contact: Object contact state

    Returns:
        Grasp quality score (0-1)
    """
    if not object_contact:
        return 0.0

    num_contacts = len(finger_contacts)
    return min(1.0, num_contacts / 3.0)  # Assume 3+ contacts is good


def quaternion_to_rotation_matrix(quat):
    """
    Convert quaternion to rotation matrix.

    Args:
        quat: Quaternion [w, x, y, z]

    Returns:
        3x3 rotation matrix
    """
    w, x, y, z = quat
    return np.array([
        [1 - 2*y*y - 2*z*z, 2*x*y - 2*w*z, 2*x*z + 2*w*y],
        [2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
        [2*x*z - 2*w*y, 2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y]
    ])
