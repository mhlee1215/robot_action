#!/usr/bin/env python3
"""
EXAMPLE 4: End-Effector (Cartesian) Control
===========================================

This example shows how to control the arm in Cartesian space (x, y, z position)
instead of joint angles.

Hardware: SO-ARM100 Follower arm
Requirements: URDF file from https://github.com/TheRobotStudio/SO-ARM100
"""

import time
from lerobot.model.kinematics import RobotKinematics
from lerobot.processor import RobotAction, RobotObservation, RobotProcessorPipeline
from lerobot.processor.converters import (
    robot_action_observation_to_transition,
    transition_to_robot_action,
)
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
from lerobot.robots.so_follower.robot_kinematic_processor import (
    EEBoundsAndSafety,
    InverseKinematicsEEToJoints,
)

# ============================================================================
# STEP 1: Configure robot
# ============================================================================

config = SO100FollowerConfig(
    port="/dev/tty.usbmodem5AE60822991",
    id="follower_arm",
    use_degrees=True,
)

robot = SO100Follower(config)

# ============================================================================
# STEP 2: Load kinematics model (URDF)
# ============================================================================

# Download URDF from: https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib.urdf
kinematics = RobotKinematics(
    urdf_path="./SO101/so101_new_calib.urdf",  # Update this path!
    target_frame_name="gripper_frame_link",
    joint_names=list(robot.bus.motors.keys()),
)

# ============================================================================
# STEP 3: Create inverse kinematics pipeline
# ============================================================================

# This pipeline converts Cartesian (x, y, z) → joint angles
ee_to_joints = RobotProcessorPipeline[tuple[RobotAction, RobotObservation], RobotAction](
    steps=[
        # Safety checks
        EEBoundsAndSafety(
            end_effector_bounds={
                "min": [-0.3, -0.3, 0.0],  # Min x, y, z (meters)
                "max": [0.3, 0.3, 0.5],    # Max x, y, z (meters)
            },
            max_ee_step_m=0.10,  # Max 10cm movement per step
        ),
        # Inverse kinematics solver
        InverseKinematicsEEToJoints(
            kinematics=kinematics,
            motor_names=list(robot.bus.motors.keys()),
            initial_guess_current_joints=True,  # Use current position as IK seed
        ),
    ],
    to_transition=robot_action_observation_to_transition,
    to_output=transition_to_robot_action,
)

# ============================================================================
# STEP 4: Connect to robot
# ============================================================================

robot.connect()

if not robot.is_connected:
    print("❌ Failed to connect!")
    exit(1)

print("✓ Connected to SO-ARM100")

# ============================================================================
# STEP 5: Move to Cartesian position
# ============================================================================

# Get current state (needed for IK)
current_obs = robot.get_observation()

# Define target end-effector position (in meters)
target_ee_action = {
    "end_effector.x": 0.2,   # 20cm forward
    "end_effector.y": 0.0,   # Centered
    "end_effector.z": 0.3,   # 30cm high
    "gripper.pos": 0.5,      # Half open
}

print("\nTarget end-effector position:")
print(f"  X: {target_ee_action['end_effector.x']:.3f}m")
print(f"  Y: {target_ee_action['end_effector.y']:.3f}m")
print(f"  Z: {target_ee_action['end_effector.z']:.3f}m")

# Convert Cartesian → joint angles using IK
joint_action = ee_to_joints((target_ee_action, current_obs))

print("\nComputed joint angles:")
for key, value in joint_action.items():
    print(f"  {key}: {value:.4f}")

# Send to robot
print("\nMoving to position...")
robot.send_action(joint_action)
time.sleep(5)

# ============================================================================
# STEP 6: Move in a square pattern
# ============================================================================

print("\nMoving in square pattern...")

waypoints = [
    {"x": 0.2, "y": 0.1, "z": 0.3},   # Top-right
    {"x": 0.2, "y": -0.1, "z": 0.3},  # Top-left
    {"x": 0.2, "y": -0.1, "z": 0.2},  # Bottom-left
    {"x": 0.2, "y": 0.1, "z": 0.2},   # Bottom-right
    {"x": 0.2, "y": 0.1, "z": 0.3},   # Back to top-right
]

for i, waypoint in enumerate(waypoints):
    print(f"  Waypoint {i+1}: x={waypoint['x']:.2f}, y={waypoint['y']:.2f}, z={waypoint['z']:.2f}")

    # Get current observation
    current_obs = robot.get_observation()

    # Create EE action
    ee_action = {
        "end_effector.x": waypoint["x"],
        "end_effector.y": waypoint["y"],
        "end_effector.z": waypoint["z"],
        "gripper.pos": 0.5,
    }

    # Convert to joints
    joint_action = ee_to_joints((ee_action, current_obs))

    # Send to robot
    robot.send_action(joint_action)
    time.sleep(2)

# ============================================================================
# Clean up
# ============================================================================

robot.disconnect()
print("\n✓ Done!")

# ============================================================================
# NOTES:
# ============================================================================
#
# 1. Inverse Kinematics (IK) converts Cartesian (x,y,z) → joint angles
#    - Not all Cartesian positions are reachable
#    - IK might fail if position is out of workspace
#
# 2. EEBoundsAndSafety enforces limits:
#    - end_effector_bounds: Min/max xyz
#    - max_ee_step_m: Max movement per timestep (prevents jerky motion)
#
# 3. initial_guess_current_joints=True:
#    - Uses current joint angles as starting point for IK solver
#    - Results in smoother motion
#    - Set to False for more exploration
#
# 4. URDF file is critical:
#    - Must match your actual robot
#    - Download from SO-ARM100 repo
#    - Contains link lengths, joint limits, etc.
#
# 5. For teleoperation in EE space, see tutorial_05_ee_teleoperation.py
