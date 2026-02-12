#!/usr/bin/env python3
"""
EXAMPLE 2: Controlling SO-ARM100 - Send Goal Positions
=======================================================

This example shows how to send goal positions to your SO-ARM100 follower arm.

Hardware: SO-ARM100 Follower arm (with torque enabled)
"""

import time
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

# ============================================================================
# STEP 1: Configure and connect
# ============================================================================

config = SO100FollowerConfig(
    port="/dev/tty.usbmodem5AE60822991",
    id="my_robot_arm",
    use_degrees=True,
)

robot = SO100Follower(config)
robot.connect()

if not robot.is_connected:
    print("❌ Failed to connect!")
    exit(1)

print("✓ Connected to SO-ARM100")

# ============================================================================
# STEP 2: Read current position
# ============================================================================

current_obs = robot.get_observation()
print("\nCurrent positions:")
for key, value in current_obs.items():
    print(f"  {key}: {value:.4f}")

# ============================================================================
# STEP 3: Create a goal action (target positions)
# ============================================================================

# Actions are dictionaries with motor_name.pos as keys
goal_action = {
    "shoulder_pan.pos": 0.0,      # Move to center
    "shoulder_lift.pos": 0.2,     # Lift up a bit
    "elbow_flex.pos": 0.3,        # Flex elbow
    "wrist_flex.pos": 0.0,        # Center wrist
    "wrist_roll.pos": 0.0,        # Center roll
    "gripper.pos": 0.5,           # Half open
}

print("\nGoal positions:")
for key, value in goal_action.items():
    print(f"  {key}: {value:.4f}")

# ============================================================================
# STEP 4: Send action to robot
# ============================================================================

print("\nSending goal positions...")
robot.send_action(goal_action)

# Wait for motion to complete
print("Moving... (5 seconds)")
time.sleep(5)

# ============================================================================
# STEP 5: Verify we reached the goal
# ============================================================================

final_obs = robot.get_observation()
print("\nFinal positions:")
for key, value in final_obs.items():
    print(f"  {key}: {value:.4f}")

# ============================================================================
# STEP 6: Return to home position
# ============================================================================

home_action = {key: 0.0 for key in goal_action.keys()}
print("\nReturning home...")
robot.send_action(home_action)
time.sleep(3)

# ============================================================================
# Clean up
# ============================================================================

robot.disconnect()
print("\n✓ Done!")

# ============================================================================
# NOTES:
# ============================================================================
#
# 1. Positions are NORMALIZED values (typically -1.0 to 1.0)
#    - Actual mapping depends on calibration
#    - use_degrees=True affects display but not these values
#
# 2. Motors must have torque ENABLED to move
#    - Use lerobot-calibrate to enable torque
#    - Or enable manually via motor configuration
#
# 3. send_action() is non-blocking
#    - Returns immediately
#    - Use time.sleep() to wait for motion
#    - Or read positions in loop until close to goal
