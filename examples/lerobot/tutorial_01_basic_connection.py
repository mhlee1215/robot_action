#!/usr/bin/env python3
"""
EXAMPLE 1: Basic SO-ARM100 Connection and Position Reading
===========================================================

This is the simplest example - just connect to your SO-ARM100 and read positions.

Hardware: SO-ARM100 Leader or Follower arm
"""

from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
# OR for leader arm:
# from lerobot.teleoperators.so_leader import SO100Leader, SO100LeaderConfig

# ============================================================================
# STEP 1: Configure your robot
# ============================================================================

config = SO100FollowerConfig(
    port="/dev/tty.usbmodem5AE60822991",  # Your USB port
    id="my_robot_arm",                     # Give it a name
    use_degrees=True,                       # Use degrees instead of radians
)

# ============================================================================
# STEP 2: Create robot instance
# ============================================================================

robot = SO100Follower(config)

# ============================================================================
# STEP 3: Connect to the hardware
# ============================================================================

robot.connect()

if not robot.is_connected:
    print("❌ Failed to connect!")
    exit(1)

print("✓ Connected to SO-ARM100")

# ============================================================================
# STEP 4: Read positions
# ============================================================================

# Get current observation (includes joint positions)
observation = robot.get_observation()

print("\nCurrent joint positions:")
for key, value in observation.items():
    print(f"  {key}: {value}")

# ============================================================================
# STEP 5: Disconnect
# ============================================================================

robot.disconnect()
print("\n✓ Disconnected")

# ============================================================================
# OUTPUT EXAMPLE:
# ============================================================================
# ✓ Connected to SO-ARM100
#
# Current joint positions:
#   shoulder_pan.pos: 0.1234
#   shoulder_lift.pos: -0.5678
#   elbow_flex.pos: 0.2345
#   wrist_flex.pos: -0.1234
#   wrist_roll.pos: 0.0000
#   gripper.pos: 0.5000
#
# ✓ Disconnected
