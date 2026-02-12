#!/usr/bin/env python3
"""
EXAMPLE 3: Simple Teleoperation - Leader Controls Follower
==========================================================

This example shows basic teleoperation: move the leader arm, follower follows.

Hardware: SO-ARM100 Leader + SO-ARM100 Follower
"""

import time
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
from lerobot.teleoperators.so_leader import SO100Leader, SO100LeaderConfig

# ============================================================================
# STEP 1: Configure both arms
# ============================================================================

# Leader arm (you move this by hand)
leader_config = SO100LeaderConfig(
    port="/dev/tty.usbmodem5A460819811",  # Leader port
    id="leader_arm",
)

# Follower arm (moves automatically)
follower_config = SO100FollowerConfig(
    port="/dev/tty.usbmodem5A460814411",  # Follower port
    id="follower_arm",
    use_degrees=True,
)

# ============================================================================
# STEP 2: Create instances and connect
# ============================================================================

leader = SO100Leader(leader_config)
follower = SO100Follower(follower_config)

leader.connect()
follower.connect()

if not leader.is_connected or not follower.is_connected:
    print("❌ Failed to connect to one or both arms!")
    exit(1)

print("✓ Connected to both arms")
print("  Leader: Ready to read")
print("  Follower: Ready to move")

# ============================================================================
# STEP 3: Main teleoperation loop
# ============================================================================

print("\nStarting teleoperation...")
print("Move the leader arm - follower will mirror your movements")
print("Press Ctrl+C to stop\n")

FPS = 30  # Control loop frequency
dt = 1.0 / FPS

try:
    while True:
        t0 = time.perf_counter()

        # Read leader position
        leader_action = leader.get_action()

        # Send to follower (direct joint mirroring)
        follower.send_action(leader_action)

        # Optional: Read follower position to monitor
        # follower_obs = follower.get_observation()

        # Maintain control rate
        elapsed = time.perf_counter() - t0
        sleep_time = max(0, dt - elapsed)
        time.sleep(sleep_time)

except KeyboardInterrupt:
    print("\n\n✓ Stopped teleoperation")

# ============================================================================
# Clean up
# ============================================================================

leader.disconnect()
follower.disconnect()
print("✓ Disconnected")

# ============================================================================
# NOTES:
# ============================================================================
#
# 1. This is DIRECT joint mirroring
#    - Leader joint 1 → Follower joint 1
#    - No coordinate transformation
#    - Works when arms have identical kinematics
#
# 2. Control loop runs at 30Hz
#    - Fast enough for smooth teleoperation
#    - Adjust FPS if needed (10-60Hz typical)
#
# 3. Leader arm should have torque DISABLED
#    - So you can move it freely by hand
#    - Use lerobot-calibrate to configure
#
# 4. Follower arm needs torque ENABLED
#    - So it actively moves to follow leader
#
# 5. For Cartesian/end-effector control, see tutorial_04_ee_control.py
