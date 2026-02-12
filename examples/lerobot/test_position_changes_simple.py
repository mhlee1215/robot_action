#!/usr/bin/env python3
"""
Simple test to check if positions are actually changing.
Uses low-level dynamixel_sdk to avoid lerobot dependencies.
"""

import sys
import time

try:
    import dynamixel_sdk as dxl
except ImportError:
    print("❌ dynamixel_sdk not installed")
    sys.exit(1)

port = "/dev/tty.usbmodem5AE60822991"
baudrate = 1000000
protocol = 1.0

print("=" * 80)
print("TESTING IF POSITIONS ARE ACTUALLY CHANGING")
print("=" * 80)
print()
print("INSTRUCTIONS: Manually move the arm joints while this runs!")
print()

# Connect
port_handler = dxl.PortHandler(port)
packet_handler = dxl.PacketHandler(protocol)

if not port_handler.openPort():
    print("❌ Cannot open port")
    sys.exit(1)

if not port_handler.setBaudRate(baudrate):
    print("❌ Cannot set baudrate")
    sys.exit(1)

print("✓ Connected\n")

# Track positions for each motor
motor_ids = [1, 2, 3, 4, 5, 6]
motor_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

previous_positions = {}
changes_detected = {id_: False for id_ in motor_ids}

print("Reading positions for 10 seconds...")
print("Move the arm to see if values change!")
print()

start_time = time.time()
read_count = 0

try:
    while time.time() - start_time < 10:
        read_count += 1

        # Read all motor positions
        current_positions = {}

        for motor_id in motor_ids:
            pos, result, error = packet_handler.read2ByteTxRx(port_handler, motor_id, 36)

            if result == dxl.COMM_SUCCESS:
                current_positions[motor_id] = pos

                # Check for changes
                if motor_id in previous_positions:
                    if abs(pos - previous_positions[motor_id]) > 5:  # 5 position units
                        changes_detected[motor_id] = True

            time.sleep(0.001)  # Small delay between motors

        previous_positions = current_positions

        # Display current state
        print(f"\rRead #{read_count:3d} | ", end="")
        for motor_id, name in zip(motor_ids, motor_names):
            if motor_id in current_positions:
                pos = current_positions[motor_id]
                changed = "✓" if changes_detected[motor_id] else "○"
                print(f"{name[:3]}: {pos:>4d}{changed} ", end="")
        print("", end="", flush=True)

        time.sleep(0.1)

except KeyboardInterrupt:
    pass

print("\n")
print("=" * 80)
print("RESULTS:")
print("=" * 80)
print()
print(f"Total reads: {read_count}")
print()
print("Position changes detected:")
for motor_id, name in zip(motor_ids, motor_names):
    changed = changes_detected[motor_id]
    status = "✓ YES" if changed else "❌ NO (STUCK or not moved!)"
    print(f"   {name:<20} {status}")

print()
print("If all motors show 'NO', either:")
print("  1. You didn't move the arm (try again!)")
print("  2. Positions are actually frozen (bug confirmed)")
print("  3. Torque is disabled (motors can't hold position)")

port_handler.closePort()
