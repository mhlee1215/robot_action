#!/usr/bin/env python3
"""
INTERACTIVE TEST: Manually move each joint and verify positions update.

With torque DISABLED, you can freely move the joints by hand.
This test will show if position encoders are working correctly.
"""

import sys
import time
import dynamixel_sdk as dxl

port = "/dev/tty.usbmodem5AE60822991"
baudrate = 1000000
protocol = 1.0

port_handler = dxl.PortHandler(port)
packet_handler = dxl.PacketHandler(protocol)

if not port_handler.openPort() or not port_handler.setBaudRate(baudrate):
    print("❌ Cannot connect")
    sys.exit(1)

motor_ids = [1, 2, 3, 4, 5, 6]
motor_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

print("=" * 80)
print("INTERACTIVE POSITION ENCODER TEST")
print("=" * 80)
print()
print("Torque is DISABLED - you can freely move the joints by hand.")
print()
print("INSTRUCTIONS:")
print("  1. Read the initial position of each joint")
print("  2. Manually move that joint significantly")
print("  3. Check if the position reading changes")
print()
print("=" * 80)
print()

for motor_id, name in zip(motor_ids, motor_names):
    print(f"\nTesting: {name} (Motor ID {motor_id})")
    print("-" * 80)

    # Read initial position
    pos1, _, _ = packet_handler.read2ByteTxRx(port_handler, motor_id, 36)
    print(f"  Initial position: {pos1}")

    input(f"  → Manually move the {name} joint, then press ENTER...")

    # Read new position multiple times
    print(f"  Reading position 10 times...")
    positions = []
    for i in range(10):
        pos, result, error = packet_handler.read2ByteTxRx(port_handler, motor_id, 36)
        if result == dxl.COMM_SUCCESS:
            positions.append(pos)
            print(f"    Read {i+1}: {pos}", end="")
            if abs(pos - pos1) > 10:
                print(" ← CHANGED! ✓")
            else:
                print(" (same)")
        time.sleep(0.05)

    # Analysis
    print()
    if len(set(positions)) > 1:
        print(f"  ✓ Position IS updating: min={min(positions)}, max={max(positions)}, range={max(positions)-min(positions)}")
    elif abs(positions[0] - pos1) > 10:
        print(f"  ✓ Position DID change: {pos1} → {positions[0]} (delta={positions[0]-pos1})")
    else:
        print(f"  ❌ Position STUCK at {pos1} - encoder not working or not moved enough!")

print()
print("=" * 80)
print("TEST COMPLETE")
print("=" * 80)
print()
print("If positions ARE updating → Encoders work fine!")
print("If positions ARE STUCK → Either:")
print("  1. You didn't move the joints enough")
print("  2. Encoder hardware issue")
print("  3. Stale data bug in software")

port_handler.closePort()
