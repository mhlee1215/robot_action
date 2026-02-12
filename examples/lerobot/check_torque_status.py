#!/usr/bin/env python3
"""
Quick check: Is torque enabled? Can motors physically move?
"""

import sys
import dynamixel_sdk as dxl

port = "/dev/tty.usbmodem5AE60822991"
baudrate = 1000000
protocol = 1.0

port_handler = dxl.PortHandler(port)
packet_handler = dxl.PacketHandler(protocol)

if not port_handler.openPort() or not port_handler.setBaudRate(baudrate):
    print("❌ Cannot connect")
    sys.exit(1)

print("=" * 80)
print("MOTOR TORQUE STATUS CHECK")
print("=" * 80)
print()

motor_ids = [1, 2, 3, 4, 5, 6]
motor_names = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

print(f"{'Motor':<20} {'Torque':<15} {'Position':<15}")
print("-" * 80)

for motor_id, name in zip(motor_ids, motor_names):
    # Read Torque_Enable (address 24 for Protocol 1.0)
    torque, result, error = packet_handler.read1ByteTxRx(port_handler, motor_id, 24)

    # Read Present_Position (address 36)
    pos, result2, error2 = packet_handler.read2ByteTxRx(port_handler, motor_id, 36)

    torque_str = "ENABLED" if torque == 1 else "DISABLED"

    if result == dxl.COMM_SUCCESS and result2 == dxl.COMM_SUCCESS:
        print(f"{name:<20} {torque_str:<15} {pos:<15}")
    else:
        print(f"{name:<20} ERROR")

print()
print("=" * 80)
print("DIAGNOSIS:")
print("=" * 80)
print()
print("If torque is DISABLED:")
print("  → Motors won't hold position when you move them by hand")
print("  → Position reading IS working, but motors physically can't move")
print("  → NOT a software bug!")
print()
print("If torque is ENABLED:")
print("  → Motors should hold position")
print("  → If you manually try to move them and positions don't change,")
print("  → that confirms a STALE DATA BUG in sync_read()")

port_handler.closePort()
