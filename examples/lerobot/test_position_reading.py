#!/usr/bin/env python3
"""
Test position reading logic - verify we're actually reading from motors.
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

print("Testing position reading logic...\n")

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

# Test reading from motor ID 1
motor_id = 1

print("=" * 80)
print(f"Testing Motor ID {motor_id}")
print("=" * 80)

# Protocol 1.0 control table addresses
addresses = {
    'Model_Number': (0, 2),
    'Firmware_Version': (2, 1),
    'ID': (3, 1),
    'Baud_Rate': (4, 1),
    'Goal_Position': (30, 2),
    'Present_Position': (36, 2),
    'Present_Speed': (38, 2),
    'Present_Load': (40, 2),
    'Present_Voltage': (42, 1),
    'Present_Temperature': (43, 1),
    'Moving': (46, 1),
}

print("\nReading all registers 5 times to check if values change:\n")

for read_num in range(5):
    print(f"Read #{read_num + 1}:")

    for name, (address, size) in addresses.items():
        try:
            if size == 1:
                value, result, error = packet_handler.read1ByteTxRx(port_handler, motor_id, address)
            elif size == 2:
                value, result, error = packet_handler.read2ByteTxRx(port_handler, motor_id, address)
            else:
                continue

            if result == dxl.COMM_SUCCESS:
                print(f"  {name:.<25} {value:>6} (0x{value:04X})  result={result} error={error}")
            else:
                error_msg = packet_handler.getTxRxResult(result)
                print(f"  {name:.<25} FAILED: {error_msg}")
        except Exception as e:
            print(f"  {name:.<25} Exception: {e}")

        time.sleep(0.005)  # Small delay between register reads

    print()
    time.sleep(0.5)  # Longer delay between full reads

print("\n" + "=" * 80)
print("Analysis:")
print("=" * 80)

# Now let's try to manually move the motor and see if position changes
print("\n⚠️  IMPORTANT: If Present_Position is the same in all 5 reads,")
print("   this could mean:")
print("   1. Motor is actually at that position (most likely)")
print("   2. Torque is disabled so motor isn't moving")
print("   3. Position encoder is broken")
print()
print("To verify position reading works:")
print("   1. Physically move the motor shaft by hand")
print("   2. Run this script again")
print("   3. Position should change if reading logic works")

# Test: Try reading position 10 times very quickly
print("\n" + "=" * 80)
print("Quick position sampling test (10 reads as fast as possible):")
print("=" * 80)

positions = []
for i in range(10):
    value, result, error = packet_handler.read2ByteTxRx(port_handler, motor_id, 36)
    if result == dxl.COMM_SUCCESS:
        positions.append(value)
        print(f"Read {i+1:2d}: {value:5d} (0x{value:04X})")
    else:
        error_msg = packet_handler.getTxRxResult(result)
        print(f"Read {i+1:2d}: FAILED - {error_msg}")
    time.sleep(0.05)  # 50ms delay

print()
if positions:
    if len(set(positions)) == 1:
        print(f"⚠️  All positions identical: {positions[0]}")
        print("    → Motor is stationary OR reading is cached/broken")
    else:
        print(f"✓ Positions vary: min={min(positions)}, max={max(positions)}")
        print("    → Position reading is working correctly")
else:
    print("❌ No successful reads - communication failed")
    print("    → May need longer delays between reads")

# Check communication error rate
print("\n" + "=" * 80)
print("Communication reliability test:")
print("=" * 80)

success_count = 0
fail_count = 0

for i in range(50):
    value, result, error = packet_handler.read2ByteTxRx(port_handler, motor_id, 36)
    if result == dxl.COMM_SUCCESS:
        success_count += 1
    else:
        fail_count += 1
    time.sleep(0.02)  # 20ms delay between reads

print(f"Success: {success_count}/50 ({success_count*2}%)")
print(f"Failed:  {fail_count}/50 ({fail_count*2}%)")

if fail_count > 5:
    print("\n⚠️  High communication failure rate!")
    print("    Check:")
    print("    - Cable connections")
    print("    - Power supply")
    print("    - Baudrate settings")

port_handler.closePort()
print("\n✓ Test complete")
