#!/usr/bin/env python3
"""
Direct motor detection test - tests communication at the lowest level.
"""

import sys

print("Testing motor connection...\n")

# Test 1: Check if dynamixel_sdk is available
print("=" * 80)
print("TEST 1: Check dynamixel_sdk")
print("=" * 80)
try:
    import dynamixel_sdk as dxl
    print("✓ dynamixel_sdk imported successfully")
    print(f"  Version info: {dir(dxl)[:5]}...")
except ImportError as e:
    print(f"❌ Cannot import dynamixel_sdk: {e}")
    print("\nInstall with: pip install dynamixel-sdk")
    sys.exit(1)

# Test 2: Try to open the port
print("\n" + "=" * 80)
print("TEST 2: Port Connection")
print("=" * 80)

ports_to_test = [
    "/dev/tty.usbmodem5AE60822991",
    "/dev/tty.usbmodem309NTKF9P9892",
]

for port in ports_to_test:
    print(f"\nTesting {port}...")

    try:
        port_handler = dxl.PortHandler(port)

        if port_handler.openPort():
            print(f"  ✓ Port opened successfully")

            # Test 3: Try different baudrates
            print("\n  Testing baudrates:")
            baudrates = [57600, 115200, 1000000, 2000000, 4000000]

            for baudrate in baudrates:
                if port_handler.setBaudRate(baudrate):
                    print(f"    {baudrate:>7} bps: ", end="")

                    # Try broadcast ping
                    packet_handler = dxl.PacketHandler(2.0)
                    data_list, comm = packet_handler.broadcastPing(port_handler)

                    if comm == dxl.COMM_SUCCESS:
                        if data_list:
                            print(f"✓ Found {len(data_list)} motor(s)!")
                            for motor_id, info in data_list.items():
                                print(f"              Motor ID {motor_id}: Model #{info[0]}")
                        else:
                            print("○ Communication OK, but no motors responded")
                    else:
                        error_msg = packet_handler.getTxRxResult(comm)
                        print(f"✗ {error_msg}")
                else:
                    print(f"    {baudrate:>7} bps: ✗ Cannot set baudrate")

            port_handler.closePort()
            print(f"  Port closed")

        else:
            print(f"  ✗ Cannot open port")

    except Exception as e:
        print(f"  ✗ Error: {e}")

# Test 4: Try Protocol 1.0
print("\n" + "=" * 80)
print("TEST 3: Protocol 1.0 (older Dynamixel models)")
print("=" * 80)

for port in ports_to_test:
    print(f"\nTesting {port} with Protocol 1.0...")

    try:
        port_handler = dxl.PortHandler(port)

        if port_handler.openPort():
            baudrates = [57600, 115200, 1000000]

            for baudrate in baudrates:
                if port_handler.setBaudRate(baudrate):
                    print(f"  {baudrate:>7} bps: ", end="")

                    # Protocol 1.0
                    packet_handler = dxl.PacketHandler(1.0)

                    # Ping individual IDs (broadcast doesn't work well on Protocol 1.0)
                    found_motors = []
                    for motor_id in range(1, 10):  # Check IDs 1-9
                        model_number, result, error = packet_handler.ping(port_handler, motor_id)
                        if result == dxl.COMM_SUCCESS:
                            found_motors.append((motor_id, model_number))

                    if found_motors:
                        print(f"✓ Found {len(found_motors)} motor(s)!")
                        for motor_id, model_number in found_motors:
                            print(f"            Motor ID {motor_id}: Model #{model_number}")
                    else:
                        print("○ No motors found")

            port_handler.closePort()
        else:
            print(f"  ✗ Cannot open port")

    except Exception as e:
        print(f"  ✗ Error: {e}")

# Test 5: Check what lerobot-calibrate command would be
print("\n" + "=" * 80)
print("TEST 4: How to use lerobot-calibrate")
print("=" * 80)

print("""
If motors are detected above, you can calibrate them using:

  lerobot-calibrate \\
    --robot.type=so_follower \\
    --robot.port=/dev/tty.usbmodem5AE60822991

Or for a teleoperator:

  lerobot-calibrate \\
    --teleop.type=so_leader \\
    --teleop.port=/dev/tty.usbmodem5AE60822991 \\
    --teleop.id=main

If you've already successfully run lerobot-calibrate, please share:
  1. The exact command you used
  2. Which port it worked on
  3. What robot/teleop type you're using

This will help configure the motor detection correctly.
""")

print("=" * 80)
print("Diagnostic complete!")
print("=" * 80)
