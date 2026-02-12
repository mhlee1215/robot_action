#!/usr/bin/env python3
"""
Debug SO100Leader sync_read to check if positions are actually updating.

This script tests if the GroupSyncRead is returning stale cached data.
"""

import sys
import time

try:
    from lerobot.teleoperators.so_leader import SO100LeaderConfig, SO100Leader
except ImportError:
    print("❌ lerobot not installed")
    sys.exit(1)


def test_raw_sync_read(port="/dev/tty.usbmodem58760431551"):
    """Test the raw sync_read mechanism to detect caching issues."""

    print("=" * 80)
    print("DEBUGGING SO100Leader sync_read")
    print("=" * 80)
    print()

    # Step 1: Connect
    print("1. Connecting...")
    config = SO100LeaderConfig(port=port, id="debug_test")
    leader = SO100Leader(config)

    try:
        leader.connect(calibrate=False)
        print("   ✓ Connected")
    except Exception as e:
        print(f"   ❌ Failed to connect: {e}")
        return

    print()

    # Step 2: Access the motor bus directly
    print("2. Accessing motor bus...")
    bus = leader.bus
    print(f"   ✓ Bus type: {type(bus).__name__}")
    print(f"   ✓ Motors: {list(bus.motors.keys())}")
    print()

    # Step 3: Test sync_reader directly
    print("3. Testing GroupSyncRead caching...")
    print()

    # Get motor IDs
    motor_ids = [bus.motors[name].id for name in bus.motors.keys()]
    print(f"   Motor IDs: {motor_ids}")

    # Get Present_Position address
    model = list(bus.motors.values())[0].model
    from lerobot.motors.utils import get_address
    addr, length = get_address(bus.model_ctrl_table, model, "Present_Position")
    print(f"   Present_Position address: {addr}, length: {length}")
    print()

    # Read 10 times and check for data availability
    print("4. Reading 10 times to check for stale data...")
    print()

    for i in range(10):
        print(f"   Read #{i+1}:")

        # Setup sync reader
        bus._setup_sync_reader(motor_ids, addr, length)

        # Send and receive
        comm = bus.sync_reader.txRxPacket()
        print(f"      txRxPacket() result: {comm} (0=success)")

        # Check each motor's data availability
        for motor_id in motor_ids:
            # Check if data is available (THIS IS THE KEY!)
            available = bus.sync_reader.isAvailable(motor_id, addr, length)

            if available:
                value = bus.sync_reader.getData(motor_id, addr, length)
                print(f"      Motor {motor_id}: ✓ Available, value={value}")
            else:
                # This will still return data, but it's STALE/CACHED!
                value = bus.sync_reader.getData(motor_id, addr, length)
                print(f"      Motor {motor_id}: ❌ NOT Available (stale!), value={value}")

        print()
        time.sleep(0.5)

    # Step 4: Test high-level read() method
    print("5. Testing high-level get_action() method...")
    print()

    for i in range(5):
        print(f"   Read #{i+1}:")
        action = leader.get_action()

        # Display all positions
        for key, value in action.items():
            print(f"      {key:<25} {value:>10.4f}")
        print()
        time.sleep(0.5)

    # Disconnect
    leader.disconnect()
    print("✓ Test complete")


def test_position_changes(port="/dev/tty.usbmodem58760431551"):
    """Test if positions actually change when you move the arm."""

    print()
    print("=" * 80)
    print("TESTING POSITION CHANGES")
    print("=" * 80)
    print()
    print("INSTRUCTIONS: Manually move the arm joints while this runs!")
    print()

    config = SO100LeaderConfig(port=port, id="test_changes")
    leader = SO100Leader(config)

    try:
        leader.connect(calibrate=False)
    except Exception as e:
        print(f"❌ Failed to connect: {e}")
        return

    print("Reading positions for 10 seconds...")
    print("Move the arm to see if values change!")
    print()

    # Track position changes
    previous_action = None
    changes_detected = {key: False for key in leader.motor_names}

    start_time = time.time()
    read_count = 0

    try:
        while time.time() - start_time < 10:
            action = leader.get_action()
            read_count += 1

            # Check for changes
            if previous_action is not None:
                for key in action.keys():
                    if abs(action[key] - previous_action[key]) > 0.001:  # 0.1% change
                        changes_detected[key] = True

            previous_action = action.copy()

            # Display current state
            print(f"\rRead #{read_count:3d} | ", end="")
            for key, value in action.items():
                motor_name = key.replace('.pos', '')
                changed = "✓" if changes_detected[key] else "○"
                print(f"{motor_name[:3]}: {value:>6.3f}{changed} ", end="")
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
    for key, changed in changes_detected.items():
        motor_name = key.replace('.pos', '')
        status = "✓ YES" if changed else "❌ NO (STUCK!)"
        print(f"   {motor_name:<20} {status}")

    leader.disconnect()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Debug SO100Leader sync_read')
    parser.add_argument('--port', '-p', type=str,
                       default="/dev/tty.usbmodem58760431551",
                       help='Serial port')
    parser.add_argument('--test-changes', '-c', action='store_true',
                       help='Test if positions change when you move the arm')

    args = parser.parse_args()

    if args.test_changes:
        test_position_changes(args.port)
    else:
        test_raw_sync_read(args.port)
