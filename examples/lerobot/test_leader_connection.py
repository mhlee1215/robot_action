#!/usr/bin/env python3
"""
Test SO-100 Leader arm connection and calibration using LeRobot interface.

Usage:
    python test_leader_connection.py --port /dev/tty.usbmodem58760431551
    python test_leader_connection.py --port /dev/tty.usbmodem58760431551 --calibrate
"""

import sys
import argparse

try:
    from lerobot.teleoperators.so_leader import SO100LeaderConfig, SO100Leader
except ImportError:
    print("❌ lerobot not installed or SO100Leader not available")
    print("Install with: pip install lerobot")
    sys.exit(1)


def test_connection(port, arm_id="test_leader", do_calibrate=False):
    """Test connection to SO-100 Leader arm."""

    print("=" * 80)
    print("SO-100 LEADER ARM CONNECTION TEST")
    print("=" * 80)
    print()

    # Step 1: Create config
    print(f"1. Creating config for {port}...")
    config = SO100LeaderConfig(
        port=port,
        id=arm_id,
    )
    print(f"   ✓ Config created")
    print(f"     Port: {config.port}")
    print(f"     ID: {config.id}")
    print()

    # Step 2: Create leader instance
    print("2. Creating SO100Leader instance...")
    leader = SO100Leader(config)
    print("   ✓ Leader instance created")
    print()

    # Step 3: Connect
    print(f"3. Connecting (calibrate={do_calibrate})...")
    try:
        leader.connect(calibrate=do_calibrate)
        print("   ✓ Connected successfully")
        print()
    except Exception as e:
        print(f"   ❌ Connection failed: {e}")
        return False

    # Step 4: Get info
    print("4. Leader arm information:")
    print(f"   Motors: {len(leader.motor_names)}")
    for i, motor_name in enumerate(leader.motor_names, 1):
        print(f"     {i}. {motor_name}")
    print()

    # Step 5: Read state
    print("5. Reading current state...")
    try:
        state = leader.read()
        print("   ✓ State read successfully")
        print()
        print("   Current positions (normalized):")
        for motor_name, position in state.items():
            print(f"     {motor_name:<20} {position:>10.4f}")
        print()
    except Exception as e:
        print(f"   ❌ Failed to read state: {e}")
        print()

    # Step 6: Calibrate (if requested and not done during connect)
    if do_calibrate and not do_calibrate:  # Only if not already calibrated
        print("6. Calibrating...")
        try:
            leader.calibrate()
            print("   ✓ Calibration complete")
            print()
        except Exception as e:
            print(f"   ⚠️  Calibration failed: {e}")
            print()

    # Step 7: Disconnect
    print("7. Disconnecting...")
    try:
        leader.disconnect()
        print("   ✓ Disconnected successfully")
        print()
    except Exception as e:
        print(f"   ⚠️  Disconnect failed: {e}")
        print()

    print("=" * 80)
    print("TEST COMPLETE")
    print("=" * 80)

    return True


def main():
    parser = argparse.ArgumentParser(
        description='Test SO-100 Leader arm connection',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python test_leader_connection.py --port /dev/tty.usbmodem58760431551
      Test connection without calibration

  python test_leader_connection.py --port /dev/tty.usbmodem58760431551 --calibrate
      Test connection and perform calibration

  python test_leader_connection.py --port /dev/tty.usbmodem58760431551 --id my_arm
      Use custom arm ID
        """
    )

    parser.add_argument('--port', '-p', type=str, required=True,
                       help='Serial port (e.g., /dev/tty.usbmodem58760431551)')
    parser.add_argument('--id', type=str, default='test_leader',
                       help='Arm ID (default: test_leader)')
    parser.add_argument('--calibrate', '-c', action='store_true',
                       help='Perform calibration during connection')

    args = parser.parse_args()

    success = test_connection(args.port, args.id, args.calibrate)

    if success:
        print("\n✓ Connection test successful!")
        sys.exit(0)
    else:
        print("\n❌ Connection test failed!")
        sys.exit(1)


if __name__ == "__main__":
    main()
