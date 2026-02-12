#!/usr/bin/env python3
"""
Check connected robot motors (Dynamixel, Feetech, etc.) using lerobot library.
"""

import sys
from pathlib import Path

try:
    import lerobot
    print(f"✓ LeRobot version: {lerobot.__version__}\n")
except ImportError as e:
    print(f"❌ Error importing lerobot: {e}")
    print("\nPlease install lerobot:")
    print("  uv pip install -e lerobot/")
    sys.exit(1)


def check_dynamixel_motors():
    """Check for connected Dynamixel motors."""
    print("=" * 60)
    print("DYNAMIXEL MOTORS")
    print("=" * 60)

    try:
        from lerobot.motors.dynamixel import (
            find_available_ports,
            find_port,
            DynamixelMotorsBus,
        )

        # Find available serial ports
        print("Looking for available serial ports...")
        ports = find_available_ports()

        if not ports:
            print("❌ No serial ports found.")
            print("\nTroubleshooting:")
            print("  • Check if motors are powered on")
            print("  • Verify USB connection")
            print("  • Check if user has permission to access serial ports")
            print("    (may need to add user to 'dialout' group on Linux)")
            return

        print(f"✓ Found {len(ports)} serial port(s):\n")
        for port in ports:
            print(f"  • {port}")

        # Try to find Dynamixel port automatically
        print("\nSearching for Dynamixel motors...")
        try:
            port = find_port()
            print(f"✓ Found Dynamixel port: {port}\n")

            # Try to connect and scan for motors
            print("Scanning for connected motors...")
            try:
                # Common Dynamixel baudrates
                baudrates = [1000000, 57600, 115200]

                for baudrate in baudrates:
                    try:
                        print(f"  Trying baudrate {baudrate}...")
                        # Note: This will require actual motor IDs to work
                        # You would typically know your motor IDs from your robot config
                        motors_bus = DynamixelMotorsBus(
                            port=port,
                            motors={
                                # Common test IDs
                                "motor_1": (1, "xl330-m077"),
                                "motor_2": (2, "xl330-m077"),
                            },
                        )

                        motors_bus.connect()
                        print(f"\n✓ Successfully connected at baudrate {baudrate}")
                        print(f"  Motors configuration: {list(motors_bus.motors.keys())}")

                        # Read motor positions
                        print("\nReading motor states...")
                        motors_bus.read("Present_Position")
                        print("  Position data retrieved successfully")

                        motors_bus.disconnect()
                        break

                    except Exception as e:
                        print(f"    Failed: {e}")
                        continue

            except Exception as e:
                print(f"❌ Error scanning motors: {e}")
                print("\nNote: You need to configure motor IDs and models")
                print("      that match your actual hardware setup.")

        except Exception as e:
            print(f"❌ Could not auto-detect Dynamixel port: {e}")
            print("\nYou can specify port manually:")
            print("  motors_bus = DynamixelMotorsBus(port='/dev/ttyUSB0', ...)")

    except ImportError as e:
        print(f"❌ Dynamixel module not available: {e}")
        print("\nInstall with: pip install dynamixel-sdk")

    print()


def check_feetech_motors():
    """Check for connected Feetech motors."""
    print("=" * 60)
    print("FEETECH MOTORS")
    print("=" * 60)

    try:
        from lerobot.motors.feetech import FeetechMotorsBus, find_port

        print("Searching for Feetech motors...")
        try:
            port = find_port()
            print(f"✓ Found Feetech port: {port}\n")

            # Try to connect
            print("Attempting to connect...")
            try:
                motors_bus = FeetechMotorsBus(
                    port=port,
                    motors={
                        "motor_1": (1, "sts3215"),
                        "motor_2": (2, "sts3215"),
                    },
                )

                motors_bus.connect()
                print("✓ Successfully connected to Feetech motors")
                print(f"  Motors: {list(motors_bus.motors.keys())}")

                motors_bus.disconnect()

            except Exception as e:
                print(f"❌ Connection failed: {e}")
                print("\nNote: Configure motor IDs and models for your hardware")

        except Exception as e:
            print(f"❌ Could not find Feetech port: {e}")

    except ImportError as e:
        print(f"❌ Feetech module not available: {e}")
        print("\nFeetech support may require additional dependencies")

    print()


def show_motor_configuration_example():
    """Show example motor configuration."""
    print("=" * 60)
    print("MOTOR CONFIGURATION EXAMPLE")
    print("=" * 60)

    print("""
# Example: Configure and connect to Dynamixel motors
from lerobot.motors.dynamixel import DynamixelMotorsBus

# Define your motor configuration
motors_config = {
    "shoulder": (1, "xl430-w250"),   # ID 1, model xl430-w250
    "elbow": (2, "xl430-w250"),      # ID 2, model xl430-w250
    "wrist": (3, "xl330-m077"),      # ID 3, model xl330-m077
    "gripper": (4, "xl330-m077"),    # ID 4, model xl330-m077
}

# Create motor bus
motors_bus = DynamixelMotorsBus(
    port="/dev/ttyUSB0",  # Your serial port
    motors=motors_config,
)

# Connect to motors
motors_bus.connect()

# Read current positions
positions = motors_bus.read("Present_Position")
print(f"Current positions: {positions}")

# Write target positions
motors_bus.write("Goal_Position", {
    "shoulder": 2048,  # Center position (0-4096 for most models)
    "elbow": 2048,
    "wrist": 2048,
    "gripper": 2048,
})

# Disconnect when done
motors_bus.disconnect()

# Common Dynamixel models:
# - XL330-M077, XL330-M288 (newer, compact)
# - XL430-W250 (popular, good torque)
# - XM430-W350, XM540-W270 (high performance)
# - XC430-W150 (cost-effective)
""")


def show_motor_utilities():
    """Show available motor utilities."""
    print("=" * 60)
    print("MOTOR UTILITIES")
    print("=" * 60)

    print("""
Available motor utilities:

1. Find ports:
   from lerobot.motors.dynamixel import find_available_ports
   ports = find_available_ports()

2. Auto-detect motor port:
   from lerobot.motors.dynamixel import find_port
   port = find_port()

3. Calibrate motors:
   from lerobot.motors.dynamixel import calibrate
   calibrate(motors_bus, arm_name="left")

4. Convert motor values:
   from lerobot.motors.utils import compute_motor_ids
   motor_ids = compute_motor_ids(motor_models)

5. Motor configuration validation:
   Check docs at: lerobot/motors/README.md
""")


def main():
    print("\n" + "=" * 60)
    print("LEROBOT CONNECTED MOTORS CHECKER")
    print("=" * 60 + "\n")

    # Run all checks
    check_dynamixel_motors()
    check_feetech_motors()
    show_motor_configuration_example()
    show_motor_utilities()

    print("=" * 60)
    print("For more info, see:")
    print("  • lerobot/motors/README.md")
    print("  • https://github.com/huggingface/lerobot")
    print("=" * 60)


if __name__ == "__main__":
    main()
