#!/usr/bin/env python3
"""
Monitor SO-100 Leader arm positions using LeRobot's SO100Leader interface.

Usage:
    python monitor_leader_arm.py --port /dev/tty.usbmodem58760431551
    python monitor_leader_arm.py --port /dev/tty.usbmodem58760431551 --rate 20
"""

import sys
import time
import argparse
from datetime import datetime

try:
    from lerobot.teleoperators.so_leader import SO100LeaderConfig, SO100Leader
except ImportError:
    print("❌ lerobot not installed or SO100Leader not available")
    print("Install with: pip install lerobot")
    sys.exit(1)


class LeaderArmMonitor:
    def __init__(self, port, arm_id="leader_monitor"):
        self.port = port
        self.arm_id = arm_id
        self.leader = None
        self.running = False

    def connect(self):
        """Connect to the leader arm."""
        print(f"Connecting to SO-100 Leader arm on {self.port}...")

        config = SO100LeaderConfig(
            port=self.port,
            id=self.arm_id,
        )

        self.leader = SO100Leader(config)

        try:
            # Connect without calibrating (assume already calibrated)
            self.leader.connect(calibrate=False)
            print(f"✓ Connected to {self.port}")
            print(f"  Arm ID: {self.arm_id}")
            print(f"  Motors: {len(self.leader.motor_names)} ({', '.join(self.leader.motor_names)})")
            return True
        except Exception as e:
            print(f"❌ Failed to connect: {e}")
            return False

    def read_state(self):
        """Read current state from the leader arm."""
        try:
            # Read the current state (positions in normalized space)
            state = self.leader.read()
            return state
        except Exception as e:
            print(f"⚠️  Error reading state: {e}")
            return None

    def display(self, clear=True):
        """Display current arm state."""
        if clear:
            # Clear screen
            print("\033[2J\033[H", end="")

        state = self.read_state()

        print("=" * 80)
        print(f"SO-100 LEADER ARM MONITOR - {datetime.now().strftime('%H:%M:%S')}")
        print(f"Port: {self.port} | ID: {self.arm_id}")
        print("=" * 80)
        print()

        if state is None:
            print("❌ Failed to read state")
            return

        # Display motor positions
        print(f"{'Motor':<20} {'Position':<15} {'Normalized':<15}")
        print("-" * 80)

        for motor_name in self.leader.motor_names:
            if motor_name in state:
                position = state[motor_name]

                # Get motor index
                motor_idx = self.leader.motor_names.index(motor_name)

                # Get actual position in motor units if available
                if hasattr(self.leader, 'motors'):
                    try:
                        actual_pos = self.leader.motors.read("Present_Position", motor_idx + 1)
                        print(f"{motor_name:<20} {actual_pos:<15} {position:<15.4f}")
                    except:
                        print(f"{motor_name:<20} {'N/A':<15} {position:<15.4f}")
                else:
                    print(f"{motor_name:<20} {'N/A':<15} {position:<15.4f}")

        print()
        print("Press Ctrl+C to stop")

    def monitor(self, rate=10):
        """Monitor arm continuously at specified rate (Hz)."""
        self.running = True
        interval = 1.0 / rate

        try:
            while self.running:
                start_time = time.time()

                self.display()

                # Sleep to maintain rate
                elapsed = time.time() - start_time
                sleep_time = max(0, interval - elapsed)
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            print("\n\n✓ Monitoring stopped")
        finally:
            self.disconnect()

    def disconnect(self):
        """Disconnect from the leader arm."""
        self.running = False
        if self.leader:
            try:
                self.leader.disconnect()
                print("✓ Disconnected")
            except Exception as e:
                print(f"⚠️  Error disconnecting: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='Monitor SO-100 Leader arm positions using LeRobot interface',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python monitor_leader_arm.py --port /dev/tty.usbmodem58760431551
      Monitor arm at 10Hz (default)

  python monitor_leader_arm.py --port /dev/tty.usbmodem58760431551 --rate 20
      Monitor at 20Hz update rate

  python monitor_leader_arm.py --port /dev/tty.usbmodem58760431551 --id my_arm
      Use custom arm ID
        """
    )

    parser.add_argument('--port', '-p', type=str, required=True,
                       help='Serial port (e.g., /dev/ttyUSB0, /dev/tty.usbmodem58760431551)')
    parser.add_argument('--id', type=str, default='leader_monitor',
                       help='Arm ID (default: leader_monitor)')
    parser.add_argument('--rate', '-r', type=int, default=10,
                       help='Update rate in Hz (default: 10)')

    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("SO-100 LEADER ARM MONITOR (LeRobot Interface)")
    print("=" * 80 + "\n")

    monitor = LeaderArmMonitor(args.port, args.id)

    if monitor.connect():
        print("\nStarting monitor...")
        time.sleep(1)
        monitor.monitor(args.rate)
    else:
        print("\n❌ Failed to connect to leader arm")
        sys.exit(1)


if __name__ == "__main__":
    main()
