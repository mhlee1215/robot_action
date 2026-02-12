#!/usr/bin/env python3
"""
Live monitor to detect position encoder changes as you manually move joints.

With torque DISABLED, freely move the joints by hand and watch if positions update.

Usage:
    uv run python monitor_encoder_changes.py
    uv run python monitor_encoder_changes.py --rate 20  # 20Hz update
"""

import sys
import time
import argparse
from datetime import datetime

try:
    import dynamixel_sdk as dxl
except ImportError:
    print("❌ dynamixel_sdk not installed")
    sys.exit(1)


class EncoderMonitor:
    def __init__(self, port, baudrate=1000000, protocol=1.0):
        self.port = port
        self.baudrate = baudrate
        self.protocol = protocol

        self.port_handler = dxl.PortHandler(port)
        self.packet_handler = dxl.PacketHandler(protocol)

        self.motor_ids = [1, 2, 3, 4, 5, 6]
        self.motor_names = ["shoulder_pan", "shoulder_lift", "elbow_flex",
                           "wrist_flex", "wrist_roll", "gripper"]

        self.initial_positions = {}
        self.previous_positions = {}
        self.current_positions = {}
        self.change_count = {id_: 0 for id_ in self.motor_ids}
        self.max_delta = {id_: 0 for id_ in self.motor_ids}

        self.running = False
        self.read_count = 0

    def connect(self):
        """Connect to motors."""
        if not self.port_handler.openPort():
            print(f"❌ Cannot open port {self.port}")
            return False

        if not self.port_handler.setBaudRate(self.baudrate):
            print(f"❌ Cannot set baudrate {self.baudrate}")
            self.port_handler.closePort()
            return False

        print(f"✓ Connected to {self.port} at {self.baudrate} baud")
        return True

    def read_all_positions(self):
        """Read current positions from all motors."""
        positions = {}

        for motor_id in self.motor_ids:
            pos, result, error = self.packet_handler.read2ByteTxRx(
                self.port_handler, motor_id, 36)

            if result == dxl.COMM_SUCCESS:
                positions[motor_id] = pos

                # Track changes
                if motor_id in self.previous_positions:
                    if pos != self.previous_positions[motor_id]:
                        self.change_count[motor_id] += 1

                # Track max delta from initial
                if motor_id in self.initial_positions:
                    delta = abs(pos - self.initial_positions[motor_id])
                    if delta > self.max_delta[motor_id]:
                        self.max_delta[motor_id] = delta

            time.sleep(0.001)  # Small delay between motors

        return positions

    def display(self, clear=True):
        """Display current positions and change detection."""
        if clear:
            # Clear screen
            print("\033[2J\033[H", end="")

        self.current_positions = self.read_all_positions()
        self.read_count += 1

        # Store initial positions on first read
        if not self.initial_positions:
            self.initial_positions = self.current_positions.copy()

        print("=" * 90)
        print(f"ENCODER CHANGE MONITOR - {datetime.now().strftime('%H:%M:%S')}")
        print(f"Port: {self.port} | Reads: {self.read_count}")
        print("=" * 90)
        print()
        print("INSTRUCTIONS: Manually move each joint and watch for position changes")
        print("Torque is DISABLED - joints should move freely by hand")
        print()

        # Header
        print(f"{'Motor':<18} {'Position':<10} {'Change':<8} {'Delta':<10} {'Changes':<10} {'Max Δ':<10}")
        print("-" * 90)

        # Display each motor
        for motor_id, name in zip(self.motor_ids, self.motor_names):
            if motor_id in self.current_positions:
                pos = self.current_positions[motor_id]
                initial = self.initial_positions.get(motor_id, pos)
                prev = self.previous_positions.get(motor_id, pos)

                # Calculate change from previous read
                change = pos - prev if motor_id in self.previous_positions else 0
                delta = pos - initial
                changes = self.change_count[motor_id]
                max_d = self.max_delta[motor_id]

                # Status indicators
                if change != 0:
                    change_str = f"{'↑' if change > 0 else '↓'} {abs(change):>5}"
                    change_indicator = "✓"
                else:
                    change_str = "   ---  "
                    change_indicator = "○"

                # Color coding for delta
                if abs(delta) > 100:
                    delta_str = f"⚠️  {delta:>6}"
                elif abs(delta) > 10:
                    delta_str = f"   {delta:>6}"
                else:
                    delta_str = f"   {delta:>6}"

                print(f"{name:<18} {pos:<10} {change_str:<8} {delta_str:<10} "
                      f"{changes:<10} {max_d:<10} {change_indicator}")
            else:
                print(f"{name:<18} ERROR")

        print()

        # Summary statistics
        total_changes = sum(self.change_count.values())
        total_max_delta = sum(self.max_delta.values())

        print("Summary:")
        print(f"  Total position changes: {total_changes}")
        print(f"  Total max delta: {total_max_delta}")

        if self.read_count > 10:
            if total_changes == 0:
                print()
                print("  ❌ NO CHANGES DETECTED!")
                print("  → Either you haven't moved the joints yet")
                print("  → OR positions are STUCK (encoder issue or stale data bug)")
            elif total_changes > 0 and total_changes < 10:
                print()
                print("  ⚠️  SOME changes detected but very few")
                print("  → Try moving joints more")
            else:
                print()
                print("  ✓ Changes detected - encoders are working!")

        print()
        print("Press Ctrl+C to stop")

        # Update previous positions
        self.previous_positions = self.current_positions.copy()

    def monitor(self, rate=10):
        """Monitor continuously at specified rate (Hz)."""
        self.running = True
        interval = 1.0 / rate

        print()
        print("Starting encoder monitor...")
        print(f"Update rate: {rate}Hz")
        print()
        time.sleep(1)

        try:
            while self.running:
                start_time = time.time()

                self.display()

                # Sleep to maintain rate
                elapsed = time.time() - start_time
                sleep_time = max(0, interval - elapsed)
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            print("\n\n" + "=" * 90)
            print("FINAL RESULTS")
            print("=" * 90)
            print()

            for motor_id, name in zip(self.motor_ids, self.motor_names):
                changes = self.change_count[motor_id]
                max_d = self.max_delta[motor_id]
                initial = self.initial_positions.get(motor_id, 0)
                final = self.current_positions.get(motor_id, 0)

                status = "✓ WORKING" if changes > 0 else "❌ STUCK"
                print(f"  {name:<18} {status:<12} Changes: {changes:<6} "
                      f"Range: {initial} → {final} (Δ{max_d})")

            print()
            total_changes = sum(self.change_count.values())
            if total_changes == 0:
                print("  ❌ NO encoder changes detected!")
                print("     → Possible causes:")
                print("     1. Joints not moved (try again)")
                print("     2. Hardware encoder issue")
                print("     3. Stale data bug in software")
            else:
                print(f"  ✓ Total changes: {total_changes}")
                print("     → Encoders are working correctly!")

            print()
        finally:
            self.disconnect()

    def disconnect(self):
        """Close connection."""
        self.running = False
        if self.port_handler:
            self.port_handler.closePort()
            print("✓ Disconnected")


def main():
    parser = argparse.ArgumentParser(
        description='Monitor encoder changes as you manually move joints',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This monitor tracks position changes in real-time as you manually move the arm.

With torque DISABLED, you can freely move joints by hand.
Watch the display to see if position encoders are updating.

Examples:
  uv run python monitor_encoder_changes.py
      Monitor at 10Hz (default)

  uv run python monitor_encoder_changes.py --rate 20
      Monitor at 20Hz for faster updates

  uv run python monitor_encoder_changes.py --port /dev/ttyUSB0
      Use different serial port
        """
    )

    parser.add_argument('--port', '-p', type=str,
                       default='/dev/tty.usbmodem5AE60822991',
                       help='Serial port (default: /dev/tty.usbmodem5AE60822991)')
    parser.add_argument('--baudrate', '-b', type=int, default=1000000,
                       help='Baudrate (default: 1000000)')
    parser.add_argument('--protocol', type=float, default=1.0, choices=[1.0, 2.0],
                       help='Dynamixel protocol version (default: 1.0)')
    parser.add_argument('--rate', '-r', type=int, default=10,
                       help='Update rate in Hz (default: 10)')

    args = parser.parse_args()

    print("\n" + "=" * 90)
    print("ENCODER CHANGE MONITOR")
    print("=" * 90 + "\n")

    monitor = EncoderMonitor(args.port, args.baudrate, args.protocol)

    if monitor.connect():
        monitor.monitor(args.rate)
    else:
        print("\n❌ Failed to connect to motors")
        sys.exit(1)


if __name__ == "__main__":
    main()
