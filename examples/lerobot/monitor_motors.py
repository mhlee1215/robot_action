#!/usr/bin/env python3
"""
Real-time motor position monitor.
Displays current position of all connected motors with live updates.

Usage:
    python monitor_motors.py --port /dev/tty.usbmodem5AE60822991
    python monitor_motors.py --port /dev/tty.usbmodem5AE60822991 --rate 20  # 20Hz update
"""

import sys
import time
import argparse
from datetime import datetime

try:
    import dynamixel_sdk as dxl
except ImportError:
    print("❌ dynamixel_sdk not installed")
    print("Install with: pip install dynamixel-sdk")
    sys.exit(1)


class MotorMonitor:
    def __init__(self, port, baudrate=1000000, protocol=1.0):
        self.port = port
        self.baudrate = baudrate
        self.protocol = protocol

        self.port_handler = dxl.PortHandler(port)
        self.packet_handler = dxl.PacketHandler(protocol)

        self.motors = {}
        self.running = False

    def connect(self):
        """Connect to motors and discover them."""
        if not self.port_handler.openPort():
            print(f"❌ Cannot open port {self.port}")
            return False

        if not self.port_handler.setBaudRate(self.baudrate):
            print(f"❌ Cannot set baudrate {self.baudrate}")
            self.port_handler.closePort()
            return False

        print(f"✓ Connected to {self.port} at {self.baudrate} baud")

        # Discover motors
        print("Scanning for motors...", end=" ", flush=True)

        if self.protocol == 1.0:
            # Protocol 1.0 - ping individual IDs
            for motor_id in range(1, 25):
                model_number, result, error = self.packet_handler.ping(self.port_handler, motor_id)
                if result == dxl.COMM_SUCCESS:
                    self.motors[motor_id] = {
                        'model': model_number,
                        'position': 0,
                        'goal_position': 0,
                        'moving': 0,
                        'load': 0,
                    }
        else:
            # Protocol 2.0 - broadcast ping
            data_list, comm = self.packet_handler.broadcastPing(self.port_handler)
            if comm == dxl.COMM_SUCCESS and data_list:
                for motor_id, info in data_list.items():
                    self.motors[motor_id] = {
                        'model': info[0],
                        'position': 0,
                        'goal_position': 0,
                        'moving': 0,
                        'load': 0,
                    }

        if not self.motors:
            print("❌ No motors found")
            return False

        print(f"✓ Found {len(self.motors)} motor(s)")
        print(f"   IDs: {list(self.motors.keys())}")
        return True

    def read_positions(self):
        """Read current position and status from all motors."""
        for motor_id in self.motors.keys():
            try:
                # Read Present Position
                if self.protocol == 1.0:
                    # Protocol 1.0 - 2 bytes
                    pos, result, error = self.packet_handler.read2ByteTxRx(
                        self.port_handler, motor_id, 36)
                    if result == dxl.COMM_SUCCESS:
                        self.motors[motor_id]['position'] = pos

                    # Add small delay between reads to avoid communication errors
                    time.sleep(0.005)

                    # Read Goal Position
                    goal, result, error = self.packet_handler.read2ByteTxRx(
                        self.port_handler, motor_id, 30)
                    if result == dxl.COMM_SUCCESS:
                        self.motors[motor_id]['goal_position'] = goal

                    time.sleep(0.005)

                    # Read Moving
                    moving, result, error = self.packet_handler.read1ByteTxRx(
                        self.port_handler, motor_id, 46)
                    if result == dxl.COMM_SUCCESS:
                        self.motors[motor_id]['moving'] = moving

                    time.sleep(0.005)

                    # Read Load
                    load, result, error = self.packet_handler.read2ByteTxRx(
                        self.port_handler, motor_id, 40)
                    if result == dxl.COMM_SUCCESS:
                        self.motors[motor_id]['load'] = load

                else:
                    # Protocol 2.0 - 4 bytes
                    pos, result, error = self.packet_handler.read4ByteTxRx(
                        self.port_handler, motor_id, 132)
                    if result == dxl.COMM_SUCCESS:
                        self.motors[motor_id]['position'] = pos

                    time.sleep(0.005)

                    # Read Goal Position
                    goal, result, error = self.packet_handler.read4ByteTxRx(
                        self.port_handler, motor_id, 116)
                    if result == dxl.COMM_SUCCESS:
                        self.motors[motor_id]['goal_position'] = goal

                    time.sleep(0.005)

                    # Read Moving
                    moving, result, error = self.packet_handler.read1ByteTxRx(
                        self.port_handler, motor_id, 122)
                    if result == dxl.COMM_SUCCESS:
                        self.motors[motor_id]['moving'] = moving

                # Small delay between motors
                time.sleep(0.01)

            except Exception as e:
                # Skip errors and continue
                pass

    def display(self, clear=True):
        """Display motor positions."""
        if clear:
            # Clear screen (works on Unix/Linux/Mac and Windows)
            print("\033[2J\033[H", end="")

        print("=" * 80)
        print(f"MOTOR POSITION MONITOR - {datetime.now().strftime('%H:%M:%S')}")
        print(f"Port: {self.port} | Baudrate: {self.baudrate} | Protocol: {self.protocol}")
        print("=" * 80)
        print()

        print(f"{'ID':<6} {'Model':<8} {'Position':<12} {'Goal':<12} {'Delta':<10} {'Status':<10} {'Load':<10}")
        print("-" * 80)

        for motor_id in sorted(self.motors.keys()):
            info = self.motors[motor_id]
            pos = info['position']
            goal = info['goal_position']
            delta = abs(pos - goal)
            moving_status = "MOVING" if info['moving'] else "STOPPED"

            # Calculate load direction for Protocol 1.0
            load = info['load']
            if self.protocol == 1.0:
                direction = "CCW" if load & 0x400 else "CW"
                load_value = load & 0x3FF
                load_str = f"{load_value:4d} {direction}"
            else:
                load_str = f"{load:6d}"

            # Color coding for delta
            if delta > 100:
                delta_str = f"⚠️  {delta:6d}"
            elif delta > 10:
                delta_str = f"   {delta:6d}"
            else:
                delta_str = f"   {delta:6d}"

            print(f"{motor_id:<6} {info['model']:<8} {pos:<12} {goal:<12} {delta_str:<10} {moving_status:<10} {load_str:<10}")

        print()
        print("Press Ctrl+C to stop")

    def monitor(self, rate=10):
        """Monitor motors continuously at specified rate (Hz)."""
        self.running = True
        interval = 1.0 / rate

        try:
            while self.running:
                start_time = time.time()

                self.read_positions()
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
        """Close connection."""
        self.running = False
        if self.port_handler:
            self.port_handler.closePort()
            print("✓ Disconnected")


def main():
    parser = argparse.ArgumentParser(
        description='Monitor Dynamixel motor positions in real-time',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python monitor_motors.py --port /dev/tty.usbmodem5AE60822991
      Monitor motors at 10Hz (default)

  python monitor_motors.py --port /dev/tty.usbmodem5AE60822991 --rate 20
      Monitor at 20Hz update rate

  python monitor_motors.py --port /dev/ttyUSB0 --baudrate 57600
      Monitor at specific baudrate
        """
    )

    parser.add_argument('--port', '-p', type=str, required=True,
                       help='Serial port (e.g., /dev/ttyUSB0, /dev/tty.usbmodem5AE60822991)')
    parser.add_argument('--baudrate', '-b', type=int, default=1000000,
                       help='Baudrate (default: 1000000)')
    parser.add_argument('--protocol', type=float, default=1.0, choices=[1.0, 2.0],
                       help='Dynamixel protocol version (default: 1.0)')
    parser.add_argument('--rate', '-r', type=int, default=10,
                       help='Update rate in Hz (default: 10)')

    args = parser.parse_args()

    print("\n" + "=" * 80)
    print("DYNAMIXEL MOTOR POSITION MONITOR")
    print("=" * 80 + "\n")

    monitor = MotorMonitor(args.port, args.baudrate, args.protocol)

    if monitor.connect():
        print("\nStarting monitor...")
        time.sleep(1)
        monitor.monitor(args.rate)
    else:
        print("\n❌ Failed to connect to motors")
        sys.exit(1)


if __name__ == "__main__":
    main()
