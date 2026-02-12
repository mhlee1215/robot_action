#!/usr/bin/env python3
"""
Fixed SO100Leader monitor that properly validates data availability.

This demonstrates the CORRECT way to use GroupSyncRead by checking
isAvailable() before calling getData().
"""

import sys
import time
from datetime import datetime

try:
    from lerobot.teleoperators.so_leader import SO100LeaderConfig, SO100Leader
    from lerobot.motors.utils import get_address
except ImportError:
    print("❌ lerobot not installed")
    sys.exit(1)


class FixedLeaderMonitor:
    """Monitor that properly checks data availability to avoid stale reads."""

    def __init__(self, port, arm_id="fixed_monitor"):
        self.port = port
        self.arm_id = arm_id
        self.leader = None
        self.running = False

        # Statistics
        self.stats = {
            'total_reads': 0,
            'successful_reads': 0,
            'stale_data_detected': 0,
            'communication_errors': 0,
        }

    def connect(self):
        """Connect to the leader arm."""
        print(f"Connecting to SO-100 Leader arm on {self.port}...")

        config = SO100LeaderConfig(port=self.port, id=self.arm_id)
        self.leader = SO100Leader(config)

        try:
            self.leader.connect(calibrate=False)
            print(f"✓ Connected to {self.port}")
            return True
        except Exception as e:
            print(f"❌ Failed to connect: {e}")
            return False

    def read_with_validation(self):
        """
        Read positions with proper validation of data availability.

        Returns:
            tuple: (action_dict, validation_results)
        """
        bus = self.leader.bus
        motor_ids = [bus.motors[name].id for name in bus.motors.keys()]
        motor_names = list(bus.motors.keys())

        # Get Present_Position address
        model = list(bus.motors.values())[0].model
        addr, length = get_address(bus.model_ctrl_table, model, "Present_Position")

        # Setup and execute sync read
        bus._setup_sync_reader(motor_ids, addr, length)
        comm = bus.sync_reader.txRxPacket()

        self.stats['total_reads'] += 1

        # Validate each motor's data
        validation = {}
        action = {}

        if comm == 0:  # COMM_SUCCESS
            self.stats['successful_reads'] += 1

            for motor_id, motor_name in zip(motor_ids, motor_names):
                # KEY FIX: Check if data is available!
                is_available = bus.sync_reader.isAvailable(motor_id, addr, length)

                if is_available:
                    # Data is fresh - read it
                    raw_value = bus.sync_reader.getData(motor_id, addr, length)

                    # Normalize if needed
                    if motor_name in bus.calib_data:
                        calib = bus.calib_data[motor_name]
                        value = (raw_value - calib["offset"]) * calib["drive_mode"]
                    else:
                        value = raw_value

                    action[f"{motor_name}.pos"] = value
                    validation[motor_name] = 'FRESH'
                else:
                    # Data is stale/cached - mark it!
                    raw_value = bus.sync_reader.getData(motor_id, addr, length)
                    action[f"{motor_name}.pos"] = float('nan')  # Mark as invalid
                    validation[motor_name] = 'STALE'
                    self.stats['stale_data_detected'] += 1

        else:
            # Communication error
            self.stats['communication_errors'] += 1
            for motor_name in motor_names:
                action[f"{motor_name}.pos"] = float('nan')
                validation[motor_name] = f'ERROR({comm})'

        return action, validation

    def display(self, clear=True):
        """Display current arm state with validation status."""
        if clear:
            print("\033[2J\033[H", end="")

        action, validation = self.read_with_validation()

        print("=" * 90)
        print(f"FIXED SO-100 LEADER MONITOR - {datetime.now().strftime('%H:%M:%S')}")
        print(f"Port: {self.port} | ID: {self.arm_id}")
        print("=" * 90)
        print()

        # Display positions with validation status
        print(f"{'Motor':<20} {'Position':<15} {'Status':<15} {'Notes':<20}")
        print("-" * 90)

        for key, value in action.items():
            motor_name = key.replace('.pos', '')
            status = validation.get(motor_name, 'UNKNOWN')

            # Color coding
            if status == 'FRESH':
                status_str = "✓ FRESH"
                notes = ""
            elif status == 'STALE':
                status_str = "⚠️  STALE"
                notes = "(cached data!)"
            else:
                status_str = f"❌ {status}"
                notes = "(comm error)"

            if str(value) == 'nan':
                value_str = "N/A"
            else:
                value_str = f"{value:.4f}"

            print(f"{motor_name:<20} {value_str:<15} {status_str:<15} {notes:<20}")

        print()

        # Display statistics
        print("Statistics:")
        print(f"  Total reads: {self.stats['total_reads']}")
        print(f"  Successful: {self.stats['successful_reads']}")
        print(f"  Stale data: {self.stats['stale_data_detected']}")
        print(f"  Comm errors: {self.stats['communication_errors']}")

        if self.stats['total_reads'] > 0:
            fresh_rate = (self.stats['successful_reads'] * 6 - self.stats['stale_data_detected']) / (self.stats['total_reads'] * 6) * 100
            print(f"  Fresh data rate: {fresh_rate:.1f}%")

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
    import argparse

    parser = argparse.ArgumentParser(
        description='Monitor SO-100 Leader with proper data validation',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
This monitor checks isAvailable() before reading data to detect stale/cached values.

Examples:
  python fixed_leader_monitor.py --port /dev/tty.usbmodem58760431551
      Monitor with data validation at 10Hz

  python fixed_leader_monitor.py --port /dev/tty.usbmodem58760431551 --rate 30
      Monitor at 30Hz
        """
    )

    parser.add_argument('--port', '-p', type=str, required=True,
                       help='Serial port')
    parser.add_argument('--id', type=str, default='fixed_monitor',
                       help='Arm ID')
    parser.add_argument('--rate', '-r', type=int, default=10,
                       help='Update rate in Hz (default: 10)')

    args = parser.parse_args()

    print("\n" + "=" * 90)
    print("FIXED SO-100 LEADER MONITOR (with data validation)")
    print("=" * 90 + "\n")

    monitor = FixedLeaderMonitor(args.port, args.id)

    if monitor.connect():
        print("\nStarting monitor with validation...")
        time.sleep(1)
        monitor.monitor(args.rate)
    else:
        print("\n❌ Failed to connect to leader arm")
        sys.exit(1)


if __name__ == "__main__":
    main()
