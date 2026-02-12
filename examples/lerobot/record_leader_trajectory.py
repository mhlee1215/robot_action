#!/usr/bin/env python3
"""
Record trajectories from SO-100 Leader arm for demonstration collection.

This script continuously reads positions from the leader arm and can save
them for later replay or dataset creation.

Usage:
    python record_leader_trajectory.py --port /dev/tty.usbmodem58760431551 --duration 10
    python record_leader_trajectory.py --port /dev/tty.usbmodem58760431551 --output demo.npz
"""

import sys
import time
import argparse
import numpy as np
from datetime import datetime

try:
    from lerobot.teleoperators.so_leader import SO100LeaderConfig, SO100Leader
except ImportError:
    print("❌ lerobot not installed or SO100Leader not available")
    print("Install with: pip install lerobot")
    sys.exit(1)


class TrajectoryRecorder:
    def __init__(self, port, arm_id="recorder"):
        self.port = port
        self.arm_id = arm_id
        self.leader = None
        self.recording = False
        self.trajectory = []

    def connect(self):
        """Connect to the leader arm."""
        print(f"Connecting to SO-100 Leader arm on {self.port}...")

        config = SO100LeaderConfig(
            port=self.port,
            id=self.arm_id,
        )

        self.leader = SO100Leader(config)

        try:
            self.leader.connect(calibrate=False)
            print(f"✓ Connected to {self.port}")
            print(f"  Arm ID: {self.arm_id}")
            print(f"  Motors: {len(self.leader.motor_names)} ({', '.join(self.leader.motor_names)})")
            return True
        except Exception as e:
            print(f"❌ Failed to connect: {e}")
            return False

    def record(self, duration=None, rate=30):
        """
        Record trajectory from the leader arm.

        Args:
            duration: Recording duration in seconds (None = until Ctrl+C)
            rate: Recording rate in Hz
        """
        self.trajectory = []
        self.recording = True
        interval = 1.0 / rate

        print()
        print("=" * 80)
        print(f"RECORDING TRAJECTORY at {rate}Hz")
        if duration:
            print(f"Duration: {duration} seconds")
        else:
            print("Duration: Until Ctrl+C")
        print("=" * 80)
        print()

        start_time = time.time()

        try:
            while self.recording:
                loop_start = time.time()

                # Read current state
                state = self.leader.read()

                if state is not None:
                    # Convert state dict to array
                    positions = np.array([state[name] for name in self.leader.motor_names])

                    # Record timestamp and positions
                    timestamp = time.time() - start_time
                    self.trajectory.append({
                        'timestamp': timestamp,
                        'positions': positions,
                        'state': state.copy()
                    })

                    # Display progress
                    print(f"\r  Recording... {len(self.trajectory)} frames ({timestamp:.2f}s)", end="", flush=True)

                    # Check duration
                    if duration and timestamp >= duration:
                        break

                # Maintain rate
                elapsed = time.time() - loop_start
                sleep_time = max(0, interval - elapsed)
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            print("\n\n✓ Recording stopped by user")

        self.recording = False

        print()
        print("=" * 80)
        print(f"RECORDING COMPLETE")
        print(f"  Frames: {len(self.trajectory)}")
        print(f"  Duration: {self.trajectory[-1]['timestamp']:.2f}s" if self.trajectory else "  Duration: 0.00s")
        print(f"  Average rate: {len(self.trajectory) / self.trajectory[-1]['timestamp']:.1f}Hz" if self.trajectory else "")
        print("=" * 80)
        print()

    def save(self, output_path):
        """Save trajectory to file."""
        if not self.trajectory:
            print("❌ No trajectory to save")
            return False

        print(f"Saving trajectory to {output_path}...")

        # Convert trajectory to numpy arrays
        timestamps = np.array([frame['timestamp'] for frame in self.trajectory])
        positions = np.stack([frame['positions'] for frame in self.trajectory])

        # Save as npz
        np.savez(
            output_path,
            timestamps=timestamps,
            positions=positions,
            motor_names=self.leader.motor_names,
            metadata={
                'port': self.port,
                'arm_id': self.arm_id,
                'num_frames': len(self.trajectory),
                'duration': timestamps[-1],
                'recording_date': datetime.now().isoformat(),
            }
        )

        print(f"✓ Saved {len(self.trajectory)} frames to {output_path}")
        print(f"  File size: {np.load(output_path).files}")
        return True

    def disconnect(self):
        """Disconnect from the leader arm."""
        if self.leader:
            try:
                self.leader.disconnect()
                print("✓ Disconnected")
            except Exception as e:
                print(f"⚠️  Error disconnecting: {e}")


def main():
    parser = argparse.ArgumentParser(
        description='Record trajectories from SO-100 Leader arm',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python record_leader_trajectory.py --port /dev/tty.usbmodem58760431551 --duration 10
      Record for 10 seconds at 30Hz

  python record_leader_trajectory.py --port /dev/tty.usbmodem58760431551 --output demo.npz
      Record until Ctrl+C and save to demo.npz

  python record_leader_trajectory.py --port /dev/tty.usbmodem58760431551 --rate 60
      Record at 60Hz
        """
    )

    parser.add_argument('--port', '-p', type=str, required=True,
                       help='Serial port (e.g., /dev/tty.usbmodem58760431551)')
    parser.add_argument('--id', type=str, default='recorder',
                       help='Arm ID (default: recorder)')
    parser.add_argument('--duration', '-d', type=float, default=None,
                       help='Recording duration in seconds (default: until Ctrl+C)')
    parser.add_argument('--rate', '-r', type=int, default=30,
                       help='Recording rate in Hz (default: 30)')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Output file path (default: trajectory_YYYYMMDD_HHMMSS.npz)')

    args = parser.parse_args()

    # Generate output filename if not provided
    if args.output is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.output = f"trajectory_{timestamp}.npz"

    print("\n" + "=" * 80)
    print("SO-100 LEADER ARM TRAJECTORY RECORDER")
    print("=" * 80 + "\n")

    recorder = TrajectoryRecorder(args.port, args.id)

    if not recorder.connect():
        print("\n❌ Failed to connect to leader arm")
        sys.exit(1)

    try:
        # Record trajectory
        recorder.record(duration=args.duration, rate=args.rate)

        # Save trajectory
        if recorder.trajectory:
            recorder.save(args.output)
        else:
            print("⚠️  No frames recorded")

    finally:
        recorder.disconnect()


if __name__ == "__main__":
    main()
