import time
from datetime import datetime

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig


def main():
    # find ports using lerobot-find-port
    follower_port = "/dev/tty.usbmodem5AE60824791"  # something like "/dev/tty.usbmodem58760431631"

    # the robot ids are used the load the right calibration files
    follower_id = "my_awesome_follower_arm"  # something like "follower_so100"

    # Robot and environment configuration
    # Camera keys must match the name and resolutions of the ones used for training!
    # You can check the camera keys expected by a model in the info.json card on the model card on the Hub
    camera_config = {
        "camera1": OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=30),
        "camera2": OpenCVCameraConfig(index_or_path=1, width=640, height=480, fps=30),
    }

    robot_cfg = SO100FollowerConfig(port=follower_port, id=follower_id, cameras=camera_config)
    robot = SO100Follower(robot_cfg)
    robot.connect()

    if not robot.is_connected:
        print("❌ Failed to connect to robot!")
        return

    print("✓ Connected to SO-ARM100")

    # Disable torque on all motors so you can move them manually
    print("Disabling torque on all motors...")
    try:
        # Create a dict with all motors set to 0 (torque disabled)
        torque_values = {motor_name: 0 for motor_name in robot.bus.motors.keys()}
        robot.bus.sync_write("Torque_Enable", torque_values, normalize=False)
        print("✓ Torque disabled - you can now move joints by hand")
    except Exception as e:
        print(f"⚠️  Warning: Could not disable torque: {e}")

    print("\nReading observations continuously...")
    print("Manually move the robot joints to see position changes")
    print("Press Ctrl+C to stop\n")
    print("=" * 80)

    iteration = 0
    try:
        while True:
            start_time = time.perf_counter()

            # Read observation
            obs = robot.get_observation()

            # Print header every 20 iterations for readability
            if iteration % 20 == 0:
                print()
                print(f"{'Time':<12} {'Iteration':<12} {'Motor':<20} {'Position':<15}")
                print("-" * 80)

            # Get current time
            current_time = datetime.now().strftime("%H:%M:%S.%f")[:-3]

            # Print joint positions (skip camera data)
            for key, value in obs.items():
                if "camera" not in key:  # Skip camera frames
                    if hasattr(value, "item"):  # torch tensor
                        value = value.item()
                    print(f"{current_time:<12} {iteration:<12} {key:<20} {value:<15.6f}")

            iteration += 1

            # Sleep to control update rate (10Hz = 0.1s)
            elapsed = time.perf_counter() - start_time
            sleep_time = max(0, 0.5 - elapsed)
            time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n\n" + "=" * 80)
        print(f"✓ Stopped after {iteration} iterations")
        print("=" * 80)

    finally:
        # Re-enable torque before disconnecting (optional)
        print("\nRe-enabling torque on all motors...")
        try:
            # Create a dict with all motors set to 1 (torque enabled)
            torque_values = {motor_name: 1 for motor_name in robot.bus.motors.keys()}
            robot.bus.sync_write("Torque_Enable", torque_values, normalize=False)
            print("✓ Torque re-enabled")
        except Exception as e:
            print(f"⚠️  Warning: Could not re-enable torque: {e}")

        robot.disconnect()
        print("✓ Disconnected from robot")


if __name__ == "__main__":
    main()
