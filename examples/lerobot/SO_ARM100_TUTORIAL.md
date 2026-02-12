# SO-ARM100 with LeRobot - Complete Tutorial

Complete guide for using your SO-ARM100 hardware with LeRobot.

## 📋 Table of Contents

1. [Quick Start](#quick-start)
2. [Hardware Setup](#hardware-setup)
3. [Basic Examples](#basic-examples)
4. [Advanced Topics](#advanced-topics)
5. [Common Issues](#common-issues)
6. [API Reference](#api-reference)

---

## 🚀 Quick Start

### Prerequisites

```bash
# Install lerobot
cd lerobot
uv pip install -e .

# Calibrate your robot (IMPORTANT!)
lerobot-calibrate --teleop.type=so100_leader \
                  --teleop.port=/dev/tty.usbmodem5AE60822991 \
                  --teleop.id=my_arm
```

### 30-Second Test

```python
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

config = SO100FollowerConfig(
    port="/dev/tty.usbmodem5AE60822991",
    id="my_arm",
)
robot = SO100Follower(config)
robot.connect()

# Read positions
obs = robot.get_observation()
print(obs)

robot.disconnect()
```

---

## 🔧 Hardware Setup

### SO-ARM100 Components

- **Leader Arm**: You move this by hand (torque disabled)
- **Follower Arm**: Moves automatically (torque enabled)
- **6 Motors**: STS3215 servos (Feetech Protocol)
  - shoulder_pan, shoulder_lift, elbow_flex
  - wrist_flex, wrist_roll, gripper

### Ports

Find your USB ports:
```bash
ls /dev/tty.usb*
# Example output:
# /dev/tty.usbmodem5A460814411  <- Follower
# /dev/tty.usbmodem5A460819811  <- Leader
```

### Calibration (REQUIRED)

```bash
# Leader arm (torque OFF - move by hand)
lerobot-calibrate --teleop.type=so100_leader \
                  --teleop.port=/dev/tty.usbmodem5A460819811 \
                  --teleop.id=leader

# Follower arm (torque ON - moves automatically)
lerobot-calibrate --robot.type=so100_follower \
                  --robot.port=/dev/tty.usbmodem5A460814411 \
                  --robot.id=follower
```

---

## 📚 Basic Examples

### Example 1: Connect and Read Positions

**File**: `tutorial_01_basic_connection.py`

```python
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

config = SO100FollowerConfig(
    port="/dev/tty.usbmodem5AE60822991",
    id="my_robot_arm",
    use_degrees=True,
)

robot = SO100Follower(config)
robot.connect()

# Read current positions
observation = robot.get_observation()
for key, value in observation.items():
    print(f"{key}: {value}")

robot.disconnect()
```

**Run it**:
```bash
uv run python examples/lerobot/tutorial_01_basic_connection.py
```

---

### Example 2: Send Goal Positions

**File**: `tutorial_02_send_goals.py`

```python
# Create goal action
goal_action = {
    "shoulder_pan.pos": 0.0,
    "shoulder_lift.pos": 0.2,
    "elbow_flex.pos": 0.3,
    "wrist_flex.pos": 0.0,
    "wrist_roll.pos": 0.0,
    "gripper.pos": 0.5,
}

# Send to robot
robot.send_action(goal_action)
time.sleep(5)  # Wait for motion
```

**Run it**:
```bash
uv run python examples/lerobot/tutorial_02_send_goals.py
```

---

### Example 3: Simple Teleoperation (Direct Joint Mirroring)

**File**: `tutorial_03_simple_teleoperation.py`

```python
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
from lerobot.teleoperators.so_leader import SO100Leader, SO100LeaderConfig

# Setup both arms
leader = SO100Leader(leader_config)
follower = SO100Follower(follower_config)

leader.connect()
follower.connect()

# Teleoperation loop
while True:
    # Read leader position
    leader_action = leader.get_action()

    # Send to follower (direct mirroring)
    follower.send_action(leader_action)

    time.sleep(1/30)  # 30Hz control
```

**Run it**:
```bash
uv run python examples/lerobot/tutorial_03_simple_teleoperation.py
```

---

### Example 4: End-Effector (Cartesian) Control

**File**: `tutorial_04_ee_control.py`

Control the gripper position in 3D space (x, y, z) instead of joint angles.

```python
from lerobot.model.kinematics import RobotKinematics
from lerobot.robots.so_follower.robot_kinematic_processor import InverseKinematicsEEToJoints

# Load URDF kinematics model
kinematics = RobotKinematics(
    urdf_path="./SO101/so101_new_calib.urdf",
    target_frame_name="gripper_frame_link",
    joint_names=list(robot.bus.motors.keys()),
)

# Create IK pipeline
ee_to_joints = RobotProcessorPipeline([
    InverseKinematicsEEToJoints(kinematics, ...)
])

# Move to Cartesian position
ee_action = {
    "end_effector.x": 0.2,  # 20cm forward
    "end_effector.y": 0.0,  # Centered
    "end_effector.z": 0.3,  # 30cm high
    "gripper.pos": 0.5,
}

# Convert to joint angles
joint_action = ee_to_joints((ee_action, current_obs))
robot.send_action(joint_action)
```

**Requirements**:
- Download URDF: https://github.com/TheRobotStudio/SO-ARM100/blob/main/Simulation/SO101/so101_new_calib.urdf
- Save to `./SO101/so101_new_calib.urdf`

**Run it**:
```bash
uv run python examples/lerobot/tutorial_04_ee_control.py
```

---

### Example 5: Record Demonstration Dataset

**File**: `tutorial_05_record_dataset.py`

Record demonstrations for training imitation learning policies.

```python
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.scripts.lerobot_record import record_loop

# Configure
NUM_EPISODES = 10
TASK_DESCRIPTION = "Pick red cube, place in box"
HF_REPO_ID = "username/my-dataset"

# Create dataset
dataset = LeRobotDataset.create(
    repo_id=HF_REPO_ID,
    fps=30,
    robot_type=follower.name,
    use_videos=True,
)

# Record episodes
for episode_idx in range(NUM_EPISODES):
    record_loop(
        robot=follower,
        teleop=leader,
        dataset=dataset,
        fps=30,
        control_time_s=60,
        single_task=TASK_DESCRIPTION,
    )
    dataset.save_episode()

dataset.finalize()
```

**Run it**:
```bash
uv run python examples/lerobot/tutorial_05_record_dataset.py
```

---

## 🎓 Advanced Topics

### Using Cameras

```python
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

camera_config = {
    "front": OpenCVCameraConfig(
        index_or_path=0,      # Camera index
        width=640,
        height=480,
        fps=30
    )
}

follower_config = SO100FollowerConfig(
    port="...",
    cameras=camera_config,  # Attach cameras
)
```

### Training a Policy

After recording a dataset:

```bash
# Train ACT policy
lerobot-train --dataset-repo-id username/my-dataset \
              --policy act \
              --env so100 \
              --num-epochs 1000

# Evaluate trained policy
lerobot-eval --policy-repo-id username/my-policy \
             --robot so100 \
             --num-episodes 10
```

### Custom Processing Pipelines

```python
from lerobot.processor import RobotProcessorPipeline

# Add custom processing steps
pipeline = RobotProcessorPipeline(
    steps=[
        ForwardKinematicsJointsToEE(...),
        CustomNormalization(...),
        CustomFilter(...),
    ]
)

# Apply to data
processed_action = pipeline(raw_action)
```

---

## ⚠️ Common Issues

### 1. Motors Not Moving

**Symptom**: Positions don't change

**Causes**:
- ✓ Torque disabled (expected after calibration)
- ✓ Angle limits too restrictive (0-1 instead of 0-4095)
- ✓ No power (0.0V voltage reading)

**Solution**:
```bash
# Run calibration to enable torque
lerobot-calibrate --robot.type=so100_follower \
                  --robot.port=YOUR_PORT
```

### 2. Connection Failed

**Symptom**: `Cannot open port`

**Solution**:
```bash
# Check USB ports
ls /dev/tty.usb*

# Check permissions (Linux/Mac)
sudo chmod 666 /dev/tty.usbmodem5AE60822991

# Try different baudrate (if needed)
config = SO100FollowerConfig(..., baudrate=57600)
```

### 3. Positions Frozen (Stale Data Bug)

**Symptom**: Positions don't update even when moving joints

**Cause**: GroupSyncRead caching issue in `lerobot/src/lerobot/motors/motors_bus.py:1103`

**Solution**: Use the monitoring script to verify:
```bash
uv run python examples/lerobot/monitor_encoder_changes.py
```

See `SYNC_READ_BUG.md` for detailed analysis and fix.

### 4. Import Errors

**Symptom**: `ModuleNotFoundError: No module named 'lerobot'`

**Solution**:
```bash
# Ensure lerobot is installed
cd lerobot
uv pip install -e .

# Or use uv run
uv run python your_script.py
```

---

## 📖 API Reference

### SO100Follower

```python
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

config = SO100FollowerConfig(
    port="/dev/tty.usbmodem...",
    id="my_robot",
    use_degrees=True,           # Display in degrees (vs radians)
    cameras={...},              # Optional camera config
)

robot = SO100Follower(config)
robot.connect()                 # Connect to hardware
robot.is_connected              # Check connection status

# Read positions
obs = robot.get_observation()   # Returns dict {motor_name.pos: value}

# Send goal positions
action = {"motor_name.pos": value, ...}
robot.send_action(action)       # Non-blocking

robot.disconnect()              # Disconnect
```

### SO100Leader

```python
from lerobot.teleoperators.so_leader import SO100Leader, SO100LeaderConfig

config = SO100LeaderConfig(
    port="/dev/tty.usbmodem...",
    id="leader_arm",
)

leader = SO100Leader(config)
leader.connect()

# Read current position (teleoperation)
action = leader.get_action()    # Returns dict {motor_name.pos: value}

leader.disconnect()
```

### Motor Names

All SO-ARM100 arms have these 6 motors:

```python
motor_names = [
    "shoulder_pan",      # Base rotation
    "shoulder_lift",     # Shoulder pitch
    "elbow_flex",        # Elbow pitch
    "wrist_flex",        # Wrist pitch
    "wrist_roll",        # Wrist roll
    "gripper",           # Gripper open/close
]
```

### Position Values

- **Normalized**: -1.0 to 1.0 (typical range)
- **Mapping**: Depends on calibration data
- **Units**: Dimensionless (mapped to motor encoder counts internally)

---

## 🔗 Resources

- **SO-ARM100 Repository**: https://github.com/TheRobotStudio/SO-ARM100
- **LeRobot Documentation**: https://huggingface.co/docs/lerobot
- **URDF Files**: https://github.com/TheRobotStudio/SO-ARM100/tree/main/Simulation/SO101
- **Example Datasets**: https://huggingface.co/datasets?search=lerobot

---

## 📝 Tutorial Files Summary

| File | Description | Hardware Required |
|------|-------------|-------------------|
| `tutorial_01_basic_connection.py` | Connect and read positions | 1x SO-ARM100 |
| `tutorial_02_send_goals.py` | Send goal positions | 1x SO-ARM100 Follower |
| `tutorial_03_simple_teleoperation.py` | Direct joint mirroring | Leader + Follower |
| `tutorial_04_ee_control.py` | Cartesian space control | 1x SO-ARM100 Follower + URDF |
| `tutorial_05_record_dataset.py` | Record demonstrations | Leader + Follower + Camera (opt) |

---

## 🤝 Need Help?

1. Check `POSITION_NOT_CHANGING.md` for debugging position issues
2. Check `SYNC_READ_BUG.md` for technical details on stale data bug
3. Use monitoring scripts:
   - `monitor_motors.py` - Real-time position monitor
   - `monitor_encoder_changes.py` - Detect position changes
   - `check_torque_status.py` - Check if torque enabled

---

**Happy robot coding! 🤖**
