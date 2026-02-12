#!/usr/bin/env python3
"""
EXAMPLE 5: Recording Demonstration Dataset
==========================================

This example shows how to record demonstrations for training policies.
Record episodes by teleoperating the robot, then use the dataset for training.

Hardware: SO-ARM100 Leader + SO-ARM100 Follower + Camera (optional)
"""

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.pipeline_features import aggregate_pipeline_dataset_features, create_initial_features
from lerobot.datasets.utils import combine_feature_dicts
from lerobot.processor import RobotProcessorPipeline
from lerobot.processor.converters import observation_to_transition, transition_to_observation
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
from lerobot.robots.so_follower.robot_kinematic_processor import ForwardKinematicsJointsToEE
from lerobot.scripts.lerobot_record import record_loop
from lerobot.teleoperators.so_leader import SO100Leader, SO100LeaderConfig
from lerobot.utils.control_utils import init_keyboard_listener
from lerobot.model.kinematics import RobotKinematics

# ============================================================================
# CONFIGURATION
# ============================================================================

NUM_EPISODES = 10           # Number of demonstrations to record
FPS = 30                    # Recording frequency
EPISODE_TIME_SEC = 60       # Max time per episode
RESET_TIME_SEC = 30         # Time to reset environment between episodes
TASK_DESCRIPTION = "Pick up the red cube and place it in the box"
HF_REPO_ID = "username/my-robot-dataset"  # HuggingFace repo (or local path)

# ============================================================================
# STEP 1: Configure hardware
# ============================================================================

# Camera (optional but recommended)
camera_config = {
    "front": OpenCVCameraConfig(
        index_or_path=0,        # Camera index (0 = default webcam)
        width=640,
        height=480,
        fps=FPS
    )
}

# Follower arm (the one doing the task)
follower_config = SO100FollowerConfig(
    port="/dev/tty.usbmodem5A460814411",
    id="follower_arm",
    cameras=camera_config,  # Attach camera to follower
    use_degrees=True,
)

# Leader arm (you control this by hand)
leader_config = SO100LeaderConfig(
    port="/dev/tty.usbmodem5A460819811",
    id="leader_arm",
)

# ============================================================================
# STEP 2: Initialize hardware
# ============================================================================

follower = SO100Follower(follower_config)
leader = SO100Leader(leader_config)

# Load kinematics for end-effector coordinates (optional)
# Download URDF: https://github.com/TheRobotStudio/SO-ARM100
follower_kinematics = RobotKinematics(
    urdf_path="./SO101/so101_new_calib.urdf",
    target_frame_name="gripper_frame_link",
    joint_names=list(follower.bus.motors.keys()),
)

# ============================================================================
# STEP 3: Create processing pipeline (optional)
# ============================================================================

# This pipeline adds end-effector coordinates to observations
follower_joints_to_ee = RobotProcessorPipeline(
    steps=[
        ForwardKinematicsJointsToEE(
            kinematics=follower_kinematics,
            motor_names=list(follower.bus.motors.keys())
        ),
    ],
    to_transition=observation_to_transition,
    to_output=transition_to_observation,
)

# ============================================================================
# STEP 4: Create dataset
# ============================================================================

dataset = LeRobotDataset.create(
    repo_id=HF_REPO_ID,
    fps=FPS,
    features=combine_feature_dicts(
        # Action features from leader
        create_initial_features(action=leader.action_features),
        # Observation features from follower (with EE coordinates)
        aggregate_pipeline_dataset_features(
            pipeline=follower_joints_to_ee,
            initial_features=create_initial_features(
                observation=follower.observation_features
            ),
            use_videos=True,  # Save camera frames as videos
        ),
    ),
    robot_type=follower.name,
    use_videos=True,
    image_writer_threads=4,  # Parallel video encoding
)

# ============================================================================
# STEP 5: Connect hardware
# ============================================================================

leader.connect()
follower.connect()

if not leader.is_connected or not follower.is_connected:
    raise ValueError("Failed to connect to robot or teleoperator!")

print("✓ Connected to hardware")

# ============================================================================
# STEP 6: Initialize keyboard controls
# ============================================================================

listener, events = init_keyboard_listener()

print("\n" + "=" * 70)
print("KEYBOARD CONTROLS:")
print("=" * 70)
print("  SPACE     - Start/stop recording episode")
print("  ESCAPE    - Stop recording completely")
print("  R         - Re-record current episode")
print("=" * 70)
print()

# ============================================================================
# STEP 7: Main recording loop
# ============================================================================

print(f"Recording {NUM_EPISODES} episodes...")
print(f"Task: {TASK_DESCRIPTION}")
print()

episode_idx = 0

while episode_idx < NUM_EPISODES and not events["stop_recording"]:
    print(f"\n{'='*70}")
    print(f"EPISODE {episode_idx + 1} / {NUM_EPISODES}")
    print(f"{'='*70}")
    print("\nPress SPACE to start recording...")

    # Record one episode
    record_loop(
        robot=follower,
        events=events,
        fps=FPS,
        teleop=leader,
        dataset=dataset,
        control_time_s=EPISODE_TIME_SEC,
        single_task=TASK_DESCRIPTION,
        display_data=True,
        robot_observation_processor=follower_joints_to_ee,
    )

    # Handle re-recording
    if events["rerecord_episode"]:
        print("\nRe-recording episode...")
        events["rerecord_episode"] = False
        events["exit_early"] = False
        dataset.clear_episode_buffer()
        continue

    # Save episode
    dataset.save_episode()
    print(f"✓ Episode {episode_idx + 1} saved")

    episode_idx += 1

    # Reset environment between episodes
    if episode_idx < NUM_EPISODES and not events["stop_recording"]:
        print(f"\nReset the environment for next episode")
        print("Press SPACE when ready...")

        record_loop(
            robot=follower,
            events=events,
            fps=FPS,
            teleop=leader,
            control_time_s=RESET_TIME_SEC,
            single_task=TASK_DESCRIPTION,
            display_data=True,
            robot_observation_processor=follower_joints_to_ee,
        )

# ============================================================================
# STEP 8: Clean up and save
# ============================================================================

print("\n" + "=" * 70)
print("FINALIZING DATASET")
print("=" * 70)

leader.disconnect()
follower.disconnect()
listener.stop()

# Finalize dataset (creates metadata, statistics, etc.)
dataset.finalize()

# Push to HuggingFace Hub (optional)
# dataset.push_to_hub()

print(f"\n✓ Dataset saved: {HF_REPO_ID}")
print(f"  Total episodes: {episode_idx}")
print(f"  FPS: {FPS}")

# ============================================================================
# WHAT GETS SAVED:
# ============================================================================
#
# Dataset structure:
#   my-robot-dataset/
#   ├── data/
#   │   └── chunk-000/
#   │       └── episode_*.parquet     # Joint positions, EE positions
#   ├── videos/
#   │   └── chunk-000/
#   │       └── episode_*/
#   │           └── frame_*.png       # Camera frames
#   └── meta/
#       ├── info.json                 # Dataset metadata
#       ├── tasks.json                # Task descriptions
#       └── stats.json                # Statistics
#
# ============================================================================
# NEXT STEPS:
# ============================================================================
#
# 1. Train a policy on this dataset:
#    lerobot-train --dataset-repo-id username/my-robot-dataset \
#                  --policy act \
#                  --env so100
#
# 2. Evaluate the trained policy:
#    lerobot-eval --policy-repo-id username/my-robot-policy \
#                 --robot so100 \
#                 --num-episodes 10
#
# 3. Replay demonstrations:
#    lerobot-replay --dataset-repo-id username/my-robot-dataset \
#                   --episode-index 0
