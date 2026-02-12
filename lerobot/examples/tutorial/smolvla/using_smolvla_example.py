import torch

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.utils import hw_to_dataset_features
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig
import cv2

MAX_EPISODES = 20
MAX_STEPS_PER_EPISODE = 20


def main():
    device = torch.device("mps")  # or "cuda" or "cpu"
    model_id = "lerobot/smolvla_base"

    model = SmolVLAPolicy.from_pretrained(model_id)
    print(model.config.input_features)
    print(model.config.output_features)
    preprocess, postprocess = make_pre_post_processors(
        model.config,
        model_id,
        # This overrides allows to run on MPS, otherwise defaults to CUDA (if available)
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    # find ports using lerobot-find-port
    follower_port = "/dev/tty.usbmodem5AE60824791" #...  # something like "/dev/tty.usbmodem58760431631"

    # the robot ids are used the load the right calibration files
    follower_id = "my_awesome_follower_arm" #...  # something like "follower_so100"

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

    task = "pick up the red handle and lift it"  # something like "pick the red block"
    robot_type = "my_awesome_follower_arm"  # something like "so100_follower" for multi-embodiment datasets

    # This is used to match the raw observation keys to the keys expected by the policy
    action_features = hw_to_dataset_features(robot.action_features, "action")
    obs_features = hw_to_dataset_features(robot.observation_features, "observation")
    dataset_features = {**action_features, **obs_features}
    # import ipdb
    # ipdb.set_trace()
    for _ in range(MAX_EPISODES):
        for _ in range(MAX_STEPS_PER_EPISODE):
            obs = robot.get_observation()
            # import ipdb
            # ipdb.set_trace()
            # Get frames from both cameras
            # frame1 = obs["camera1"]
            # frame2 = obs["camera2"]

            # # Convert camera1: torch tensor → numpy
            # if hasattr(frame1, "numpy"):
            #     frame1 = frame1.permute(1, 2, 0).cpu().numpy()  # (C,H,W) -> (H,W,C)

            # # Convert camera2: torch tensor → numpy
            # if hasattr(frame2, "numpy"):
            #     frame2 = frame2.permute(1, 2, 0).cpu().numpy()  # (C,H,W) -> (H,W,C)

            # # Convert RGB to BGR for OpenCV display
            # frame1_bgr = cv2.cvtColor(frame1, cv2.COLOR_RGB2BGR)
            # frame2_bgr = cv2.cvtColor(frame2, cv2.COLOR_RGB2BGR)

            # # Concatenate frames side by side (horizontally)
            # combined_frame = cv2.hconcat([frame1_bgr, frame2_bgr])

            # # Add text labels to distinguish cameras
            # cv2.putText(combined_frame, "Camera 1", (10, 30),
            #            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            # cv2.putText(combined_frame, "Camera 2", (650, 30),
            #            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            # cv2.imshow("Camera Check - Side by Side", combined_frame)
            # cv2.waitKey(0)
            # if cv2.waitKey(1) & 0xFF == ord('q'):
                # break

            obs_frame = build_inference_frame(
                observation=obs, ds_features=dataset_features, device=device, task=task, robot_type=robot_type
            )

            obs = preprocess(obs_frame)

            action = model.select_action(obs)
            # print(f"Predicted Action: {action}")
            action = postprocess(action)
            # action = make_robot_action(action, dataset_features)
            # print(f"Postprocessed Action: {action}")
            # robot.send_action(action)
            # 1. 모델의 텐서 출력값을 numpy나 list로 변환
            raw_action = action.cpu().numpy().flatten() 

            # 2. 라디안 -> 하드웨어 범위(-99 ~ 99) 변환 함수
            # (모델이 -3.14~3.14를 내뱉는다고 가정할 때)
            def to_hardware_unit(rad):
                # -3.14 -> -99, 3.14 -> 99
                return (rad / 3.14159) * 99 / 2

            # 3. 각 관절별로 이름에 맞춰 매핑
            joint_names = ['shoulder_pan.pos', 'shoulder_lift.pos', 'elbow_flex.pos', 
                        'wrist_flex.pos', 'wrist_roll.pos', 'gripper.pos']

            manual_action = {}
            for i, name in enumerate(joint_names):
                scaled_val = to_hardware_unit(raw_action[i])
                # 안전을 위해 -100 ~ 100 사이로 제한
                manual_action[name] = max(min(scaled_val, 100), -100)

            print(f"Manual Scaled Action: {manual_action}")

            # 4. 이제 로봇에게 전송
            robot.send_action(manual_action)

        print("Episode finished! Starting new episode...")


if __name__ == "__main__":
    main()
