# import cv2

# cap = cv2.VideoCapture(0)  # ← 위에서 찾은 Id

# ret, frame = cap.read()
# print(frame.shape)

# cv2.imshow("USB Camera", frame)
# cv2.waitKey(0)

# cap.release()
# cv2.destroyAllWindows()

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig

camera_config = {
    "front": OpenCVCameraConfig(
        index_or_path=0,   # 👈 USB 카메라 Id
        width=640,
        height=480,
        fps=15
    )
}