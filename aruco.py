import cv2
import numpy as np
import pyrealsense2 as rs

# Select ArUco dictionary and marker size (in meters)
ARUCO_DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
MARKER_SIZE = 0.05  # Marker side length in meters (adjust to your markers)

# Configure depth/color streams
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

pipeline.start(config)
align = rs.align(rs.stream.color)

# Get camera intrinsics from the first color frame
for i in range(30):  # Wait for frames to adjust
    frames = pipeline.wait_for_frames()
    color_frame = frames.get_color_frame()
color_intr = color_frame.profile.as_video_stream_profile().intrinsics

camera_matrix = np.array([[color_intr.fx, 0, color_intr.ppx],
                          [0, color_intr.fy, color_intr.ppy],
                          [0, 0, 1]])
dist_coeffs = np.array(color_intr.coeffs)

try:
    while True:
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)
        color_frame = frames.get_color_frame()

        color_image = np.asanyarray(color_frame.get_data())

        gray = cv2.cvtColor(color_image, cv2.COLOR_BGR2GRAY)
        
        # Detect markers
        corners, ids, rejected = cv2.aruco.detectMarkers(gray, ARUCO_DICT)

        if ids is not None:
            # Estimate pose of each marker
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                corners, MARKER_SIZE, camera_matrix, dist_coeffs)
            for i, marker_id in enumerate(ids.flatten()):
                rvec = rvecs[i][0]
                tvec = tvecs[i][0]
                # Draw axis on the marker
                if hasattr(cv2.aruco, "drawAxis"):
                    cv2.aruco.drawAxis(color_image, camera_matrix, dist_coeffs, rvec, tvec, 0.03)
                elif hasattr(cv2, "drawFrameAxes"):
                    cv2.drawFrameAxes(color_image, camera_matrix, dist_coeffs, rvec, tvec, 0.03)
                print(f"Marker ID: {marker_id}")
                print(f"  Translation (meters): {tvec}")
                print(f"  Rotation (Rodrigues vector): {rvec}\n")
            
            # Draw detected markers on the frame
            cv2.aruco.drawDetectedMarkers(color_image, corners, ids)
        else:
            print("No markers detected.")

        cv2.imshow('ArUco Detection', color_image)
        if cv2.waitKey(1) & 0xFF == 27:  # Press Esc to exit
            break
finally:
    pipeline.stop()
    cv2.destroyAllWindows()