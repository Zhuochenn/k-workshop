
import pyrealsense2 as rs
import numpy as np
import cv2

# -----------------------------------------------------------
# Detect all connected RealSense devices
# -----------------------------------------------------------
ctx = rs.context()
devices = ctx.query_devices()

if len(devices) == 0:
    raise RuntimeError("⚠️ No RealSense cameras detected!")

print(f"Detected {len(devices)} RealSense camera(s):")
pipelines = []

for dev in devices:
    serial = dev.get_info(rs.camera_info.serial_number)
    name = dev.get_info(rs.camera_info.name)
    print(f" → {name} (Serial: {serial})")

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_device(serial)

    # Enable color and depth streams
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

    # Enable IMU only if device supports motion sensors
    sensors = [s.get_info(rs.camera_info.name).lower() for s in dev.query_sensors()]
    if any("motion" in s for s in sensors):  # e.g. D435i
        try:
            config.enable_stream(rs.stream.gyro)
            config.enable_stream(rs.stream.accel)
            print(f"   ✔ IMU enabled for {serial}")
        except Exception as e:
            print(f"   ⚠ Could not enable IMU for {serial}: {e}")
    else:
        print(f"   ℹ No IMU on {serial} (skipping gyro/accel)")

    # Start streaming
    pipeline.start(config)

    pipelines.append({
        "serial": serial,
        "name": name,
        "pipeline": pipeline,
        "align": rs.align(rs.stream.color),
        "colorizer": rs.colorizer()
    })

print("\n✅ All cameras started. Press 'q' to quit.\n")

# -----------------------------------------------------------
# Main capture loop
# -----------------------------------------------------------
try:
    while True:
        for cam in pipelines:
            pipeline = cam["pipeline"]
            align = cam["align"]
            colorizer = cam["colorizer"]

            frames = pipeline.wait_for_frames()
            aligned = align.process(frames)

            color_frame = aligned.get_color_frame()
            depth_frame = aligned.get_depth_frame()

            if not color_frame or not depth_frame:
                continue

            color_image = np.asanyarray(color_frame.get_data())
            depth_image = np.asanyarray(colorizer.colorize(depth_frame).get_data())

            stacked = np.hstack((color_image, depth_image))
            cv2.imshow(f"{cam['name']} [{cam['serial']}]", stacked)

        # Quit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    for cam in pipelines:
        cam["pipeline"].stop()
    cv2.destroyAllWindows()
