
#!/usr/bin/env python3
import cv2
import numpy as np
import sys
import argparse

def normalize_brightness(image):
    yuv = cv2.cvtColor(image, cv2.COLOR_BGR2YUV)
    yuv[..., 0] = cv2.equalizeHist(yuv[..., 0])
    return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR)

def poly_mask(img):
    # Adjust these points to your setup (image coordinates)
    mask = np.zeros_like(img)
    points = np.array(
        # [[148, 36], [470, 36], [620, 236], [505, 430], [165, 430], [13, 244]],
        [[148, 36], [470, 36], [620, 236], [477, 423], [165, 430], [13, 244]],
        np.int32
    ).reshape((-1, 1, 2))
    cv2.fillPoly(mask, [points], color=(255, 255, 255))
    return cv2.bitwise_and(mask, img)

def find_marker(cur,
                morphop_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3)),
                morphclose_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3)),
                dilate_kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3)),
                mask_range=(100, 255),  # kept for signature compatibility
                min_value: int = 70,
                morphop_iter=2, morphclose_iter=1, dilate_iter=2):
    """
    Your original threshold + morphology pipeline
    Input: cur is expected BGR after normalization/inversion/polymask
    Output: 3-channel mask (uint8) matching original code
    """
    value = ((cur[..., 2] < 100) & (cur[..., 1] < 100) & (cur[..., 0] < 35)).astype(np.uint8) * 255
    value = np.stack((value, value, value), axis=2)
    mask255_op = cv2.morphologyEx(value, cv2.MORPH_OPEN, morphop_kernel, iterations=morphop_iter)
    if dilate_iter > 0:
        dilate_mask = cv2.dilate(mask255_op, dilate_kernel, iterations=dilate_iter)
    else:
        dilate_mask = mask255_op
    morph_close = cv2.morphologyEx(dilate_mask, cv2.MORPH_CLOSE, morphclose_kernel, iterations=morphclose_iter)
    return morph_close


def parse_args():
    ap = argparse.ArgumentParser(description="Live marker extraction without SAM")
    ap.add_argument("--cam_id", type=int, default=6, help="Camera index (default 4)")
    ap.add_argument("--min_area", type=int, default=200, help="Min contour area to keep")
    ap.add_argument("--show_raw", action="store_true", help="Show raw and mask windows")
    ap.add_argument("--quit_key", type=str, default="q", help="Key to quit")
    return ap.parse_args()

def main():
    args = parse_args()

    cap = cv2.VideoCapture(args.cam_id)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {args.cam_id}", file=sys.stderr)
        sys.exit(1)

    win_cropped = "Marker - Cropped"
    cv2.namedWindow(win_cropped, cv2.WINDOW_NORMAL)
    if args.show_raw:
        cv2.namedWindow("Raw", cv2.WINDOW_NORMAL)
        cv2.namedWindow("Mask", cv2.WINDOW_NORMAL)
        cv2.namedWindow("inv", cv2.WINDOW_NORMAL)

    # Prebuilt kernels to match your defaults
    morphop_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    morphclose_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[WARN] Failed to read frame")
                key = cv2.waitKey(10) & 0xFF
                if key == ord(args.quit_key):
                    break
                continue
            frame = frame[50:380,180:510]
            frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_LINEAR)
            
            # Apply polygon ROI first to constrain region
            roi = poly_mask(frame)

            # Normalize brightness for more consistent thresholding
            norm = normalize_brightness(roi)

            # Invert as in your original flow
            inv = cv2.bitwise_not(norm)

            # Run your marker pipeline
            marker = find_marker(
                inv,
                morphop_kernel=morphop_kernel,
                morphclose_kernel=morphclose_kernel,
                dilate_kernel=dilate_kernel,
                morphop_iter=2,
                morphclose_iter=1,
                dilate_iter=2
            )


            cv2.imshow(win_cropped, marker)

            if args.show_raw:
                cv2.imshow("Raw", frame)
                cv2.imshow("Mask", marker)
                cv2.imshow("inv", inv)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(args.quit_key):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
