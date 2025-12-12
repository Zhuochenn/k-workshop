#!/usr/bin/env python3
# gelsight_mini_skip2.py

from functools import partial
import cv2
import yaml
from yaml.loader import SafeLoader
import os
import datetime
import argparse
import time

# Change working directory to script's directory for relative paths
os.chdir(os.path.dirname(__file__))

class ImageSee:
    def __init__(self, src, fail_max=10):
        self.src = src
        self.fail_max = fail_max
        self.video = self._open_capture()
        self.current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_date = datetime.datetime.now().strftime("%Y%m%d")
        self.args = self._parse_args()
        self.config = self._load_config()
        self.stream = self.config["stream"]
        self.resize_ratio = self.stream["resize_ratio"]
        self.H = 0
        self.W = 0

    def _open_capture(self):
        cap = cv2.VideoCapture(self.src)
        if not cap.isOpened():
            raise IOError(f"Cannot open video source: {self.src}")
        print(f"[INFO] opened video source: {self.src}")
        return cap

    def _parse_args(self):
        default_save_dir = f"data/{self.current_date}"
        os.makedirs(default_save_dir, exist_ok=True)
        parser = argparse.ArgumentParser()
        parser.add_argument(
            "--config",
            type=str,
            default="config/gelsight_config.yaml",
            help="path to YAML config"
        )
        parser.add_argument(
            "--save_dir",
            type=str,
            default=default_save_dir,
            help="directory to save captured images"
        )
        parser.add_argument(
            "--save_fmt",
            type=str,
            default="%04d.jpg",
            help="filename format for saved images"
        )
        parser.add_argument(
            "--ref_img",
            type=str,
            default=f"{default_save_dir}/ref_{self.current_time}.jpg",
            help="path to save the reference image"
        )
        parser.add_argument(
            "--_continue",
            action="store_true",
            help="continue numbering from existing files"
        )
        return parser.parse_args()

    def _load_config(self):
        with open(self.args.config, 'r') as f:
            return yaml.load(f, Loader=SafeLoader)

    def ref_capture(self):
        """Grab a reference frame, retrying several times and reopening the camera on failure."""
        for attempt in range(5):
            try:
                res, frame = self.video.read()
            except cv2.error as e:
                print(f"[WARN] ref_capture read() exception: {e}. Reopening camera…")
                self._reopen()
                continue

            if res and frame is not None and getattr(frame, "size", 1) > 0:
                self.H, self.W = frame.shape[:2]
                try:
                    crop = self._resize(frame)
                except Exception as ee:
                    print(f"[WARN] resize failed: {ee}, retrying reference capture…")
                    continue
                cv2.imwrite(self.args.ref_img, crop)
                print(f"[INFO] saved reference image → {self.args.ref_img}")
                return
            else:
                print(f"[WARN] ref_capture read failed (res={res}), reopening camera…")
                self._reopen()

        raise RuntimeError("Failed to grab reference frame after multiple attempts.")

    def _resize(self, img):
        return cv2.resize(
            img,
            dsize=(int(self.W * self.resize_ratio),
                   int(self.H * self.resize_ratio)),
            interpolation=cv2.INTER_AREA
        )

    def _reopen(self):
        """Release and pause briefly, then reopen the camera."""
        try:
            self.video.release()
        except:
            pass
        time.sleep(0.5)
        self.video = self._open_capture()

    def save_images(self):
        os.makedirs(self.args.save_dir, exist_ok=True)
        num_saved = (len(os.listdir(self.args.save_dir))
                     if self.args._continue else 0)
        fail_count = 0

        while True:
            # 1) Read a frame, catching any cv2.error (including imdecode failures)
            try:
                res, frame = self.video.read()
            except cv2.error as e:
                print(f"[WARN] frame read exception: {e}, dropping this frame.")
                fail_count += 1
                if fail_count >= self.fail_max:
                    print(f"[ERROR] {self.fail_max} consecutive failures, restarting camera…")
                    self._reopen()
                    fail_count = 0
                continue

            # 2) Check for failed read or empty data
            if not res or frame is None or getattr(frame, "size", 1) == 0:
                print(f"[WARN] frame read failed (res={res}), dropping this frame.")
                fail_count += 1
                if fail_count >= self.fail_max:
                    print(f"[ERROR] {self.fail_max} consecutive failures, restarting camera…")
                    self._reopen()
                    fail_count = 0
                continue
            else:
                fail_count = 0  # reset on success

            # 3) Safe resize before further processing
            try:
                img_crop = self._resize(frame)
            except Exception as ee:
                print(f"[WARN] resize error: {ee}, dropping this frame.")
                continue

            # 4) Display the frame
            if num_saved > 0:
                cv2.destroyWindow(f"Img {num_saved-1}")
            win_name = f"Img {num_saved}"
            cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win_name, 640, 480)
            cv2.imshow(win_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                path = os.path.join(self.args.save_dir,
                                    self.args.save_fmt % num_saved)
                cv2.imwrite(path, img_crop)
                print(f"[INFO] Saved #{num_saved} → {path}")
                num_saved += 1
            elif key == 27:  # ESC key
                break

if __name__ == "__main__":
    # src can be 0, "rtsp://...", or a video file path
    src = 10
    ImSv = ImageSee(src, fail_max=10)
    ImSv.ref_capture()
    ImSv.save_images()
    cv2.destroyAllWindows()
    ImSv.video.release()