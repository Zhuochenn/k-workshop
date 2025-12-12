from functools import partial
import cv2
import yaml
from yaml.loader import SafeLoader
import os
import datetime
import argparse
import time

os.chdir(os.path.dirname(__file__))

class ImageSee:
    def __init__(self, src):
        self.src = src
        self.video = self._open_capture()

        self.current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_date = datetime.datetime.now().strftime("%Y%m%d")
        self.args = self.options()
        self.config = self.configF()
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

    def options(self):
        default_save_dir = f"data/{self.current_date}"
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=str, default="config/gelsight_config.yaml")
        parser.add_argument("--save_dir", type=str, default=default_save_dir)
        parser.add_argument("--save_fmt", type=str, default="%04d.jpg")
        parser.add_argument("--ref_img", type=str, default=f"data/{self.current_date}/ref_{self.current_time}.jpg")
        parser.add_argument("--_continue", action="store_true", help="continue numbering from existing files")
        os.makedirs(default_save_dir, exist_ok=True)
        return parser.parse_args()

    def configF(self):
        with open(self.args.config, 'r') as f:
            return yaml.load(f, Loader=SafeLoader)

    def ref_capture(self):
        """多次尝试获取第一帧参考图，捕获 read() 抛出的 cv2.error"""
        for attempt in range(5):
            try:
                res, frame = self.video.read()
            except cv2.error as e:
                print(f"[WARN] ref_capture read() exception, reconnecting… ({e})")
                self.video.release()
                time.sleep(0.5)
                self.video = self._open_capture()
                continue

            if res and frame is not None:
                self.H, self.W = frame.shape[:2]
                cv2.imwrite(self.args.ref_img,
                            self.resizeF()(frame))
                print(f"[INFO] saved ref image → {self.args.ref_img}")
                return

            print(f"[WARN] ref_capture read failed (res={res}), reconnecting…")
            self.video.release()
            time.sleep(0.5)
            self.video = self._open_capture()

        raise RuntimeError("Failed to grab reference frame after multiple attempts.")

    def resizeF(self):
        return partial(
            cv2.resize,
            dsize=(int(self.W * self.resize_ratio), int(self.H * self.resize_ratio)),
            interpolation=cv2.INTER_AREA
        )

    def save_images(self):
        os.makedirs(self.args.save_dir, exist_ok=True)
        num_saved = len(os.listdir(self.args.save_dir)) if self.args._continue else 0

        while True:
            # —— 捕获 read() 抛出的内部 cv2.error —— 
            try:
                res, frame = self.video.read()
            except cv2.error as e:
                print(f"[WARN] frame read exception: {e}")
                self.video.release()
                time.sleep(0.5)
                self.video = self._open_capture()
                continue

            # 普通失败也做重连
            if not res or frame is None:
                print(f"[WARN] frame read failed (res={res}), reconnecting…")
                self.video.release()
                time.sleep(0.5)
                self.video = self._open_capture()
                continue

            # 正常处理
            last_win = f"Img {num_saved-1}"
            if num_saved > 0:
                cv2.destroyWindow(last_win)

            curr_win = f"Img {num_saved}"
            cv2.namedWindow(curr_win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(curr_win, 640, 480)
            cv2.imshow(curr_win, frame)

            img_crop = self.resizeF()(frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s'):
                path = os.path.join(self.args.save_dir, self.args.save_fmt % num_saved)
                cv2.imwrite(path, img_crop)
                print(f"[INFO] Saved #{num_saved} → {path}")
                num_saved += 1
            elif key == 27:  # ESC 键退出
                break

if __name__ == "__main__":
    src = 0  # 或者换成 "rtsp://…" / "video.mp4"
    ImSv = ImageSee(src)
    ImSv.ref_capture()
    ImSv.save_images()
    cv2.destroyAllWindows()
    ImSv.video.release()