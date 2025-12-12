import cv2
import yaml
from yaml.loader import SafeLoader
import os
import datetime
import argparse
from functools import partial

os.chdir(os.path.dirname(__file__))

class ImageSee():
    def __init__(self, video, camera_id, args=None):
        self.current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.current_date = datetime.datetime.now().strftime("%Y%m%d")
        self.args = args if args else self.options(camera_id)  # Support reuse of parser options
        self.config = self.configF()
        self.stream = self.config["stream"]
        self.resize_ratio = self.stream["resize_ratio"]

        self.video = video
        self.H = 480
        self.W = 640
        self.camera_id = camera_id
        self.num_saved_images = len(os.listdir(self.args.save_dir))

    def options(self, camera_id):
        current_date = datetime.datetime.now().strftime("%Y%m%d")
        current_time = datetime.datetime.now().strftime("%H%M%S")
        defult_save_dir = f"data/{current_date}/cam_{camera_id}"
        parser = argparse.ArgumentParser()
        parser.add_argument("--config", type=str, default="config/gelsight_config.yaml")
        parser.add_argument("--save_dir", type=str, default=defult_save_dir)
        parser.add_argument("--save_fmt", type=str, default="%04d.jpg")
        parser.add_argument("--ref_img", type=str, default=f"../Data_Save/Ref_Images/{current_date}/ref_cam{camera_id}_{current_time}.jpg")
        parser.add_argument("--_continue", type=bool, default=True)
        os.makedirs(defult_save_dir, exist_ok=True)
        return parser.parse_args([])  # Do not use sys.argv

    def configF(self):
        with open(self.args.config,'r') as f:
            config = yaml.load(f, Loader=SafeLoader)
            return config

    def ref_capture(self):
        res, frame = self.video.read()
        if not res:
            raise RuntimeError(f"Camera {self.camera_id} does not run normally.")
        self.H, self.W = frame.shape[:2]
        resize_func = self.resizeF()
        img_crop = resize_func(frame)
        cv2.imwrite(self.args.ref_img, img_crop)

    def resizeF(self):
       return partial(cv2.resize, dsize=(int(self.W*self.resize_ratio), int(self.H*self.resize_ratio)), interpolation=cv2.INTER_AREA)

    def grab_frame(self):
        res, frame = self.video.read()
        if not res:
            raise RuntimeError(f"Camera {self.camera_id} open error.")
        resize_func = self.resizeF()
        img_crop = resize_func(frame)
        return frame, img_crop

if __name__ == "__main__":
    # ==== Configure which camera ports to use here ====
    # camera_ports = [12,6]
    camera_ports = [4,6]

    # ==== Set up one ImageSee per camera ====
    image_sees = []
    for port in camera_ports:
        video = cv2.VideoCapture(port, cv2.CAP_V4L2)
        if not video.isOpened():
            print(f"Camera {port} could not be opened.")
            continue
        img_obj = ImageSee(video, camera_id=port)
        img_obj.ref_capture()
        image_sees.append(img_obj)

    if not image_sees:
        print("No cameras opened. Exiting.")
        exit()

    try:
        while True:
            for cam in image_sees:
                try:
                    frame, img_crop = cam.grab_frame()
                    window_name = f"Camera {cam.camera_id}"

                    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
                    cv2.resizeWindow(window_name, 640, 480)
                    cv2.imshow(window_name, img_crop)

                except Exception as e:
                    print(e)
            key = cv2.waitKey(1)
            if key == 115:  # 's'
                for cam in image_sees:
                    _, img_crop = cam.grab_frame()
                    saved_name = os.path.join(cam.args.save_dir, cam.args.save_fmt % cam.num_saved_images)
                    cv2.imwrite(saved_name, img_crop)
                    print(f"Saved image {cam.num_saved_images} from camera {cam.camera_id} to {saved_name}")
                    cam.num_saved_images += 1
            if key == 27:  # Esc
                break
    finally:
        for cam in image_sees:
            cam.video.release()
        cv2.destroyAllWindows()