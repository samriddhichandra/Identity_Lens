import cv2
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"


def _open_camera(index=0):
    camera = cv2.VideoCapture(index)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open webcam. Check camera permissions and that no other app is using it.")
    return camera

def start_capture(name):
        path = DATA_DIR / name
        num_of_images = 0
        detector = cv2.CascadeClassifier(str(CASCADE_PATH))
        if detector.empty():
            raise RuntimeError(f"Could not load face detector: {CASCADE_PATH}")
        path.mkdir(parents=True, exist_ok=True)
        vid = _open_camera()
        try:
            while num_of_images < 300:
                ret, img = vid.read()
                if not ret:
                    raise RuntimeError("Webcam stopped returning frames during capture.")
                grayimg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                faces = detector.detectMultiScale(grayimg, scaleFactor=1.1, minNeighbors=5)
                for x, y, w, h in faces:
                    cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 0), 2)
                    cv2.putText(img, f"{num_of_images} images captured", (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
                    face_crop = cv2.resize(grayimg[y:y+h, x:x+w], (200, 200))
                    cv2.imwrite(str(path / f"{num_of_images}{name}.jpg"), face_crop)
                    num_of_images += 1
                    break
                cv2.imshow("Face Detection", img)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
        finally:
            vid.release()
            cv2.destroyAllWindows()
        return num_of_images
#take frames by extract a video 
def take_video(name, video):
    path = DATA_DIR / name
    num_of_images = 0
    detector = cv2.CascadeClassifier(str(CASCADE_PATH))
    path.mkdir(parents=True, exist_ok=True)
    vid = cv2.VideoCapture(video)
    if not vid.isOpened():
        print("Error: Could not open video file.")
        exit()
    num_of_images = 0
    while True:

        ret, img = vid.read()
        new_img = None
        if not ret:
            break  # Break the loop if no more frames are available
        grayimg = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        face = detector.detectMultiScale(image=grayimg, scaleFactor=1.1, minNeighbors=5)
        for x, y, w, h in face:
            
            cv2.rectangle(img, (x, y), (x+w, y+h), (0, 0, 0), 2)
            cv2.putText(img, "Face Detected", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
            cv2.putText(img, str(str(num_of_images)+" images captured"), (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255))
            new_img = cv2.resize(img[y:y+h, x:x+w], (200, 200))
        cv2.imshow("Face Detection", img)
        key = cv2.waitKey(1) & 0xFF
        if new_img is not None and cv2.imwrite(str(path / f"{num_of_images}{name}.jpg"), new_img):
            num_of_images += 1
        if key == ord("q") or key == 27 or num_of_images > 300: #take 300 frames
            break
    vid.release()
    cv2.destroyAllWindows()
    return num_of_images


#take_video('tho1', 'data\WIN_20230920_07_56_11_Pro.mp4')
