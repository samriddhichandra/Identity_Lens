from pathlib import Path
from time import time
from tkinter import messagebox

import cv2

ROOT = Path(__file__).resolve().parent
CASCADE_PATH = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"


def main_app(name, timeout=5):
    classifier_path = ROOT / "data" / "classifiers" / f"{name}_classifier.xml"
    if not classifier_path.is_file():
        raise FileNotFoundError(f"Trained classifier not found: {classifier_path}. Capture and train this subject first.")

    face_cascade = cv2.CascadeClassifier(str(CASCADE_PATH))
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(classifier_path))
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open webcam. Check camera permissions and that no other app is using it.")

    pred = False
    start_time = time()
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("Webcam stopped returning frames during recognition.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            pred = False
            for x, y, w, h in faces:
                _, confidence = recognizer.predict(gray[y:y+h, x:x+w])
                pred = 100 - int(confidence) > 50
                color = (0, 255, 0) if pred else (0, 0, 255)
                label = f"Recognized: {name.upper()}" if pred else "Unknown Face"
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, label, (x, y-4), cv2.FONT_HERSHEY_PLAIN, 1, color, 1, cv2.LINE_AA)

            cv2.imshow("Face Recognition", frame)
            if time() - start_time >= timeout:
                if pred:
                    messagebox.showinfo("Recognition", "Identity verified.")
                else:
                    messagebox.showerror("Recognition", "Face not verified. Please try again.")
                break
            if cv2.waitKey(20) & 0xFF in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
