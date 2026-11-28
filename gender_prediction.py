"""Optional webcam emotion and age/gender predictions.

Model files are downloaded separately with ``python download_models.py``.
Nothing (including the webcam) is loaded when this module is imported.
"""

from pathlib import Path
import os

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "data" / "models"
EMOTION_MODEL = MODEL_DIR / "fer2013_mini_XCEPTION.110-0.65.hdf5"
AGE_PROTO = MODEL_DIR / "age_deploy.prototxt"
AGE_MODEL = MODEL_DIR / "age_net.caffemodel"
GENDER_PROTO = MODEL_DIR / "gender_deploy.prototxt"
GENDER_MODEL = MODEL_DIR / "gender_net.caffemodel"

AGE_LABELS = ("0-2", "4-6", "8-12", "15-20", "25-32", "38-43", "48-53", "60-100")
GENDER_LABELS = ("Male", "Female")
EMOTION_LABELS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
MODEL_MEAN_VALUES = (78.4263377603, 87.7689143744, 114.895847746)
FACE_CASCADE = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"


def _require_files(paths):
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing model file(s): " + ", ".join(missing) +
            f". Run '{Path(__file__).resolve().parent / 'download_models.py'}' from the project folder."
        )


def _open_camera():
    camera = cv2.VideoCapture(0)
    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Could not open webcam. Close other camera apps and check Windows camera permissions.")
    return camera


def _faces(gray, cascade):
    return cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(40, 40))


def ageAndgender():
    """Show estimated age range and gender class for detected faces."""
    _require_files((AGE_PROTO, AGE_MODEL, GENDER_PROTO, GENDER_MODEL))
    age_net = cv2.dnn.readNet(str(AGE_MODEL), str(AGE_PROTO))
    gender_net = cv2.dnn.readNet(str(GENDER_MODEL), str(GENDER_PROTO))
    cascade = cv2.CascadeClassifier(str(FACE_CASCADE))
    if cascade.empty():
        raise RuntimeError(f"Could not load OpenCV face detector: {FACE_CASCADE}")

    camera = _open_camera()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Webcam stopped returning frames.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for x, y, w, h in _faces(gray, cascade):
                # The Caffe networks were trained on BGR images.
                margin = int(0.12 * max(w, h))
                x1, y1 = max(0, x - margin), max(0, y - margin)
                x2, y2 = min(frame.shape[1], x + w + margin), min(frame.shape[0], y + h + margin)
                face = frame[y1:y2, x1:x2]
                blob = cv2.dnn.blobFromImage(face, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)

                gender_net.setInput(blob)
                gender_scores = gender_net.forward()[0]
                gender_index = int(np.argmax(gender_scores))
                gender = GENDER_LABELS[gender_index]
                gender_confidence = float(gender_scores[gender_index])

                age_net.setInput(blob)
                age_scores = age_net.forward()[0]
                age_index = int(np.argmax(age_scores))
                age = AGE_LABELS[age_index]

                label = f"{gender} ({gender_confidence:.0%}), age range {age}"
                cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 180, 0), 2)
                cv2.putText(frame, label, (x, max(24, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.55, (255, 180, 0), 2, cv2.LINE_AA)

            cv2.imshow("Age and Gender Estimate - press q or Esc to close", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def emotion():
    """Show facial expression class predictions from the Mini-Xception model."""
    _require_files((EMOTION_MODEL,))
    # Prevent TensorFlow's native startup INFO/WARNING lines from cluttering
    # the terminal; actual exceptions still propagate to the GUI error dialog.
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    try:
        from tensorflow.keras.models import load_model
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow is required for emotion recognition. Install it with "
            "'.\\.venv\\Scripts\\python.exe -m pip install -r requirements-optional.txt'."
        ) from exc

    emotion_model = load_model(str(EMOTION_MODEL), compile=False)
    input_shape = emotion_model.input_shape
    if isinstance(input_shape, list):
        input_shape = input_shape[0]
    if len(input_shape) != 4 or input_shape[-1] != 1:
        raise RuntimeError(f"Expected a grayscale emotion model, got input shape {input_shape}.")
    target_height, target_width = input_shape[1:3]
    cascade = cv2.CascadeClassifier(str(FACE_CASCADE))
    if cascade.empty():
        raise RuntimeError(f"Could not load OpenCV face detector: {FACE_CASCADE}")

    camera = _open_camera()
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                raise RuntimeError("Webcam stopped returning frames.")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for x, y, w, h in _faces(gray, cascade):
                roi = cv2.resize(gray[y:y + h, x:x + w], (target_width, target_height))
                # The upstream FER2013 Mini-Xception model expects grayscale input
                # scaled from [0, 255] to [-1, 1].
                roi = (roi.astype(np.float32) / 255.0 - 0.5) * 2.0
                if len(input_shape) == 4 and input_shape[-1] == 1:
                    roi = roi[..., np.newaxis]
                scores = emotion_model.predict(roi[np.newaxis, ...], verbose=0)[0]
                index = int(np.argmax(scores))
                label = f"{EMOTION_LABELS[index]} ({float(scores[index]):.0%})"
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 230, 150), 2)
                cv2.putText(frame, label, (x, max(24, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.65, (0, 230, 150), 2, cv2.LINE_AA)

            cv2.imshow("Emotion Estimate - press q or Esc to close", frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
