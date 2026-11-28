from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def train_classifer(name):
    """Train and save the LBPH face classifier for one enrolled subject."""
    subject_dir = DATA_DIR / name
    images = []
    labels = []
    for image_path in sorted(subject_dir.glob("*.jpg")):
        with Image.open(image_path) as image:
            images.append(np.asarray(image.convert("L"), dtype=np.uint8))
        labels.append(len(labels))

    if not images:
        raise ValueError(f"No captured .jpg face images found in {subject_dir}")

    classifier_dir = DATA_DIR / "classifiers"
    classifier_dir.mkdir(parents=True, exist_ok=True)
    classifier = cv2.face.LBPHFaceRecognizer_create()
    classifier.train(images, np.asarray(labels, dtype=np.int32))
    output_path = classifier_dir / f"{name}_classifier.xml"
    classifier.write(str(output_path))
    return output_path
