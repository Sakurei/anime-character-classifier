from pathlib import Path

import cv2
import numpy as np
from PIL import Image

CASCADE_PATH = Path(__file__).resolve().parent.parent / "assets" / "lbpcascade_animeface.xml"

_cascade = None


def _get_cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(str(CASCADE_PATH))
    return _cascade


def detect_and_crop_face(image: Image.Image, margin: float = 0.3):
    """Detect the largest anime face in `image` and crop to it with some margin,
    so images with full-body art / backgrounds get normalized to look like the
    tightly-cropped faces the classifier was trained on.

    Returns (cropped_image, face_found: bool). Falls back to the original image
    unchanged when no face is detected.
    """
    rgb = np.array(image.convert("RGB"))
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = _get_cascade().detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(24, 24))
    if len(faces) == 0:
        return image, False

    # pick the largest detected face by area
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])

    mx, my = int(w * margin), int(h * margin)
    x0 = max(0, x - mx)
    y0 = max(0, y - my)
    x1 = min(rgb.shape[1], x + w + mx)
    y1 = min(rgb.shape[0], y + h + my)

    cropped = image.convert("RGB").crop((x0, y0, x1, y1))
    return cropped, True
