"""Offline Haar detection and pan/tilt error, with no camera or servo access."""
import argparse
from pathlib import Path


def correction(box, width, height):
    x, y, w, h = box
    dx = x + w / 2 - width / 2
    dy = y + h / 2 - height / 2
    return (-dx / 6 if abs(dx) > 30 else 0, dy / 6 if abs(dy) > 30 else 0)


def detect(path):
    import cv2
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError("Cannot read input image")
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    if cascade.empty():
        raise RuntimeError("Missing OpenCV Haar cascade")
    boxes = cascade.detectMultiScale(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                                     scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(boxes) == 0:
        print("No detections")
        return
    box = max(boxes, key=lambda b: b[2] * b[3])
    print("Largest detection", list(map(int, box)))
    print("Pan/tilt offsets", correction(box, image.shape[1], image.shape[0]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, nargs="?")
    args = parser.parse_args()
    if args.image:
        detect(args.image)
    else:
        assert correction((300, 220, 40, 40), 640, 480) == (0, 0)
        assert correction((360, 160, 40, 40), 640, 480) == (-10, -10)
        print("Geometry checks passed")
