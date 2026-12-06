"""Automated Pothole and Road Damage Detection Using Dashcam Video.

Usage:
    python main.py --input sample/road.jpg            # image
    python main.py --input sample/video.mp4           # video
    python main.py --input sample/video.mp4 --weights best.pt   # YOLO model
"""
import argparse
import os

import cv2
import numpy as np


def detect_classical(frame, min_area=600):
    """Simple OpenCV detector: finds dark, irregular blobs in the road area."""
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)

    # Only look at the lower half of the frame (road region)
    mask_roi = np.zeros_like(blur)
    mask_roi[int(h * 0.5):, :] = 255

    # Pothole candidates are darker than the surrounding road
    road_level = np.median(blur[int(h * 0.5):, :])
    dark = (blur < road_level - 30).astype(np.uint8) * 255
    dark = cv2.bitwise_and(dark, mask_roi)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for cnt in contours:
        if cv2.contourArea(cnt) >= min_area:
            boxes.append(cv2.boundingRect(cnt))
    return boxes


def detect_yolo(model, frame, conf=0.35):
    """Run a trained YOLO model (Ultralytics) and return boxes as (x, y, w, h)."""
    result = model(frame, conf=conf, verbose=False)[0]
    boxes = []
    for x1, y1, x2, y2 in result.boxes.xyxy.cpu().numpy().astype(int):
        boxes.append((x1, y1, x2 - x1, y2 - y1))
    return boxes


def draw(frame, boxes):
    for (x, y, w, h) in boxes:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
        cv2.putText(frame, "Pothole", (x, max(y - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    cv2.putText(frame, f"Potholes detected: {len(boxes)}", (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="image or video path")
    ap.add_argument("--output", default="output", help="output folder")
    ap.add_argument("--weights", default=None, help="optional YOLO weights (.pt)")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    model = None
    if args.weights:
        from ultralytics import YOLO
        model = YOLO(args.weights)

    def process(frame):
        boxes = detect_yolo(model, frame) if model else detect_classical(frame)
        return draw(frame, boxes)

    ext = os.path.splitext(args.input)[1].lower()
    if ext in (".jpg", ".jpeg", ".png"):
        img = cv2.imread(args.input)
        out = process(img)
        path = os.path.join(args.output, "result.png")
        cv2.imwrite(path, out)
        print("Saved", path)
        return

    cap = cv2.VideoCapture(args.input)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    path = os.path.join(args.output, "result.mp4")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        writer.write(process(frame))
    cap.release()
    writer.release()
    print("Saved", path)


if __name__ == "__main__":
    main()
