import os
import cv2
from ultralytics import YOLO

import utils.transport
import utils.session
model = YOLO("yolov8n.pt")
vehicle_classes = [2, 3, 5, 7]

input_video = "data/input/traffic.mp4"
output_video = "data/output/day3_output.mp4"

# 1) Ensure output folder exists
os.makedirs(os.path.dirname(output_video), exist_ok=True)

# 2) Open input video
cap = cv2.VideoCapture(input_video)
if not cap.isOpened():
    raise FileNotFoundError(f"Could not open input video: {input_video}")

fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

print("VIDEO INFO ->", "fps:", fps, "w:", w, "h:", h)

# 3) Create writer and verify it opened
fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(output_video, fourcc, fps, (w, h))
if not out.isOpened():
    raise RuntimeError("VideoWriter failed to open. Codec/FPS/size issue.")

frames = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, classes=vehicle_classes, verbose=False)[0]
    annotated = results.plot()
    out.write(annotated)

    frames += 1
    if frames % 30 == 0:
        print("Processed frames:", frames)

cap.release()
out.release()

print(f"✅ Done. Frames processed: {frames}")
print(f"✅ Saved: {output_video}")
