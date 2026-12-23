
import cv2
import csv
import torch
from pathlib import Path
from ultralytics import YOLO

# Project paths
BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "test_videos" / "dashcam.mp4"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

CSV_PATH = OUTPUT_DIR / "vehicle_movement.csv"
VIDEO_OUTPUT = OUTPUT_DIR / "vehicle_analysis.mp4"

# Select GPU
device = 0 if torch.cuda.is_available() else "cpu"

# Load YOLO11
model = YOLO("yolo11n.pt")

# Read video properties
cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise FileNotFoundError("Cannot open dashcam video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

writer = cv2.VideoWriter(
    str(VIDEO_OUTPUT),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

frame_number = 0

with open(CSV_PATH, "w", newline="") as file:

    csv_writer = csv.writer(file)

    csv_writer.writerow([
        "Frame",
        "Time",
        "Vehicle_ID",
        "X1", "Y1", "X2", "Y2",
        "Center_X",
        "Center_Y",
        "Width",
        "Height",
        "Area"
    ])

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            classes=[2, 3, 5, 7],
            conf=0.4,
            device=device,
            verbose=False
        )

        result = results[0]

        if result.boxes is not None and result.boxes.id is not None:

            boxes = result.boxes.xyxy.cpu().numpy()
            ids = result.boxes.id.int().cpu().tolist()

            for box, track_id in zip(boxes, ids):

                x1, y1, x2, y2 = map(int, box)

                center_x = (x1 + x2) / 2
                center_y = (y1 + y2) / 2

                box_width = x2 - x1
                box_height = y2 - y1
                area = box_width * box_height

                timestamp = frame_number / fps

                csv_writer.writerow([
                    frame_number,
                    round(timestamp, 3),
                    track_id,
                    x1, y1, x2, y2,
                    round(center_x, 2),
                    round(center_y, 2),
                    box_width,
                    box_height,
                    area
                ])

        # Save annotated frame
        annotated_frame = result.plot()
        writer.write(annotated_frame)

        frame_number += 1

        if frame_number % 100 == 0:
            print("Processed frames:", frame_number)

cap.release()
writer.release()

print("\nAnalysis completed!")
print("CSV:", CSV_PATH)
print("Video:", VIDEO_OUTPUT)
