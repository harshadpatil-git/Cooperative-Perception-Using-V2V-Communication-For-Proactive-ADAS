
import cv2
import torch
import csv
import math
from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "test_videos" / "dashcam.mp4"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

VIDEO_OUTPUT = OUTPUT_DIR / "distance_estimation.mp4"
CSV_OUTPUT = OUTPUT_DIR / "distance_speed_data.csv"

# Provisional horizontal FOV.
# Replace this with the actual camera specification.
CAMERA_HFOV_DEG = 120.0

# Approximate average physical vehicle heights (metres).
VEHICLE_HEIGHTS = {
    2: 1.5,   # Car
    3: 1.3,   # Motorcycle
    5: 3.2,   # Bus
    7: 3.2    # Truck
}

# ==========================================
# 2. GPU CONFIGURATION
# ==========================================

device = 0 if torch.cuda.is_available() else "cpu"

print("Using device:", device)

# ==========================================
# 3. LOAD MODEL AND VIDEO
# ==========================================

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise FileNotFoundError("Cannot open dashcam video")

fps = cap.get(cv2.CAP_PROP_FPS)

if fps <= 0:
    raise ValueError("Invalid video FPS")

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# Calculate focal length in pixels
focal_length = width / (
    2 * math.tan(math.radians(CAMERA_HFOV_DEG / 2))
)

print("Video resolution:", width, "x", height)
print("Focal length:", round(focal_length, 2), "pixels")

writer = cv2.VideoWriter(
    str(VIDEO_OUTPUT),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

# ==========================================
# 4. TRACKING HISTORY
# ==========================================

previous_distance = {}
previous_time = {}

# Smooth noisy distance and speed measurements
smoothed_distance = {}
smoothed_speed = {}

alpha = 0.35

frame_number = 0

# ==========================================
# 5. PROCESS VIDEO
# ==========================================

with open(CSV_OUTPUT, "w", newline="") as file:

    csv_writer = csv.writer(file)

    csv_writer.writerow([
        "Time",
        "Vehicle_ID",
        "Class",
        "Bounding_Box_Height",
        "Estimated_Distance_m",
        "Relative_Closing_Speed_mps"
    ])

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        current_time = frame_number / fps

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
            classes = result.boxes.cls.int().cpu().tolist()

            for box, track_id, class_id in zip(
                boxes, ids, classes
            ):

                x1, y1, x2, y2 = map(int, box)

                box_height = y2 - y1

                if box_height < 20:
                    continue

                # Assumed physical height
                real_height = VEHICLE_HEIGHTS[class_id]

                # Apparent-size distance estimate
                distance = (
                    focal_length * real_height / box_height
                )

                # Smooth distance
                if track_id in smoothed_distance:

                    distance = (
                        alpha * distance
                        + (1 - alpha) *
                        smoothed_distance[track_id]
                    )

                smoothed_distance[track_id] = distance

                # Relative closing speed
                speed = 0.0

                if track_id in previous_distance:

                    dt = current_time - previous_time[track_id]

                    if dt > 0:

                        speed = (
                            previous_distance[track_id]
                            - distance
                        ) / dt

                        if track_id in smoothed_speed:
                            speed = (
                                alpha * speed
                                + (1 - alpha) *
                                smoothed_speed[track_id]
                            )

                        smoothed_speed[track_id] = speed

                previous_distance[track_id] = distance
                previous_time[track_id] = current_time

                # Class name
                class_name = model.names[class_id]

                # Display information
                label = (
                    f"ID:{track_id} "
                    f"{class_name} "
                    f"D:{distance:.1f}m "
                    f"V:{speed:.1f}m/s"
                )

                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

                csv_writer.writerow([
                    round(current_time, 3),
                    track_id,
                    class_name,
                    box_height,
                    round(distance, 2),
                    round(speed, 2)
                ])

        writer.write(frame)

        frame_number += 1

        if frame_number % 100 == 0:
            print("Processed:", frame_number, "frames")

cap.release()
writer.release()

print("\nDistance estimation completed!")
print("Video:", VIDEO_OUTPUT)
print("CSV:", CSV_OUTPUT)
