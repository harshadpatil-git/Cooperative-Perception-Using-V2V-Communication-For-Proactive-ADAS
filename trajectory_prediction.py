
import cv2
import csv
import math
import numpy as np

from pathlib import Path
from collections import defaultdict, deque

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "test_videos" / "dashcam.mp4"

INPUT_CSV = BASE_DIR / "output" / "vehicle_movement.csv"

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

VIDEO_OUTPUT = OUTPUT_DIR / "trajectory_prediction.mp4"

CSV_OUTPUT = OUTPUT_DIR / "trajectory_predictions.csv"

# Prediction settings
PREDICTION_TIMES = [1.0, 2.0, 3.0]

# Number of recent observations used for prediction
HISTORY_LENGTH = 15

# Minimum observations required
MIN_HISTORY = 5

# Maximum history gap allowed
MAX_HISTORY_GAP = 0.5

# ==================================================
# 2. CHECK INPUT FILES
# ==================================================

if not VIDEO_PATH.exists():
    raise FileNotFoundError(
        f"Video not found: {VIDEO_PATH}"
    )

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"CSV not found: {INPUT_CSV}"
    )

# ==================================================
# 3. LOAD VIDEO
# ==================================================

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Cannot open input video")

fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    raise ValueError("Invalid video FPS")

print("Video resolution:", width, "x", height)
print("FPS:", fps)
print("Total frames:", total_frames)

# ==================================================
# 4. VIDEO WRITER
# ==================================================

writer = cv2.VideoWriter(
    str(VIDEO_OUTPUT),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Cannot create output video")

# ==================================================
# 5. LOAD TRACKING DATA
# ==================================================

frame_data = defaultdict(list)

vehicle_history = defaultdict(
    lambda: deque(maxlen=HISTORY_LENGTH)
)

with open(INPUT_CSV, "r", newline="") as file:

    reader = csv.DictReader(file)

    required_columns = {
        "Frame",
        "Time",
        "Vehicle_ID",
        "Center_X",
        "Center_Y"
    }

    if not required_columns.issubset(reader.fieldnames or []):
        raise ValueError(
            "Input CSV is missing required columns."
        )

    for row in reader:

        frame_number = int(row["Frame"])

        observation = {
            "frame": frame_number,
            "time": float(row["Time"]),
            "id": int(row["Vehicle_ID"]),
            "x": float(row["Center_X"]),
            "y": float(row["Center_Y"]),
            "x1": int(float(row["X1"])),
            "y1": int(float(row["Y1"])),
            "x2": int(float(row["X2"])),
            "y2": int(float(row["Y2"]))
        }

        frame_data[frame_number].append(observation)

print("Tracking observations loaded:", sum(
    len(items) for items in frame_data.values()
))

# ==================================================
# 6. TRAJECTORY PREDICTION FUNCTION
# ==================================================

def predict_trajectory(history):

    """
    Estimate image-plane velocity using linear regression.

    Returns:
        Current fitted position
        X velocity in pixels/second
        Y velocity in pixels/second
    """

    if len(history) < MIN_HISTORY:
        return None

    observations = list(history)

    times = np.array(
        [item["time"] for item in observations],
        dtype=float
    )

    xs = np.array(
        [item["x"] for item in observations],
        dtype=float
    )

    ys = np.array(
        [item["y"] for item in observations],
        dtype=float
    )

    # Reject irregular observation gaps
    if np.any(np.diff(times) <= 0):
        return None

    if np.any(np.diff(times) > MAX_HISTORY_GAP):
        return None

    # Use time relative to the latest observation
    relative_times = times - times[-1]

    # Linear regression
    vx, x_intercept = np.polyfit(
        relative_times, xs, 1
    )

    vy, y_intercept = np.polyfit(
        relative_times, ys, 1
    )

    current_x = x_intercept
    current_y = y_intercept

    return (
        current_x,
        current_y,
        vx,
        vy
    )

# ==================================================
# 7. DRAWING FUNCTIONS
# ==================================================

def get_vehicle_color(vehicle_id):

    """
    Generate a consistent color for each tracking ID.
    """

    np.random.seed(vehicle_id * 17)

    color = tuple(
        int(value)
        for value in np.random.randint(80, 255, 3)
    )

    return color



def draw_trajectory(frame, x, y, vx, vy, color):

    points = []

    for seconds in PREDICTION_TIMES:

        future_x = x + vx * seconds
        future_y = y + vy * seconds

        if (
            0 <= future_x < width
            and 0 <= future_y < height
        ):
            points.append((
                (int(future_x), int(future_y)),
                seconds
            ))

    # Draw predicted trajectory
    for i in range(len(points) - 1):

        cv2.line(
            frame,
            points[i][0],
            points[i + 1][0],
            color,
            2,
            cv2.LINE_AA
        )

    # Draw prediction points and correct labels
    for point, seconds in points:

        cv2.circle(
            frame,
            point,
            5,
            color,
            -1
        )

        cv2.putText(
            frame,
            f"+{seconds:.0f}s",
            (point[0] + 5, point[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1
        )



# ==================================================
# 8. PROCESS FRAMES AND PREDICT
# ==================================================

prediction_count = 0

with open(
    CSV_OUTPUT,
    "w",
    newline=""
) as output_file:

    csv_writer = csv.writer(output_file)

    csv_writer.writerow([
        "Frame",
        "Time",
        "Vehicle_ID",
        "Current_X",
        "Current_Y",
        "Velocity_X_px_s",
        "Velocity_Y_px_s",
        "Prediction_Time_s",
        "Predicted_X",
        "Predicted_Y"
    ])

    frame_number = 0

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        current_observations = frame_data.get(
            frame_number, []
        )

        # ------------------------------------------
        # UPDATE TRACKING HISTORY
        # ------------------------------------------

        for vehicle in current_observations:

            vehicle_id = vehicle["id"]

            vehicle_history[vehicle_id].append(
                vehicle
            )

        # ------------------------------------------
        # DRAW CURRENT VEHICLES
        # ------------------------------------------

        for vehicle in current_observations:

            vehicle_id = vehicle["id"]

            x1 = vehicle["x1"]
            y1 = vehicle["y1"]
            x2 = vehicle["x2"]
            y2 = vehicle["y2"]

            color = get_vehicle_color(vehicle_id)

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                frame,
                f"ID: {vehicle_id}",
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

            # --------------------------------------
            # PREDICT TRAJECTORY
            # --------------------------------------

            history = vehicle_history[vehicle_id]

            prediction = predict_trajectory(history)

            if prediction is None:
                continue

            current_x, current_y, vx, vy = prediction

            draw_trajectory(
                frame,
                current_x,
                current_y,
                vx,
                vy,
                color
            )

            # --------------------------------------
            # SAVE FUTURE POSITIONS
            # --------------------------------------

            for prediction_time in PREDICTION_TIMES:

                future_x = (
                    current_x + vx * prediction_time
                )

                future_y = (
                    current_y + vy * prediction_time
                )

                csv_writer.writerow([
                    frame_number,
                    round(vehicle["time"], 3),
                    vehicle_id,
                    round(current_x, 2),
                    round(current_y, 2),
                    round(vx, 2),
                    round(vy, 2),
                    prediction_time,
                    round(future_x, 2),
                    round(future_y, 2)
                ])

                prediction_count += 1

        # ------------------------------------------
        # INFORMATION PANEL
        # ------------------------------------------

        cv2.putText(
            frame,
            "YOLO11 - VEHICLE TRAJECTORY PREDICTION",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Predictions: +1s, +2s, +3s",
            (20, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        writer.write(frame)

        frame_number += 1

        if frame_number % 100 == 0:

            print(
                "Processed frames:",
                frame_number
            )

# ==================================================
# 9. RELEASE RESOURCES
# ==================================================

cap.release()
writer.release()

# ==================================================
# 10. FINAL REPORT
# ==================================================

print("\n====================================")
print(" VEHICLE TRAJECTORY PREDICTION")
print("====================================")

print("Frames processed:", frame_number)

print("Predicted positions:", prediction_count)

print("\nOutput files:")

print("Video:", VIDEO_OUTPUT)

print("CSV:", CSV_OUTPUT)

print("\nTrajectory prediction completed!")
