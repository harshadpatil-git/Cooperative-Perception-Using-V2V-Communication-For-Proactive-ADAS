
import cv2
import csv
import math
import numpy as np

from pathlib import Path
from collections import defaultdict

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "test_videos" / "dashcam.mp4"

INPUT_CSV = (
    BASE_DIR / "output" / "vehicle_movement.csv"
)

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

VIDEO_OUTPUT = (
    OUTPUT_DIR / "trajectory_prediction_v2.mp4"
)

CSV_OUTPUT = (
    OUTPUT_DIR / "trajectory_predictions_v2.csv"
)

PREDICTION_TIMES = [1.0, 2.0, 3.0]

MIN_OBSERVATIONS = 5

MAX_TRACK_GAP = 1.0

# Measurement noise variance (pixels squared)
MEASUREMENT_NOISE = 16.0

# Process acceleration noise parameter
PROCESS_NOISE = 100.0

# ==================================================
# 2. CUSTOM KALMAN FILTER
# ==================================================

class VehicleKalmanFilter:

    def __init__(self, x, y, timestamp):

        # State: [x, y, vx, vy]
        self.state = np.array([
            [x],
            [y],
            [0.0],
            [0.0]
        ], dtype=float)

        # Initial uncertainty
        self.P = np.diag([
            25.0,
            25.0,
            400.0,
            400.0
        ])

        self.last_time = timestamp

        self.observations = 1

        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=float)

        self.R = np.eye(2) * MEASUREMENT_NOISE

    def predict(self, dt):

        dt = max(dt, 0.001)

        # Constant velocity transition matrix
        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=float)

        # Process noise covariance
        q = PROCESS_NOISE

        Q = q * np.array([
            [dt**4 / 4, 0, dt**3 / 2, 0],
            [0, dt**4 / 4, 0, dt**3 / 2],
            [dt**3 / 2, 0, dt**2, 0],
            [0, dt**3 / 2, 0, dt**2]
        ], dtype=float)

        # Predict state
        self.state = F @ self.state

        # Predict covariance
        self.P = F @ self.P @ F.T + Q

    def update(self, x, y, timestamp):

        dt = timestamp - self.last_time

        if dt <= 0:
            return False

        self.predict(dt)

        # Actual YOLO observation
        measurement = np.array([
            [x],
            [y]
        ], dtype=float)

        # Innovation
        innovation = measurement - self.H @ self.state

        # Innovation covariance
        S = self.H @ self.P @ self.H.T + self.R

        # Kalman gain
        K = self.P @ self.H.T @ np.linalg.inv(S)

        # Correct state
        self.state = (
            self.state + K @ innovation
        )

        # Correct covariance (Joseph form)
        I = np.eye(4)

        IKH = I - K @ self.H

        self.P = (
            IKH @ self.P @ IKH.T
            + K @ self.R @ K.T
        )

        self.last_time = timestamp

        self.observations += 1

        return True

    def get_state(self):

        return (
            float(self.state[0, 0]),
            float(self.state[1, 0]),
            float(self.state[2, 0]),
            float(self.state[3, 0])
        )

    def future_position(self, seconds):

        x, y, vx, vy = self.get_state()

        future_x = x + vx * seconds

        future_y = y + vy * seconds

        return future_x, future_y


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def get_color(vehicle_id):

    # Deterministic color for each vehicle
    return (
        int(80 + (vehicle_id * 37) % 176),
        int(80 + (vehicle_id * 67) % 176),
        int(80 + (vehicle_id * 97) % 176)
    )


def draw_predictions(frame, kalman, color):

    current_x, current_y, vx, vy = (
        kalman.get_state()
    )

    points = []

    for seconds in PREDICTION_TIMES:

        future_x, future_y = (
            kalman.future_position(seconds)
        )

        if (
            0 <= future_x < width
            and 0 <= future_y < height
        ):

            points.append((
                (int(future_x), int(future_y)),
                seconds
            ))

    # Draw future trajectory
    for i in range(len(points) - 1):

        cv2.line(
            frame,
            points[i][0],
            points[i + 1][0],
            color,
            2,
            cv2.LINE_AA
        )

    # Draw future positions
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
# 4. CHECK INPUT FILES
# ==================================================

if not VIDEO_PATH.exists():
    raise FileNotFoundError(
        f"Video not found: {VIDEO_PATH}"
    )

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Tracking CSV not found: {INPUT_CSV}"
    )

# ==================================================
# 5. LOAD VIDEO
# ==================================================

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Cannot open dashcam video")

fps = cap.get(cv2.CAP_PROP_FPS)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    raise ValueError("Invalid video FPS")

writer = cv2.VideoWriter(
    str(VIDEO_OUTPUT),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (width, height)
)

if not writer.isOpened():
    raise RuntimeError("Cannot create output video")

print("Video resolution:", width, "x", height)
print("FPS:", fps)

# ==================================================
# 6. LOAD VEHICLE TRACKING DATA
# ==================================================

frame_data = defaultdict(list)

with open(
    INPUT_CSV,
    "r",
    newline=""
) as file:

    reader = csv.DictReader(file)

    required = {
        "Frame",
        "Time",
        "Vehicle_ID",
        "Center_X",
        "Center_Y",
        "X1",
        "Y1",
        "X2",
        "Y2"
    }

    if not required.issubset(reader.fieldnames or []):
        raise ValueError(
            "Tracking CSV is missing required columns"
        )

    for row in reader:

        frame_number = int(row["Frame"])

        frame_data[frame_number].append({

            "id": int(row["Vehicle_ID"]),

            "time": float(row["Time"]),

            "x": float(row["Center_X"]),

            "y": float(row["Center_Y"]),

            "x1": int(float(row["X1"])),

            "y1": int(float(row["Y1"])),

            "x2": int(float(row["X2"])),

            "y2": int(float(row["Y2"]))

        })

print(
    "Tracking observations loaded:",
    sum(len(v) for v in frame_data.values())
)

# ==================================================
# 7. INITIALIZE TRACKING FILTERS
# ==================================================

filters = {}

prediction_count = 0

frame_number = 0

# ==================================================
# 8. PROCESS VIDEO
# ==================================================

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

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        observations = frame_data.get(
            frame_number, []
        )

        # ------------------------------------------
        # UPDATE EACH VEHICLE FILTER
        # ------------------------------------------

        for vehicle in observations:

            vehicle_id = vehicle["id"]

            x = vehicle["x"]

            y = vehicle["y"]

            timestamp = vehicle["time"]

            if vehicle_id not in filters:

                filters[vehicle_id] = (
                    VehicleKalmanFilter(
                        x, y, timestamp
                    )
                )

            else:

                kalman = filters[vehicle_id]

                gap = timestamp - kalman.last_time

                # Reset after a long tracking interruption
                if gap > MAX_TRACK_GAP or gap <= 0:

                    filters[vehicle_id] = (
                        VehicleKalmanFilter(
                            x, y, timestamp
                        )
                    )

                else:

                    kalman.update(
                        x, y, timestamp
                    )

        # ------------------------------------------
        # DRAW DETECTED VEHICLES
        # ------------------------------------------

        for vehicle in observations:

            vehicle_id = vehicle["id"]

            color = get_color(vehicle_id)

            x1 = vehicle["x1"]
            y1 = vehicle["y1"]
            x2 = vehicle["x2"]
            y2 = vehicle["y2"]

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            kalman = filters[vehicle_id]

            current_x, current_y, vx, vy = (
                kalman.get_state()
            )

            label = (
                f"ID:{vehicle_id} "
                f"Vx:{vx:.1f} "
                f"Vy:{vy:.1f}"
            )

            cv2.putText(
                frame,
                label,
                (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                2
            )

            # --------------------------------------
            # PREDICT ONLY AFTER ENOUGH OBSERVATIONS
            # --------------------------------------

            if kalman.observations < MIN_OBSERVATIONS:
                continue

            draw_predictions(
                frame,
                kalman,
                color
            )

            # --------------------------------------
            # SAVE FUTURE POSITIONS
            # --------------------------------------

            for prediction_time in PREDICTION_TIMES:

                future_x, future_y = (
                    kalman.future_position(
                        prediction_time
                    )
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
            "YOLO11 - KALMAN TRAJECTORY PREDICTION V2",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "Kalman Filter | +1s | +2s | +3s",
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

print("\n========================================")

print(" KALMAN TRAJECTORY PREDICTION V2")

print("========================================")

print("Frames processed:", frame_number)

print("Predicted positions:", prediction_count)

print("\nOutput video:", VIDEO_OUTPUT)

print("Output CSV:", CSV_OUTPUT)

print("\nTrajectory prediction V2 completed!")
