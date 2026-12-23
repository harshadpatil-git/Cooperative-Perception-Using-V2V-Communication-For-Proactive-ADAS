"""
Trajectory Prediction V3
Constant-Acceleration Kalman Filter for YOLO11 vehicle tracks.

Input:
    vehicle_movement.csv
Required columns:
    Frame, Time, Vehicle_ID, Center_X, Center_Y

Outputs:
    output/trajectory_predictions_v3.csv
    output/trajectory_prediction_v3.mp4 (if the source video is found)

The prediction CSV intentionally keeps the same column names as V2 so the
existing trajectory_validation.py can be adapted with minimal changes.
"""

from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------
# 1. PATHS AND SETTINGS
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
INPUT_CSV = BASE_DIR / "output" / "vehicle_movement.csv"
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PREDICTION_CSV = OUTPUT_DIR / "trajectory_predictions_v3.csv"
OUTPUT_VIDEO = OUTPUT_DIR / "trajectory_prediction_v3.mp4"

# The script checks these locations in order. Add your actual video path
# here if your video is stored somewhere else.
VIDEO_CANDIDATES = [
    BASE_DIR / "test_videos" / "dashcam.mp4",
    BASE_DIR / "dashcam.mp4",
    BASE_DIR / "traffic.mp4",
    BASE_DIR / "vehicle_analysis.mp4",
]

PREDICTION_HORIZONS = [1.0, 2.0, 3.0]
MIN_OBSERVATIONS = 5
MAX_TRACK_GAP_SECONDS = 1.0

# Measurement noise variance in pixel^2.
# Increase this if detections are very noisy; decrease cautiously if stable.
MEASUREMENT_NOISE = 16.0

# Continuous white-jerk process-noise strength.
# This controls how quickly the filter can adapt to changes in acceleration.
PROCESS_NOISE = 80.0

# ---------------------------------------------------------------------
# 2. CONSTANT-ACCELERATION KALMAN FILTER
# State: [x, y, vx, vy, ax, ay]
# Measurement: [x, y]
# ---------------------------------------------------------------------

class ConstantAccelerationKalman:
    def __init__(self, x, y):
        self.state = np.array(
            [[float(x)], [float(y)], [0.0], [0.0], [0.0], [0.0]],
            dtype=float
        )

        self.P = np.diag([
            100.0, 100.0,   # position uncertainty
            400.0, 400.0,   # velocity uncertainty
            900.0, 900.0    # acceleration uncertainty
        ])

        self.H = np.array([
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        ])

        self.R = np.eye(2) * MEASUREMENT_NOISE
        self.last_time = None

    @staticmethod
    def transition_matrix(dt):
        half_dt2 = 0.5 * dt * dt
        return np.array([
            [1, 0, dt, 0, half_dt2, 0],
            [0, 1, 0, dt, 0, half_dt2],
            [0, 0, 1, 0, dt, 0],
            [0, 0, 0, 1, 0, dt],
            [0, 0, 0, 0, 1, 0],
            [0, 0, 0, 0, 0, 1]
        ], dtype=float)

    @staticmethod
    def process_noise_matrix(dt):
        # White-jerk model, applied independently to x and y.
        q = PROCESS_NOISE
        d2 = dt * dt
        d3 = d2 * dt
        d4 = d3 * dt
        d5 = d4 * dt

        block = q * np.array([
            [d5 / 20.0, d4 / 8.0, d3 / 6.0],
            [d4 / 8.0, d3 / 3.0, d2 / 2.0],
            [d3 / 6.0, d2 / 2.0, dt]
        ])

        Q = np.zeros((6, 6), dtype=float)
        # x, vx, ax occupy state indices 0, 2, 4
        # y, vy, ay occupy state indices 1, 3, 5
        x_idx = [0, 2, 4]
        y_idx = [1, 3, 5]
        for i in range(3):
            for j in range(3):
                Q[x_idx[i], x_idx[j]] = block[i, j]
                Q[y_idx[i], y_idx[j]] = block[i, j]
        return Q

    def predict(self, dt):
        dt = max(float(dt), 1e-3)
        F = self.transition_matrix(dt)
        Q = self.process_noise_matrix(dt)

        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q

    def update(self, x, y):
        z = np.array([[float(x)], [float(y)]])
        innovation = z - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.state = self.state + K @ innovation

        # Joseph form is more numerically stable than (I-KH)P.
        I = np.eye(6)
        IKH = I - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ self.R @ K.T

    def step(self, x, y, timestamp):
        timestamp = float(timestamp)

        if self.last_time is None:
            self.last_time = timestamp
            self.update(x, y)
            return

        dt = timestamp - self.last_time
        if dt <= 0:
            # Ignore duplicate/out-of-order timestamps.
            return

        self.predict(dt)
        self.update(x, y)
        self.last_time = timestamp

    def future_position(self, horizon):
        F = self.transition_matrix(float(horizon))
        future_state = F @ self.state
        return float(future_state[0, 0]), float(future_state[1, 0])


# ---------------------------------------------------------------------
# 3. LOAD AND CHECK TRACK DATA
# ---------------------------------------------------------------------

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Input file not found: {INPUT_CSV}\n"
        "Place vehicle_movement.csv in the same folder as this script."
    )

data = pd.read_csv(INPUT_CSV)

required_columns = [
    "Frame", "Time", "Vehicle_ID", "Center_X", "Center_Y"
]
missing = [c for c in required_columns if c not in data.columns]
if missing:
    raise ValueError(f"Missing required columns in vehicle_movement.csv: {missing}")

data = data.dropna(subset=required_columns).copy()
data["Frame"] = pd.to_numeric(data["Frame"], errors="coerce")
data["Time"] = pd.to_numeric(data["Time"], errors="coerce")
data["Vehicle_ID"] = pd.to_numeric(data["Vehicle_ID"], errors="coerce")
data["Center_X"] = pd.to_numeric(data["Center_X"], errors="coerce")
data["Center_Y"] = pd.to_numeric(data["Center_Y"], errors="coerce")
data = data.dropna(subset=required_columns)

data = data.sort_values(["Vehicle_ID", "Time", "Frame"]).reset_index(drop=True)

# ---------------------------------------------------------------------
# 4. FILTER EACH VEHICLE TRACK AND GENERATE FUTURE POSITIONS
# ---------------------------------------------------------------------

prediction_rows = []

for vehicle_id, track in data.groupby("Vehicle_ID"):
    track = track.sort_values(["Time", "Frame"]).reset_index(drop=True)

    if len(track) < MIN_OBSERVATIONS:
        continue

    kalman = None
    previous_time = None
    observations_seen = 0

    for row in track.itertuples(index=False):
        timestamp = float(row.Time)
        x = float(row.Center_X)
        y = float(row.Center_Y)

        if previous_time is not None:
            gap = timestamp - previous_time
            if gap <= 0:
                continue

            if gap > MAX_TRACK_GAP_SECONDS:
                # A long gap may indicate a lost/reassigned track.
                kalman = None
                observations_seen = 0

        if kalman is None:
            kalman = ConstantAccelerationKalman(x, y)
            kalman.last_time = timestamp
            observations_seen = 1
        else:
            kalman.step(x, y, timestamp)
            observations_seen += 1

        previous_time = timestamp

        if observations_seen < MIN_OBSERVATIONS:
            continue

        # State values after the measurement update.
        vx = float(kalman.state[2, 0])
        vy = float(kalman.state[3, 0])

        for horizon in PREDICTION_HORIZONS:
            predicted_x, predicted_y = kalman.future_position(horizon)

            prediction_rows.append({
                "Frame": int(row.Frame),
                "Time": round(timestamp, 3),
                "Vehicle_ID": int(vehicle_id),
                "Current_X": x,
                "Current_Y": y,
                "Velocity_X_px_s": vx,
                "Velocity_Y_px_s": vy,
                "Prediction_Time_s": float(horizon),
                "Predicted_X": predicted_x,
                "Predicted_Y": predicted_y
            })

predictions = pd.DataFrame(prediction_rows)

if predictions.empty:
    raise RuntimeError(
        "No predictions were generated. Check the input CSV and track lengths."
    )

predictions.to_csv(PREDICTION_CSV, index=False)

print("\nTrajectory Prediction V3 completed.")
print(f"Input observations: {len(data)}")
print(f"Vehicles processed: {data['Vehicle_ID'].nunique()}")
print(f"Predicted positions: {len(predictions)}")
print(f"Output CSV: {PREDICTION_CSV}")

print("\nPredictions by horizon:")
print(predictions["Prediction_Time_s"].value_counts().sort_index().to_string())

# ---------------------------------------------------------------------
# 5. OPTIONAL ANNOTATED VIDEO
# ---------------------------------------------------------------------

video_path = next((p for p in VIDEO_CANDIDATES if p.exists()), None)

if video_path is None:
    print("\nNo source video found in the configured locations.")
    print("CSV was saved successfully; annotated video was skipped.")
else:
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        print(f"\nCould not open source video: {video_path}")
    else:
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0:
            fps = 30.0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(
            str(OUTPUT_VIDEO), fourcc, fps, (width, height)
        )

        by_frame = {
            int(frame): group
            for frame, group in predictions.groupby("Frame")
        }

        frame_number = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Draw current tracked center and predicted future points.
            if frame_number in by_frame:
                frame_predictions = by_frame[frame_number]

                for vehicle_id, vehicle_group in frame_predictions.groupby("Vehicle_ID"):
                    first = vehicle_group.iloc[0]
                    current_point = (
                        int(round(first["Current_X"])),
                        int(round(first["Current_Y"]))
                    )

                    cv2.circle(frame, current_point, 5, (255, 255, 0), -1)
                    cv2.putText(
                        frame, f"ID {int(vehicle_id)}",
                        (current_point[0] + 6, current_point[1] - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 0), 1
                    )

                    for _, pred in vehicle_group.iterrows():
                        px = int(round(pred["Predicted_X"]))
                        py = int(round(pred["Predicted_Y"]))

                        # Draw only points that fall inside the image.
                        if 0 <= px < width and 0 <= py < height:
                            horizon = pred["Prediction_Time_s"]
                            cv2.circle(frame, (px, py), 5, (0, 0, 255), -1)
                            cv2.putText(
                                frame, f"{horizon:.0f}s",
                                (px + 5, py - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1
                            )

            writer.write(frame)
            frame_number += 1

        cap.release()
        writer.release()

        print(f"Source video: {video_path}")
        print(f"Video frames processed: {frame_number}/{total_frames}")
        print(f"Output video: {OUTPUT_VIDEO}")
