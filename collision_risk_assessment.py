
import csv
import math
from pathlib import Path
from collections import defaultdict

# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

INPUT_CSV = BASE_DIR / "output" / "vehicle_movement.csv"
OUTPUT_CSV = BASE_DIR / "output" / "collision_risk_data.csv"

# Prediction horizon in seconds
PREDICTION_HORIZON = 4.0

# Risk thresholds
HIGH_RISK_TIME = 2.0
CAUTION_TIME = 4.0

# Maximum number of frames to retain per vehicle
HISTORY_SIZE = 5

# ==========================================
# 2. CHECK INPUT
# ==========================================

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Input CSV not found: {INPUT_CSV}\n"
        "Run vehicle_data_analysis.py first."
    )

# ==========================================
# 3. VEHICLE HISTORY
# ==========================================

history = defaultdict(list)

latest_vehicles = {}

# ==========================================
# 4. LOAD CSV DATA
# ==========================================

with open(INPUT_CSV, "r", newline="") as file:

    reader = csv.DictReader(file)
    rows = list(reader)

if not rows:
    raise ValueError("Vehicle movement CSV is empty.")

rows.sort(
    key=lambda row: (
        float(row["Time"]),
        int(row["Vehicle_ID"])
    )
)

# Group observations by timestamp/frame
frames = defaultdict(list)

for row in rows:

    vehicle_id = int(row["Vehicle_ID"])
    timestamp = float(row["Time"])

    center_x = float(row["Center_X"])
    center_y = float(row["Center_Y"])

    box_width = float(row["Width"])
    box_height = float(row["Height"])

    observation = {
        "id": vehicle_id,
        "time": timestamp,
        "x": center_x,
        "y": center_y,
        "width": box_width,
        "height": box_height
    }

    frames[timestamp].append(observation)

# ==========================================
# 5. OUTPUT FILE
# ==========================================

OUTPUT_CSV.parent.mkdir(
    parents=True,
    exist_ok=True
)

output_fields = [
    "Time",
    "Vehicle_A",
    "Vehicle_B",
    "Current_Distance_px",
    "Relative_Velocity_X_px_s",
    "Relative_Velocity_Y_px_s",
    "Closest_Approach_Time_s",
    "Predicted_Min_Distance_px",
    "Risk_Level"
]

risk_counts = defaultdict(int)

# ==========================================
# 6. COLLISION RISK ASSESSMENT
# ==========================================

with open(
    OUTPUT_CSV,
    "w",
    newline=""
) as output_file:

    writer = csv.DictWriter(
        output_file,
        fieldnames=output_fields
    )

    writer.writeheader()

    for timestamp in sorted(frames):

        current_frame = frames[timestamp]

        # Update vehicle tracking history
        for vehicle in current_frame:

            vehicle_id = vehicle["id"]

            history[vehicle_id].append(vehicle)

            history[vehicle_id] = history[vehicle_id][
                -HISTORY_SIZE:
            ]

            latest_vehicles[vehicle_id] = vehicle

        # Estimate image-plane velocity
        velocities = {}

        for vehicle_id, observations in history.items():

            if len(observations) < 2:
                continue

            first = observations[0]
            last = observations[-1]

            dt = last["time"] - first["time"]

            if dt <= 0:
                continue

            vx = (
                last["x"] - first["x"]
            ) / dt

            vy = (
                last["y"] - first["y"]
            ) / dt

            velocities[vehicle_id] = (vx, vy)

        # Compare every pair currently visible
        visible_ids = [
            vehicle["id"]
            for vehicle in current_frame
            if vehicle["id"] in velocities
        ]

        for i in range(len(visible_ids)):

            for j in range(i + 1, len(visible_ids)):

                id_a = visible_ids[i]
                id_b = visible_ids[j]

                vehicle_a = latest_vehicles[id_a]
                vehicle_b = latest_vehicles[id_b]

                # Relative position
                rx = vehicle_b["x"] - vehicle_a["x"]
                ry = vehicle_b["y"] - vehicle_a["y"]

                current_distance = math.hypot(rx, ry)

                # Relative velocity
                va = velocities[id_a]
                vb = velocities[id_b]

                rvx = vb[0] - va[0]
                rvy = vb[1] - va[1]

                relative_speed_squared = (
                    rvx ** 2 + rvy ** 2
                )

                # Estimate closest approach
                if relative_speed_squared < 1e-6:

                    closest_time = float("inf")
                    minimum_distance = current_distance

                else:

                    closest_time = -(
                        rx * rvx + ry * rvy
                    ) / relative_speed_squared

                    if closest_time < 0:

                        closest_time = 0.0

                    elif closest_time > PREDICTION_HORIZON:

                        closest_time = float("inf")

                    if math.isfinite(closest_time):

                        future_x = (
                            rx + rvx * closest_time
                        )

                        future_y = (
                            ry + rvy * closest_time
                        )

                        minimum_distance = math.hypot(
                            future_x,
                            future_y
                        )

                    else:

                        minimum_distance = current_distance

                # Estimate a pixel-based proximity threshold
                size_a = max(
                    vehicle_a["width"],
                    vehicle_a["height"]
                )

                size_b = max(
                    vehicle_b["width"],
                    vehicle_b["height"]
                )

                proximity_threshold = (
                    0.6 * (size_a + size_b) / 2
                )

                # ==================================
                # RISK CLASSIFICATION
                # ==================================

                risk = "SAFE"

                if (
                    current_distance <= proximity_threshold
                    and closest_time == 0
                ):

                    risk = "HIGH RISK"

                elif (
                    math.isfinite(closest_time)
                    and closest_time <= HIGH_RISK_TIME
                    and minimum_distance <= proximity_threshold
                ):

                    risk = "HIGH RISK"

                elif (
                    math.isfinite(closest_time)
                    and closest_time <= CAUTION_TIME
                    and minimum_distance <= (
                        proximity_threshold * 1.5
                    )
                ):

                    risk = "CAUTION"

                risk_counts[risk] += 1

                # ==================================
                # SAVE RESULTS
                # ==================================

                writer.writerow({

                    "Time": round(timestamp, 3),

                    "Vehicle_A": id_a,
                    "Vehicle_B": id_b,

                    "Current_Distance_px": round(
                        current_distance, 2
                    ),

                    "Relative_Velocity_X_px_s": round(
                        rvx, 2
                    ),

                    "Relative_Velocity_Y_px_s": round(
                        rvy, 2
                    ),

                    "Closest_Approach_Time_s": (
                        round(closest_time, 2)
                        if math.isfinite(closest_time)
                        else "N/A"
                    ),

                    "Predicted_Min_Distance_px": round(
                        minimum_distance, 2
                    ),

                    "Risk_Level": risk
                })

# ==========================================
# 7. FINAL REPORT
# ==========================================

print("\n================================")
print(" COLLISION RISK ANALYSIS")
print("================================")

print("Input:", INPUT_CSV)
print("Output:", OUTPUT_CSV)

print("\nRisk observations:")

for level in ["SAFE", "CAUTION", "HIGH RISK"]:

    print(
        f"{level}: {risk_counts[level]}"
    )

print("\nCollision risk analysis completed!")
