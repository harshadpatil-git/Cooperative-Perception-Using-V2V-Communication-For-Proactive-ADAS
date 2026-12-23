
import csv
import math
import cv2

from pathlib import Path
from collections import defaultdict

# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "test_videos" / "dashcam.mp4"

PREDICTION_CSV = BASE_DIR / "output" / "trajectory_predictions_v3.csv"

MOVEMENT_CSV = (
    BASE_DIR / "output" / "vehicle_movement.csv"
)

OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

VALIDATION_CSV = OUTPUT_DIR / "trajectory_validation_v3.csv"

SUMMARY_CSV = OUTPUT_DIR / "trajectory_validation_v3_summary.csv"

# ==================================================
# 2. CHECK INPUT FILES
# ==================================================

for path in [
    VIDEO_PATH,
    PREDICTION_CSV,
    MOVEMENT_CSV
]:

    if not path.exists():
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

# ==================================================
# 3. GET VIDEO FPS
# ==================================================

cap = cv2.VideoCapture(str(VIDEO_PATH))

if not cap.isOpened():
    raise RuntimeError("Cannot open source video")

fps = cap.get(cv2.CAP_PROP_FPS)
video_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
video_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

if fps <= 0:
    raise ValueError("Invalid video FPS")

print("Video FPS:", fps)

# ==================================================
# 4. LOAD ACTUAL VEHICLE POSITIONS
# ==================================================

# Key: (Vehicle_ID, Frame)
# Value: actual X and Y coordinates

actual_positions = {}

with open(
    MOVEMENT_CSV,
    "r",
    newline=""
) as file:

    reader = csv.DictReader(file)

    required = {
        "Frame",
        "Vehicle_ID",
        "Center_X",
        "Center_Y"
    }

    if not required.issubset(reader.fieldnames or []):
        raise ValueError(
            "vehicle_movement.csv is missing required columns"
        )

    for row in reader:

        vehicle_id = int(row["Vehicle_ID"])
        frame = int(row["Frame"])

        actual_positions[(vehicle_id, frame)] = {
            "x": float(row["Center_X"]),
            "y": float(row["Center_Y"])
        }

print(
    "Actual observations loaded:",
    len(actual_positions)
)

# ==================================================
# 5. VALIDATE PREDICTIONS
# ==================================================

validation_results = []

total_predictions = 0
matched_predictions = 0
unmatched_predictions = 0

with open(
    PREDICTION_CSV,
    "r",
    newline=""
) as prediction_file:

    reader = csv.DictReader(prediction_file)

    required = {
        "Frame",
        "Vehicle_ID",
        "Prediction_Time_s",
        "Predicted_X",
        "Predicted_Y"
    }

    if not required.issubset(reader.fieldnames or []):
        raise ValueError(
            "trajectory_predictions.csv is missing required columns"
        )

    for row in reader:

        total_predictions += 1

        vehicle_id = int(row["Vehicle_ID"])

        current_frame = int(row["Frame"])

        horizon = float(row["Prediction_Time_s"])

        predicted_x = float(row["Predicted_X"])
        predicted_y = float(row["Predicted_Y"])

        # Determine the corresponding future frame
        future_frame = (
            current_frame + round(horizon * fps)
        )

        # Find the actual future observation
        actual = actual_positions.get(
            (vehicle_id, future_frame)
        )

        # No matching future observation
        if actual is None:

            unmatched_predictions += 1

            continue

        actual_x = actual["x"]
        actual_y = actual["y"]

        # Calculate coordinate errors
        error_x = predicted_x - actual_x
        error_y = predicted_y - actual_y

        # Euclidean pixel error
        euclidean_error = math.sqrt(
            error_x ** 2 + error_y ** 2
        )

        # Check whether prediction falls outside frame
        predicted_outside = (
            predicted_x < 0
            or predicted_x >= video_width
            or predicted_y < 0
            or predicted_y >= video_height
        )

        validation_results.append({

            "vehicle_id": vehicle_id,

            "current_frame": current_frame,

            "future_frame": future_frame,

            "horizon": horizon,

            "predicted_x": predicted_x,

            "predicted_y": predicted_y,

            "actual_x": actual_x,

            "actual_y": actual_y,

            "error_x": error_x,

            "error_y": error_y,

            "absolute_error_x": abs(error_x),

            "absolute_error_y": abs(error_y),

            "euclidean_error": euclidean_error,

            "predicted_outside": predicted_outside
        })

        matched_predictions += 1

# ==================================================
# 6. SAVE INDIVIDUAL VALIDATION RESULTS
# ==================================================

fieldnames = [
    "Vehicle_ID",
    "Current_Frame",
    "Future_Frame",
    "Prediction_Time_s",
    "Predicted_X",
    "Predicted_Y",
    "Actual_X",
    "Actual_Y",
    "Error_X",
    "Error_Y",
    "Absolute_Error_X",
    "Absolute_Error_Y",
    "Euclidean_Error_px",
    "Predicted_Outside_Frame"
]

with open(
    VALIDATION_CSV,
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()

    for result in validation_results:

        writer.writerow({

            "Vehicle_ID": result["vehicle_id"],

            "Current_Frame": result["current_frame"],

            "Future_Frame": result["future_frame"],

            "Prediction_Time_s": result["horizon"],

            "Predicted_X": round(
                result["predicted_x"], 2
            ),

            "Predicted_Y": round(
                result["predicted_y"], 2
            ),

            "Actual_X": round(
                result["actual_x"], 2
            ),

            "Actual_Y": round(
                result["actual_y"], 2
            ),

            "Error_X": round(
                result["error_x"], 2
            ),

            "Error_Y": round(
                result["error_y"], 2
            ),

            "Absolute_Error_X": round(
                result["absolute_error_x"], 2
            ),

            "Absolute_Error_Y": round(
                result["absolute_error_y"], 2
            ),

            "Euclidean_Error_px": round(
                result["euclidean_error"], 2
            ),

            "Predicted_Outside_Frame": result[
                "predicted_outside"
            ]
        })

# ==================================================
# 7. CALCULATE ACCURACY METRICS
# ==================================================

def calculate_metrics(results):

    if not results:
        return None

    errors_x = [
        item["error_x"] for item in results
    ]

    errors_y = [
        item["error_y"] for item in results
    ]

    absolute_x = [
        abs(value) for value in errors_x
    ]

    absolute_y = [
        abs(value) for value in errors_y
    ]

    euclidean = [
        item["euclidean_error"] for item in results
    ]

    mae_x = sum(absolute_x) / len(absolute_x)

    mae_y = sum(absolute_y) / len(absolute_y)

    mean_euclidean = (
        sum(euclidean) / len(euclidean)
    )

    rmse_2d = math.sqrt(
        sum(value ** 2 for value in euclidean)
        / len(euclidean)
    )

    sorted_errors = sorted(euclidean)

    p90_index = min(
        len(sorted_errors) - 1,
        math.ceil(0.90 * len(sorted_errors)) - 1
    )

    return {

        "samples": len(results),

        "MAE_X_px": mae_x,

        "MAE_Y_px": mae_y,

        "Mean_Error_2D_px": mean_euclidean,

        "RMSE_2D_px": rmse_2d,

        "Median_Error_2D_px": (
            sorted_errors[len(sorted_errors) // 2]
        ),

        "P90_Error_2D_px": sorted_errors[p90_index]
    }

# ==================================================
# 8. GROUP RESULTS BY PREDICTION HORIZON
# ==================================================

horizons = [1.0, 2.0, 3.0]

summary_results = []

for horizon in horizons:

    group = [

        item for item in validation_results

        if abs(item["horizon"] - horizon) < 0.001

    ]

    metrics = calculate_metrics(group)

    if metrics is None:

        print(
            f"\nNo matched observations for {horizon}s"
        )

        continue

    summary_results.append({

        "Prediction_Time_s": horizon,

        **metrics

    })

# ==================================================
# 9. SAVE SUMMARY CSV
# ==================================================

summary_fields = [
    "Prediction_Time_s",
    "samples",
    "MAE_X_px",
    "MAE_Y_px",
    "Mean_Error_2D_px",
    "RMSE_2D_px",
    "Median_Error_2D_px",
    "P90_Error_2D_px"
]

with open(
    SUMMARY_CSV,
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=summary_fields
    )

    writer.writeheader()

    for item in summary_results:

        writer.writerow({

            key: (
                round(value, 3)
                if isinstance(value, float)
                else value
            )

            for key, value in item.items()

        })

# ==================================================
# 10. DISPLAY RESULTS
# ==================================================

print("\n==========================================")
print(" TRAJECTORY PREDICTION VALIDATION")
print("==========================================")

print("Total predictions:", total_predictions)

print("Matched predictions:", matched_predictions)

print("Unmatched predictions:", unmatched_predictions)

if total_predictions > 0:

    match_percentage = (
        matched_predictions / total_predictions
    ) * 100

    print(
        "Matching percentage:",
        round(match_percentage, 2),
        "%"
    )

print("\n------------------------------------------")
print(" PREDICTION ACCURACY BY TIME HORIZON")
print("------------------------------------------")

for item in summary_results:

    print(
        f"\nPrediction horizon: "
        f"{item['Prediction_Time_s']} seconds"
    )

    print("Samples:", item["samples"])

    print(
        "MAE X:",
        round(item["MAE_X_px"], 2),
        "pixels"
    )

    print(
        "MAE Y:",
        round(item["MAE_Y_px"], 2),
        "pixels"
    )

    print(
        "Mean 2D error:",
        round(item["Mean_Error_2D_px"], 2),
        "pixels"
    )

    print(
        "2D RMSE:",
        round(item["RMSE_2D_px"], 2),
        "pixels"
    )

    print(
        "90th percentile error:",
        round(item["P90_Error_2D_px"], 2),
        "pixels"
    )

print("\n==========================================")

print("Validation completed!")

print("\nGenerated files:")

print(VALIDATION_CSV)

print(SUMMARY_CSV)
