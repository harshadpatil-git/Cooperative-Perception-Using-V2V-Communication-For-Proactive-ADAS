
from ultralytics import YOLO
import torch
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "test_videos" / "dashcam.mp4"
OUTPUT_DIR = BASE_DIR / "output"

# Check GPU
device = 0 if torch.cuda.is_available() else "cpu"

print("Using device:", device)
print("Input video:", VIDEO_PATH)

# Check video exists
if not VIDEO_PATH.exists():
    raise FileNotFoundError("Dashcam video not found!")

# Load YOLO11
model = YOLO("yolo11n.pt")

# Vehicle tracking
results = model.track(
    source=str(VIDEO_PATH),
    tracker="bytetrack.yaml",
    classes=[2, 3, 5, 7],
    conf=0.4,
    device=device,
    save=True,
    show=True,
    project=str(OUTPUT_DIR),
    name="dashcam_tracking"
)

print("Dashcam analysis completed!")
print("Output:", OUTPUT_DIR / "dashcam_tracking")
