
from ultralytics import YOLO
import torch
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

VIDEO_PATH = BASE_DIR / "test_videos" / "traffic.mp4"
OUTPUT_DIR = BASE_DIR / "output"

device = 0 if torch.cuda.is_available() else "cpu"

model = YOLO("yolo11n.pt")

results = model.track(
    source=str(VIDEO_PATH),
    tracker="bytetrack.yaml",
    classes=[2, 3, 5, 7],
    conf=0.4,
    device=device,
    show=True,
    save=True,
    project=str(OUTPUT_DIR),
    name="vehicle_tracking"
)

print("Tracking completed!")
print("Output saved at:", OUTPUT_DIR / "vehicle_tracking")
