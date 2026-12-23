
from ultralytics import YOLO
import torch

# Check GPU
device = 0 if torch.cuda.is_available() else "cpu"

print("Using device:", device)

# Load pretrained YOLO11 Nano
model = YOLO("yolo11n.pt")

# Run detection
results = model.predict(
    source="https://ultralytics.com/images/bus.jpg",
    device=device,
    conf=0.4,
    save=True,
    show=True
)

print("YOLO11 detection completed!")
