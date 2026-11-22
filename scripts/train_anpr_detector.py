
from pathlib import Path

import torch
from ultralytics import YOLO


DATASET = Path("data/npds_yolo/dataset.yaml")

EPOCHS = 50
IMAGE_SIZE = 416
BATCH_SIZE = 4
WORKERS = 2

if not DATASET.is_file():
    raise FileNotFoundError(f"Dataset configuration not found: {DATASET}")

if not torch.cuda.is_available():
    raise RuntimeError(
        "CUDA is unavailable. Check the PyTorch GPU installation."
    )

print("ANPR NUMBER-PLATE DETECTOR TRAINING")
print("=" * 50)
print("GPU:", torch.cuda.get_device_name(0))
print("VRAM:", round(
    torch.cuda.get_device_properties(0).total_memory / 1024**3, 2
), "GB")
print("Initialization: Random weights")
print("Architecture: YOLO11n")
print("Image size:", IMAGE_SIZE)
print("Batch size:", BATCH_SIZE)
print("Epochs:", EPOCHS)

# Load the architecture definition, NOT yolo11n.pt.
# This initializes the model without pretrained checkpoint weights.
model = YOLO("yolo11n.yaml")

results = model.train(
    data=str(DATASET.resolve()),
    epochs=EPOCHS,
    imgsz=IMAGE_SIZE,
    batch=BATCH_SIZE,
    device=0,
    workers=WORKERS,
    pretrained=False,
    amp=True,
    cache=False,
    patience=10,
    close_mosaic=10,
    project="runs/anpr",
    name="npds_yolo11n_scratch",
    exist_ok=False,
    save=True,
    save_period=5,
    plots=True,
    seed=42,
)

print("\nTRAINING FINISHED")
print("Best weights:", "runs/anpr/npds_yolo11n_scratch/weights/best.pt")
print("Last weights:", "runs/anpr/npds_yolo11n_scratch/weights/last.pt")
