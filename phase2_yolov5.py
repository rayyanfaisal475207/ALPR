import os
import torch
from ultralytics import YOLO

# --- Configuration ---
ROOT = 'd:/DL Project'
DATASET_YAML = os.path.join(ROOT, 'dataset/data.yaml')
RUNS_DIR = os.path.join(ROOT, 'runs/yolov5')
DEVICE = 0 if torch.cuda.is_available() else 'cpu'

def train_yolov5():
    """
    Trains YOLOv5n on the Pakistani License Plate dataset.
    This script uses the Ultralytics framework for consistency with Phase 2 YOLOv8.
    """
    print(f"Starting YOLOv5n Training...")
    print(f"Using device: {DEVICE}")
    print(f"Dataset YAML: {DATASET_YAML}")

    # Initialize YOLOv5n model (nano version for speed, similar to YOLOv8n)
    # The 'yolov5nu.pt' is the updated version of yolov5n
    model = YOLO('yolov5nu.pt') 

    # Training parameters (aligned with YOLOv8 implementation)
    results = model.train(
        data=DATASET_YAML,
        imgsz=640,
        epochs=100,
        patience=15,
        optimizer='SGD',
        lr0=0.01,
        lrf=0.01,
        cos_lr=True,
        batch=16,
        device=DEVICE,
        project=RUNS_DIR,
        name='train',
        exist_ok=True,
        augment=True,
        verbose=True
    )

    print("Training complete!")
    print(f"Best weights saved to: {os.path.join(RUNS_DIR, 'train/weights/best.pt')}")

if __name__ == "__main__":
    # Ensure dataset exists before starting
    if not os.path.exists(DATASET_YAML):
        print(f"Error: Dataset YAML not found at {DATASET_YAML}")
        print("Please check your dataset path in the Configuration section.")
    else:
        train_yolov5()
