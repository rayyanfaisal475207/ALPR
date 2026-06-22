import os
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# --- Configuration ---
ROOT = 'd:/DL Project'
DATASET_DIR = os.path.join(ROOT, 'dataset')
CHECKPOINT_DIR = os.path.join(ROOT, 'checkpoints/faster_rcnn')
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

BATCH_SIZE = 4 # Faster R-CNN is memory intensive
NUM_EPOCHS = 50
LEARNING_RATE = 0.005
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class YOLODataset(Dataset):
    """
    Custom Dataset to load YOLO formatted data (images and .txt labels)
    for Torchvision Detection models.
    """
    def __init__(self, root_dir, split='train', transforms=None):
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, split, 'images')
        self.lbl_dir = os.path.join(root_dir, split, 'labels')
        self.img_files = sorted([f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png'))])
        self.transforms = transforms

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_files[idx])
        lbl_path = os.path.join(self.lbl_dir, self.img_files[idx].rsplit('.', 1)[0] + '.txt')
        
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        height, width = img.shape[:2]

        boxes = []
        labels = []
        
        if os.path.exists(lbl_path):
            with open(lbl_path, 'r') as f:
                for line in f.readlines():
                    # YOLO format: class x_center y_center width height (normalized)
                    cls, x_c, y_c, w, h = map(float, line.split())
                    
                    # Convert to Absolute Pixel Coordinates (x_min, y_min, x_max, y_max)
                    x1 = (x_c - w/2) * width
                    y1 = (y_c - h/2) * height
                    x2 = (x_c + w/2) * width
                    y2 = (y_c + h/2) * height
                    
                    boxes.append([x1, y1, x2, y2])
                    labels.append(int(cls) + 1) # Torchvision expects background at 0

        boxes = torch.as_tensor(boxes, dtype=torch.float32)
        labels = torch.as_tensor(labels, dtype=torch.int64)
        
        target = {}
        target['boxes'] = boxes
        target['labels'] = labels
        target['image_id'] = torch.tensor([idx])

        # Convert image to Tensor [0, 1]
        img = torch.as_tensor(img / 255.0, dtype=torch.float32).permute(2, 0, 1)

        return img, target

def get_model(num_classes):
    # Load a pre-trained Faster R-CNN model
    model = fasterrcnn_resnet50_fpn(pretrained=True)
    
    # Replace the box predictor head for our number of classes
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    
    return model

def train_faster_rcnn():
    print(f"Using device: {DEVICE}")
    
    # 1 label (license_plate) + 1 background = 2 classes
    num_classes = 2 
    
    dataset = YOLODataset(DATASET_DIR, split='train')
    val_dataset = YOLODataset(DATASET_DIR, split='val')
    
    data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=lambda x: tuple(zip(*x)))

    model = get_model(num_classes)
    model.to(DEVICE)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=LEARNING_RATE, momentum=0.9, weight_decay=0.0005)

    print("Starting Training...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0
        for images, targets in data_loader:
            images = list(image.to(DEVICE) for image in images)
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()

        print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {epoch_loss/len(data_loader):.4f}")
        
        # Save checkpoint
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f'faster_rcnn_epoch_{epoch+1}.pth'))

    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, 'faster_rcnn_best.pth'))
    print(f"Training complete! Best model saved to: {CHECKPOINT_DIR}")

if __name__ == "__main__":
    if not os.path.exists(DATASET_DIR):
        print(f"Error: Dataset directory not found at {DATASET_DIR}")
    else:
        train_faster_rcnn()
