import os
import torch
import cv2
import numpy as np
from torch.utils.data import Dataset, DataLoader
from torchvision.models.detection import ssd300_vgg16
from torchvision.models.detection.ssd import SSDHead

# --- Configuration ---
ROOT = 'd:/DL Project'
DATASET_DIR = os.path.join(ROOT, 'dataset')
CHECKPOINT_DIR = os.path.join(ROOT, 'checkpoints/ssd')
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

BATCH_SIZE = 8 
NUM_EPOCHS = 50
LEARNING_RATE = 0.001
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

class YOLODataset(Dataset):
    """
    Custom Dataset to load YOLO formatted data (images and .txt labels)
    for Torchvision Detection models.
    """
    def __init__(self, root_dir, split='train', size=(300, 300)):
        self.root_dir = root_dir
        self.img_dir = os.path.join(root_dir, split, 'images')
        self.lbl_dir = os.path.join(root_dir, split, 'labels')
        self.img_files = sorted([f for f in os.listdir(self.img_dir) if f.endswith(('.jpg', '.png'))])
        self.size = size

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_files[idx])
        lbl_path = os.path.join(self.lbl_dir, self.img_files[idx].rsplit('.', 1)[0] + '.txt')
        
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        orig_h, orig_w = img.shape[:2]
        
        # SSD300 requires 300x300 input
        img_resized = cv2.resize(img, self.size)
        
        boxes = []
        labels = []
        
        if os.path.exists(lbl_path):
            with open(lbl_path, 'r') as f:
                for line in f.readlines():
                    cls, x_c, y_c, w, h = map(float, line.split())
                    
                    # Convert to Absolute Pixel Coordinates (on 300x300 canvas)
                    x1 = (x_c - w/2) * self.size[0]
                    y1 = (y_c - h/2) * self.size[1]
                    x2 = (x_c + w/2) * self.size[0]
                    y2 = (y_c + h/2) * self.size[1]
                    
                    # Prevent zero-width or zero-height boxes
                    if (x2 - x1) > 0 and (y2 - y1) > 0:
                        boxes.append([x1, y1, x2, y2])
                        labels.append(int(cls) + 1)

        if len(boxes) == 0:
            # Handle background images if any (should not happen in this dataset)
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
        
        target = {}
        target['boxes'] = boxes
        target['labels'] = labels
        target['image_id'] = torch.tensor([idx])

        # Convert image to Tensor [0, 1]
        img_tensor = torch.as_tensor(img_resized / 255.0, dtype=torch.float32).permute(2, 0, 1)

        return img_tensor, target

def get_model(num_classes):
    # Load pre-trained SSD300 model
    model = ssd300_vgg16(pretrained=True)
    
    # Replace the head for our number of classes
    # SSD has multiple heads for different feature maps
    in_channels = [512, 1024, 512, 256, 256, 256] # VGG16 backbone channels
    num_anchors = [4, 6, 6, 6, 4, 4]
    model.head = SSDHead(in_channels, num_anchors, num_classes)
    
    return model

def train_ssd():
    print(f"Using device: {DEVICE}")
    
    # 1 label (license_plate) + 1 background = 2 classes
    num_classes = 2 
    
    dataset = YOLODataset(DATASET_DIR, split='train')
    data_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=lambda x: tuple(zip(*x)))

    model = get_model(num_classes)
    model.to(DEVICE)

    optimizer = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE, momentum=0.9, weight_decay=0.0005)

    print("Starting Training...")
    for epoch in range(NUM_EPOCHS):
        model.train()
        epoch_loss = 0
        for images, targets in data_loader:
            images = torch.stack(images).to(DEVICE)
            targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            epoch_loss += losses.item()

        print(f"Epoch {epoch+1}/{NUM_EPOCHS}, Loss: {epoch_loss/len(data_loader):.4f}")
        
        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, f'ssd_epoch_{epoch+1}.pth'))

    torch.save(model.state_dict(), os.path.join(CHECKPOINT_DIR, 'ssd_best.pth'))
    print(f"Training complete! Best model saved to: {CHECKPOINT_DIR}")

if __name__ == "__main__":
    if not os.path.exists(DATASET_DIR):
        print(f"Error: Dataset directory not found at {DATASET_DIR}")
    else:
        train_ssd()
