import streamlit as st
import torch
import torch.nn as nn
import cv2
import numpy as np
from PIL import Image
import os
import tempfile
import time
from ultralytics import YOLO
from torchvision.models.detection import fasterrcnn_resnet50_fpn, ssd300_vgg16
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.ssd import SSDHead

# --- Page Configuration ---
st.set_page_config(
    page_title="Pakistani ALPR Dashboard",
    page_icon="🇵🇰",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom CSS for Premium Look ---
st.markdown("""
    <style>
    .main {
        background-color: #0e1117;
    }
    .stButton>button {
        width: 100%;
        border-radius: 5px;
        height: 3em;
        background-color: #00d4ff;
        color: black;
        font-weight: bold;
    }
    .stProgress > div > div > div > div {
        background-color: #00d4ff;
    }
    [data-testid="stSidebar"] {
        background-color: #161b22;
        border-right: 1px solid #30363d;
    }
    h1, h2, h3 {
        color: #f0f6fc;
    }
    .status-card {
        padding: 20px;
        border-radius: 10px;
        background-color: #1c2128;
        border: 1px solid #30363d;
        margin-bottom: 20px;
    }
    </style>
    """, unsafe_allow_html=True)

# --- Configuration & Paths ---
ROOT = '.'
MODELS_CONFIG = {
    "YOLOv8 (Best)": {"path": "yolov8/runs/detect/weights/best.pt", "type": "yolo"},
    "YOLOv5": {"path": "runs/yolov5/train/weights/best.pt", "type": "yolo"},
    "Faster R-CNN": {"path": "checkpoints/faster_rcnn/faster_rcnn_best.pth", "type": "torchvision_frcnn"},
    "SSD": {"path": "checkpoints/ssd/ssd_best.pth", "type": "torchvision_ssd"},
}
CRNN_PATH = "crnn/checkpoints/best_crnn.pth"
CHAR_MAPPING_PATH = "crnn/char_mapping.json"

# --- Model Definitions (CRNN) ---
class CRNN(nn.Module):
    def __init__(self, num_classes, hidden_size=256):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1,64,3,padding=1),  nn.BatchNorm2d(64),  nn.ReLU(True), nn.MaxPool2d(2,2),
            nn.Conv2d(64,128,3,padding=1),nn.BatchNorm2d(128), nn.ReLU(True), nn.MaxPool2d(2,2),
            nn.Conv2d(128,256,3,padding=1),nn.BatchNorm2d(256),nn.ReLU(True),
            nn.Conv2d(256,256,3,padding=1),nn.BatchNorm2d(256),nn.ReLU(True),
            nn.MaxPool2d((2,1),(2,1)),
            nn.Conv2d(256,512,3,padding=1),nn.BatchNorm2d(512),nn.ReLU(True),
            nn.Conv2d(512,512,3,padding=1),nn.BatchNorm2d(512),nn.ReLU(True),
            nn.MaxPool2d((2,1),(2,1)),
            nn.Conv2d(512,512,2,padding=0),nn.BatchNorm2d(512),nn.ReLU(True),
        )
        self.lstm1   = nn.LSTM(512, hidden_size, bidirectional=True, batch_first=True)
        self.lstm2   = nn.LSTM(hidden_size*2, hidden_size, bidirectional=True, batch_first=True)
        self.fc      = nn.Linear(hidden_size*2, num_classes)
        self.dropout = nn.Dropout(0.3)

    def forward(self, x):
        f = self.cnn(x)
        B,C,H,W = f.shape
        f = f.squeeze(2).permute(0,2,1)
        f = self.dropout(f)
        out,_ = self.lstm1(f)
        out = self.dropout(out)
        out,_ = self.lstm2(out)
        out = self.dropout(out)
        return self.fc(out).permute(1,0,2)

# --- Helper Functions ---
@st.cache_resource
def load_detection_model(model_name):
    cfg = MODELS_CONFIG[model_name]
    if not os.path.exists(cfg["path"]):
        return None
    
    if cfg["type"] == "yolo":
        return YOLO(cfg["path"])
    elif cfg["type"] == "torchvision_frcnn":
        model = fasterrcnn_resnet50_fpn(pretrained=False)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, 2)
        model.load_state_dict(torch.load(cfg["path"], map_location='cpu'))
        model.eval()
        return model
    elif cfg["type"] == "torchvision_ssd":
        model = ssd300_vgg16(pretrained=False)
        in_channels = [512, 1024, 512, 256, 256, 256]
        num_anchors = [4, 6, 6, 6, 4, 4]
        model.head = SSDHead(in_channels, num_anchors, 2)
        model.load_state_dict(torch.load(cfg["path"], map_location='cpu'))
        model.eval()
        return model
    return None

@st.cache_resource
def load_ocr_model():
    if not os.path.exists(CRNN_PATH):
        return None, None
    
    # Using a standard mapping if JSON is missing for demo purposes
    # In production, load from JSON
    idx_to_char = {1: '0', 2: '1', 3: '2', 4: '3', 5: '4', 6: '5', 7: '6', 8: '7', 9: '8', 10: '9', 
                   11: 'A', 12: 'B', 13: 'C', 14: 'D', 15: 'E', 16: 'F', 17: 'G', 18: 'H', 19: 'I', 
                   20: 'J', 21: 'K', 22: 'L', 23: 'M', 24: 'N', 25: 'O', 26: 'P', 27: 'Q', 28: 'R', 
                   29: 'S', 30: 'T', 31: 'U', 32: 'V', 33: 'W', 34: 'X', 35: 'Y', 36: 'Z', 37: '-'}
    
    ckpt = torch.load(CRNN_PATH, map_location='cpu')
    model = CRNN(num_classes=ckpt.get('num_classes', 38), hidden_size=ckpt.get('hidden_size', 256))
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()
    return model, idx_to_char

def preprocess_ocr(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 32))
    gray = gray.astype(np.float32) / 255.0
    gray = (gray - gray.mean()) / (gray.std() + 1e-6)
    return torch.FloatTensor(gray).unsqueeze(0).unsqueeze(0)

def decode_ocr(log_probs, idx_to_char):
    pred_indices = log_probs.argmax(dim=2).permute(1,0)
    decoded = []
    for seq in pred_indices:
        chars, prev = [], None
        for idx in seq.tolist():
            if idx != 0 and idx != prev:
                chars.append(idx_to_char.get(idx, ''))
            prev = idx
        decoded.append(''.join(chars))
    return decoded[0]

def run_inference(image, det_model, ocr_model, idx_to_char, conf_thresh, model_name):
    orig_h, orig_w = image.shape[:2]
    results_list = []
    
    # Detection
    if MODELS_CONFIG[model_name]["type"] == "yolo":
        preds = det_model(image, conf=conf_thresh, verbose=False)[0]
        boxes = preds.boxes.xyxy.cpu().numpy()
        confs = preds.boxes.conf.cpu().numpy()
    else:
        # Torchvision models
        img_tensor = torch.as_tensor(image / 255.0, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            preds = det_model(img_tensor)[0]
        boxes = preds['boxes'].cpu().numpy()
        confs = preds['scores'].cpu().numpy()
        mask = confs >= conf_thresh
        boxes, confs = boxes[mask], confs[mask]

    annotated_img = image.copy()
    for i, (box, conf) in enumerate(zip(boxes, confs)):
        x1, y1, x2, y2 = map(int, box)
        crop = image[y1:y2, x1:x2]
        
        plate_text = ""
        if ocr_model and crop.size > 0:
            # Handle split plate logic if aspect ratio is small
            h, w = crop.shape[:2]
            if w/h < 1.8:
                mid = h // 2
                t1 = decode_ocr(ocr_model(preprocess_ocr(crop[:mid, :])), idx_to_char)
                t2 = decode_ocr(ocr_model(preprocess_ocr(crop[mid:, :])), idx_to_char)
                plate_text = t1 + t2
            else:
                plate_text = decode_ocr(ocr_model(preprocess_ocr(crop)), idx_to_char)
        
        # Drawing
        cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{plate_text} ({conf:.2f})" if plate_text else f"Plate ({conf:.2f})"
        cv2.putText(annotated_img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        results_list.append({"box": [x1, y1, x2, y2], "conf": conf, "text": plate_text})
        
    return annotated_img, results_list

# --- Main App ---
def main():
    st.title("🇵🇰 Pakistani ALPR System")
    st.markdown("### End-to-End License Plate Detection & Recognition")
    
    # Sidebar
    st.sidebar.header("Configuration")
    selected_model = st.sidebar.selectbox("Detection Model", list(MODELS_CONFIG.keys()))
    conf_thresh = st.sidebar.slider("Confidence Threshold", 0.1, 1.0, 0.4)
    use_ocr = st.sidebar.toggle("Enable OCR (CRNN)", value=True)
    
    # Load Models
    with st.spinner("Loading models..."):
        det_model = load_detection_model(selected_model)
        ocr_model, idx_to_char = load_ocr_model() if use_ocr else (None, None)
    
    if det_model is None:
        st.error(f"Detection model weights not found for {selected_model}. Please train the model first.")
        return

    # File Uploader
    file_type = st.radio("Select Input Type", ["Image", "Video"])
    uploaded_file = st.file_uploader(f"Upload {file_type}", type=["jpg", "png", "jpeg", "mp4", "mov"])
    
    if uploaded_file is not None:
        if file_type == "Image":
            img = Image.open(uploaded_file)
            img_array = np.array(img)
            img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
            
            st.info("Processing image...")
            start_time = time.time()
            res_img, results = run_inference(img_bgr, det_model, ocr_model, idx_to_char, conf_thresh, selected_model)
            end_time = time.time()
            
            # Display Results
            col1, col2 = st.columns([2, 1])
            with col1:
                st.image(cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB), use_column_width=True, caption="Processed Image")
            with col2:
                st.markdown("#### Detections")
                if not results:
                    st.warning("No plates detected.")
                for res in results:
                    st.success(f"**Plate Found!**")
                    st.write(f"- Text: `{res['text'] if res['text'] else 'N/A'}`")
                    st.write(f"- Confidence: `{res['conf']:.2f}`")
                st.metric("Inference Time", f"{(end_time - start_time)*1000:.0f} ms")

        else:
            # Video Processing
            tfile = tempfile.NamedTemporaryFile(delete=False)
            tfile.write(uploaded_file.read())
            cap = cv2.VideoCapture(tfile.name)
            
            st.info("Processing video... (Showing preview below)")
            frame_window = st.image([])
            progress_bar = st.progress(0)
            
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            frame_idx = 0
            
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                # Only process every 3rd frame for speed in streamlit
                if frame_idx % 3 == 0:
                    res_frame, _ = run_inference(frame, det_model, ocr_model, idx_to_char, conf_thresh, selected_model)
                    frame_window.image(cv2.cvtColor(res_frame, cv2.COLOR_BGR2RGB), use_column_width=True)
                
                frame_idx += 1
                progress_bar.progress(frame_idx / total_frames)
                
            cap.release()
            st.success("Video processing complete!")

if __name__ == "__main__":
    main()
