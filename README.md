# Edge AI Deployment Guide - Jetson Nano

Panduan lengkap untuk men-deploy 8 Edge AI projects ke Jetson Nano Developer Kit.

---

## Status Project (Updated: 2025-12-30)

| Status | Keterangan |
|--------|------------|
| Model Compression | **COMPLETED** - 66.9% reduction (456 MB -> 151 MB) |
| Inference Scripts | **READY** - 8 scripts untuk Jetson |
| TensorRT Conversion | **PENDING** - Dilakukan di Jetson |

---

## Daftar Project

| No | Project | Fungsi | Model | Status |
|----|---------|--------|-------|--------|
| 1 | Object Detection | Deteksi 80 kelas objek | YOLOv8n (INT8: 3.4MB) | Ready |
| 2 | Fitness | Pose estimation, hitung repetisi | MediaPipe Pose | Ready |
| 3 | Gesture | Pengenalan gestur tangan | MediaPipe Hands + Classifier (685KB) | Ready |
| 4 | Attendance | Face detection & recognition | InsightFace buffalo_s INT8 (40MB) | Ready |
| 5 | PPE | Deteksi safety equipment | YOLOv8n (INT8: 3.4MB) | Ready |
| 6 | Security | Person detection + tracking | YOLOv8n (INT8: 3.4MB) | Ready |
| 7 | Analytics | People counting, heatmap | YOLOv8n (INT8: 3.4MB) | Ready |
| 8 | ALPR | License plate recognition | YOLOv8n (INT8: 3.4MB) + EasyOCR | Ready |

---

## Model Compression Results

### Compressed Models Available

```
edge-ai-deployment/models/compressed/
├── fp16/                        (31 MB total)
│   ├── yolov8n_object_detection_fp16.onnx (6.2 MB)
│   ├── yolov8n_ppe_fp16.onnx (6.2 MB)
│   ├── yolov8n_security_fp16.onnx (6.2 MB)
│   ├── yolov8n_analytics_fp16.onnx (6.2 MB)
│   └── yolov8n_alpr_fp16.onnx (6.2 MB)
├── int8/                        (17 MB total) [RECOMMENDED]
│   ├── yolov8n_object_detection_int8.onnx (3.4 MB)
│   ├── yolov8n_ppe_int8.onnx (3.4 MB)
│   ├── yolov8n_security_int8.onnx (3.4 MB)
│   ├── yolov8n_analytics_int8.onnx (3.4 MB)
│   └── yolov8n_alpr_int8.onnx (3.4 MB)
└── insightface_int8/            (40 MB total) [RECOMMENDED]
    ├── det_500m_int8.onnx (0.7 MB)
    ├── w600k_mbf_int8.onnx (3.4 MB)
    ├── 2d106det_int8.onnx (1.4 MB)
    ├── genderage_int8.onnx (0.4 MB)
    └── 1k3d68_int8.onnx (35 MB)
```

### Size Comparison

| Component | Original | Compressed | Reduction |
|-----------|----------|------------|-----------|
| YOLOv8 (5 models) | 61 MB | 17 MB (INT8) | 72% |
| InsightFace | 326 MB | 40 MB (INT8) | 88% |
| EasyOCR | 94 MB | 94 MB (PyTorch) | 0% |
| Gesture Classifier | 0.7 MB | 0.7 MB | 0% |
| **Total** | **~482 MB** | **~152 MB** | **68%** |

---

## Struktur Direktori di Jetson (Updated)

```
/home/jetson/edge-ai/
├── models/
│   ├── yolov8/                     # INT8 Models (17 MB)
│   │   ├── yolov8n_object_detection_int8.onnx
│   │   ├── yolov8n_ppe_int8.onnx
│   │   ├── yolov8n_security_int8.onnx
│   │   ├── yolov8n_analytics_int8.onnx
│   │   └── yolov8n_alpr_int8.onnx
│   ├── insightface/                # Face Recognition INT8 (40 MB)
│   │   ├── det_500m_int8.onnx
│   │   ├── w600k_mbf_int8.onnx
│   │   ├── 2d106det_int8.onnx
│   │   ├── genderage_int8.onnx
│   │   └── 1k3d68_int8.onnx
│   ├── gesture/
│   │   └── gesture_classifier.pkl
│   └── ocr/                        # EasyOCR (94 MB)
│       ├── craft_mlt_25k.pth
│       └── english_g2.pth
├── scripts/
│   ├── inference_object_detection.py
│   ├── inference_fitness.py
│   ├── inference_gesture.py
│   ├── inference_attendance.py
│   ├── inference_ppe.py
│   ├── inference_security.py
│   ├── inference_analytics.py
│   └── inference_alpr.py
├── database/
│   └── embeddings.pkl (optional)
└── requirements.txt
```

---

## Langkah Transfer File

### 1. Buat direktori di Jetson

```bash
# Di Jetson Nano
mkdir -p /home/jetson/edge-ai/{models,scripts,database}
mkdir -p /home/jetson/edge-ai/models/{yolov8,insightface,gesture,ocr}
```

### 2. Transfer Compressed Models via SCP

```bash
# Dari PC (ganti JETSON_IP dengan IP Jetson Nano Anda)
JETSON_IP=192.168.x.x
JETSON_USER=jetson
PROJECT=~/self-project/edge-ai-deployment

# Transfer INT8 YOLOv8 Models (17 MB)
scp $PROJECT/models/compressed/int8/*.onnx \
    $JETSON_USER@$JETSON_IP:/home/jetson/edge-ai/models/yolov8/

# Transfer INT8 InsightFace Models (40 MB)
scp $PROJECT/models/compressed/insightface_int8/*.onnx \
    $JETSON_USER@$JETSON_IP:/home/jetson/edge-ai/models/insightface/

# Transfer Gesture Classifier (0.7 MB)
scp ~/self-project/edge-ai-gesture/models/weights/gesture_classifier.pkl \
    $JETSON_USER@$JETSON_IP:/home/jetson/edge-ai/models/gesture/

# Transfer EasyOCR Models (94 MB)
scp ~/.EasyOCR/model/*.pth \
    $JETSON_USER@$JETSON_IP:/home/jetson/edge-ai/models/ocr/

# Transfer Inference Scripts
scp $PROJECT/scripts/*.py \
    $JETSON_USER@$JETSON_IP:/home/jetson/edge-ai/scripts/
```

### 3. Transfer menggunakan USB Drive (Alternatif)

```bash
# Di PC - Copy ke USB drive
USB_MOUNT=/media/palideu/USB_DRIVE

# Buat struktur direktori
mkdir -p $USB_MOUNT/edge-ai/{models/{yolov8,insightface,gesture,ocr},scripts}

# Copy compressed models
cp ~/self-project/edge-ai-deployment/models/compressed/int8/*.onnx $USB_MOUNT/edge-ai/models/yolov8/
cp ~/self-project/edge-ai-deployment/models/compressed/insightface_int8/*.onnx $USB_MOUNT/edge-ai/models/insightface/
cp ~/self-project/edge-ai-gesture/models/weights/gesture_classifier.pkl $USB_MOUNT/edge-ai/models/gesture/
cp ~/.EasyOCR/model/*.pth $USB_MOUNT/edge-ai/models/ocr/

# Copy scripts
cp ~/self-project/edge-ai-deployment/scripts/*.py $USB_MOUNT/edge-ai/scripts/
```

---

## Setup di Jetson Nano

### 1. Install Dependencies

```bash
# Update system
sudo apt update && sudo apt upgrade -y

# Install Python packages
sudo apt install -y python3-pip python3-opencv

# Install ONNX Runtime (GPU)
pip3 install onnxruntime-gpu

# Install lainnya
pip3 install numpy opencv-python pillow pyyaml
```

### 2. Install MediaPipe (untuk Fitness & Gesture)

```bash
pip3 install mediapipe==0.10.9
```

### 3. Install InsightFace (untuk Attendance)

```bash
pip3 install insightface onnxruntime-gpu
```

### 4. Install EasyOCR (untuk ALPR)

```bash
pip3 install easyocr
```

### 5. Setup EasyOCR Model Path

```bash
mkdir -p ~/.EasyOCR/model
cp /home/jetson/edge-ai/models/ocr/*.pth ~/.EasyOCR/model/
```

---

## Convert ONNX to TensorRT (Recommended untuk performa maksimal)

```bash
# Di Jetson Nano
cd /home/jetson/edge-ai/models/yolov8

# Convert INT8 models to TensorRT FP16 engine
for model in *.onnx; do
    engine_name="${model%.onnx}.engine"
    /usr/src/tensorrt/bin/trtexec \
        --onnx=$model \
        --saveEngine=$engine_name \
        --fp16 \
        --workspace=1024
done
```

---

## Menjalankan Inference

### Object Detection
```bash
cd /home/jetson/edge-ai
python3 scripts/inference_object_detection.py \
    --model models/yolov8/yolov8n_object_detection_int8.onnx \
    --source 0
```

### Fitness Tracker
```bash
python3 scripts/inference_fitness.py \
    --source 0 \
    --exercise squat
```

### Gesture Recognition
```bash
python3 scripts/inference_gesture.py \
    --model models/gesture/gesture_classifier.pkl \
    --source 0
```

### Attendance System
```bash
# Register wajah baru
python3 scripts/inference_attendance.py \
    --source 0 \
    --register "Nama Karyawan"

# Mode recognition
python3 scripts/inference_attendance.py \
    --source 0
```

### PPE Detection
```bash
python3 scripts/inference_ppe.py \
    --model models/yolov8/yolov8n_ppe_int8.onnx \
    --source 0
```

### Security Monitoring
```bash
python3 scripts/inference_security.py \
    --model models/yolov8/yolov8n_security_int8.onnx \
    --source 0
```

### People Analytics
```bash
python3 scripts/inference_analytics.py \
    --model models/yolov8/yolov8n_analytics_int8.onnx \
    --source 0 \
    --heatmap
```

### ALPR (License Plate Recognition)
```bash
python3 scripts/inference_alpr.py \
    --model models/yolov8/yolov8n_alpr_int8.onnx \
    --source 0
```

---

## Keyboard Controls

| Key | Function |
|-----|----------|
| `q` | Quit aplikasi |
| `h` | Toggle heatmap (Analytics) |
| `a` | Mark attendance (Attendance) |
| `c` | Capture face for registration |
| `1,2,3` | Switch exercise (Fitness) |

---

## Optimisasi Performa di Jetson Nano

### 1. Set Jetson ke Mode High Performance
```bash
sudo nvpmodel -m 0
sudo jetson_clocks
```

### 2. Gunakan INT8 Models (Already provided)
INT8 models sudah disediakan dan memberikan performa terbaik di Jetson.

### 3. Convert ke TensorRT
```bash
# TensorRT memberikan speedup 2-4x dibanding ONNX Runtime
```

### 4. Batasi Frame Rate (jika perlu)
```python
# Tambahkan delay di loop
time.sleep(0.033)  # ~30 FPS
```

---

## Troubleshooting

### Error: CUDA out of memory
```bash
# Gunakan INT8 models yang lebih kecil
# Atau restart Jetson untuk clear memory
sudo reboot
```

### Error: Model not found
```bash
# Pastikan path model benar
ls -la /home/jetson/edge-ai/models/yolov8/
```

### Error: Camera not detected
```bash
# Check camera
ls /dev/video*

# Test camera
gst-launch-1.0 v4l2src device=/dev/video0 ! videoconvert ! autovideosink
```

### MediaPipe crash/segfault
```bash
pip3 install mediapipe==0.10.9
```

---

## Ringkasan File Transfer (Compressed)

| Source (PC) | Destination (Jetson) | Size |
|-------------|---------------------|------|
| models/compressed/int8/*.onnx | models/yolov8/ | 17 MB |
| models/compressed/insightface_int8/*.onnx | models/insightface/ | 40 MB |
| edge-ai-gesture/models/weights/gesture_classifier.pkl | models/gesture/ | 0.7 MB |
| ~/.EasyOCR/model/*.pth | models/ocr/ | 94 MB |
| edge-ai-deployment/scripts/*.py | scripts/ | 80 KB |

**Total: ~152 MB** (was ~460 MB, 67% reduction)

---

## Script Transfer Otomatis

```bash
#!/bin/bash
# transfer_to_jetson.sh

JETSON_IP=${1:-192.168.1.100}
JETSON_USER=${2:-jetson}
DEST=/home/jetson/edge-ai
PROJECT=~/self-project/edge-ai-deployment

echo "Transferring compressed models to $JETSON_USER@$JETSON_IP:$DEST"

# Create directories
ssh $JETSON_USER@$JETSON_IP "mkdir -p $DEST/{models/{yolov8,insightface,gesture,ocr},scripts,database}"

# Transfer compressed models
scp $PROJECT/models/compressed/int8/*.onnx $JETSON_USER@$JETSON_IP:$DEST/models/yolov8/
scp $PROJECT/models/compressed/insightface_int8/*.onnx $JETSON_USER@$JETSON_IP:$DEST/models/insightface/
scp ~/self-project/edge-ai-gesture/models/weights/gesture_classifier.pkl $JETSON_USER@$JETSON_IP:$DEST/models/gesture/
scp ~/.EasyOCR/model/*.pth $JETSON_USER@$JETSON_IP:$DEST/models/ocr/

# Transfer scripts
scp $PROJECT/scripts/*.py $JETSON_USER@$JETSON_IP:$DEST/scripts/

echo "Transfer complete! Total: ~152 MB"
```

---

## Requirements.txt untuk Jetson

```
# Core
numpy>=1.19.0
opencv-python>=4.5.0
pillow>=8.0.0
pyyaml>=5.4.0

# Inference
onnxruntime-gpu>=1.10.0

# MediaPipe (Fitness, Gesture)
mediapipe==0.10.9

# InsightFace (Attendance)
insightface>=0.7.0

# EasyOCR (ALPR)
easyocr>=1.7.0

# Utilities
scikit-learn>=1.0.0
scipy>=1.7.0
```

---

## Project Source Directories

| Project | Location | Model Status |
|---------|----------|--------------|
| Object Detection | edge-ai-object-detection/ | Trained (yolov8n_coco128.onnx) |
| Fitness | edge-ai-fitness/ | Uses MediaPipe (no custom model) |
| Gesture | edge-ai-gesture/ | Trained (gesture_classifier.pkl) |
| Attendance | edge-ai-attendance/ | Uses InsightFace buffalo_s |
| PPE | edge-ai-ppe/ | Trained (yolov8n_ppe.pt) |
| Security | edge-ai-security/ | Trained (yolov8n_person.pt) |
| Analytics | edge-ai-analytics/ | Trained (yolov8n_analytics.pt) |
| ALPR | edge-ai-alpr/ | Trained (yolov8n_plate.pt) |

---

Selamat! Semua project Edge AI siap di-deploy ke Jetson Nano dengan model terkompresi.
