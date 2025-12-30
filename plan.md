# Edge AI Project - Next Steps Plan

**Created:** 2025-12-30
**Last Updated:** 2025-12-30

---

## Current Status Summary

| Phase | Status | Progress |
|-------|--------|----------|
| Model Training | COMPLETED | 8/8 projects |
| ONNX Export | COMPLETED | 5/5 YOLOv8 models |
| Model Compression | COMPLETED | 66.9% size reduction |
| Inference Scripts | COMPLETED | 8 scripts ready |
| Jetson Deployment | PENDING | Ready to transfer |

### Compression Results
- **Original Size:** 456 MB
- **Compressed Size:** 151 MB
- **Reduction:** 66.9%

---

## Phase 1: Jetson Nano Deployment (NEXT)

### 1.1 Hardware Setup
- [ ] Flash Jetson Nano with JetPack 4.6.6
- [ ] Connect USB webcam (verify `/dev/video0`)
- [ ] Setup network connection (SSH access)
- [ ] Set power mode to MAXN: `sudo nvpmodel -m 0 && sudo jetson_clocks`

### 1.2 Transfer Files to Jetson
```bash
# From PC - run transfer script
cd ~/self-project/edge-ai-deployment
./scripts/transfer_to_jetson.sh 192.168.x.x jetson
```

**Files to transfer (~152 MB):**
| File | Size | Destination |
|------|------|-------------|
| INT8 YOLOv8 models (5) | 17 MB | models/yolov8/ |
| InsightFace INT8 (5) | 40 MB | models/insightface/ |
| gesture_classifier.pkl | 0.7 MB | models/gesture/ |
| EasyOCR models (2) | 94 MB | ~/.EasyOCR/model/ |
| Inference scripts (8) | 80 KB | scripts/ |

### 1.3 Install Dependencies on Jetson
```bash
sudo apt update && sudo apt install -y python3-pip python3-opencv
pip3 install onnxruntime-gpu numpy opencv-python pillow pyyaml
pip3 install mediapipe==0.10.9
pip3 install insightface
pip3 install easyocr
```

---

## Phase 2: TensorRT Conversion (ON JETSON)

### 2.1 Convert YOLOv8 Models to TensorRT
```bash
cd /home/jetson/edge-ai/models/yolov8

for model in *.onnx; do
    /usr/src/tensorrt/bin/trtexec \
        --onnx=$model \
        --saveEngine=${model%.onnx}.engine \
        --fp16 \
        --workspace=1024
done
```

### 2.2 Convert InsightFace Models (Optional)
```bash
cd /home/jetson/edge-ai/models/insightface

for model in *.onnx; do
    /usr/src/tensorrt/bin/trtexec \
        --onnx=$model \
        --saveEngine=${model%.onnx}.engine \
        --fp16 \
        --workspace=512
done
```

### 2.3 Expected TensorRT Performance
| Model | ONNX INT8 | TensorRT FP16 | Speedup |
|-------|-----------|---------------|---------|
| YOLOv8n | ~50ms | ~25ms | 2x |
| InsightFace | ~100ms | ~50ms | 2x |

---

## Phase 3: Testing & Validation

### 3.1 Test Each Application
```bash
# 1. Object Detection
python3 scripts/inference_object_detection.py --model models/yolov8/yolov8n_object_detection_int8.onnx --source 0

# 2. Fitness (MediaPipe)
python3 scripts/inference_fitness.py --source 0 --exercise squat

# 3. Gesture Recognition
python3 scripts/inference_gesture.py --model models/gesture/gesture_classifier.pkl --source 0

# 4. Attendance (Face Recognition)
python3 scripts/inference_attendance.py --source 0

# 5. PPE Detection
python3 scripts/inference_ppe.py --model models/yolov8/yolov8n_ppe_int8.onnx --source 0

# 6. Security Monitoring
python3 scripts/inference_security.py --model models/yolov8/yolov8n_security_int8.onnx --source 0

# 7. Analytics (People Counting)
python3 scripts/inference_analytics.py --model models/yolov8/yolov8n_analytics_int8.onnx --source 0

# 8. ALPR (License Plates)
python3 scripts/inference_alpr.py --model models/yolov8/yolov8n_alpr_int8.onnx --source 0
```

### 3.2 Validation Checklist
- [ ] Object Detection: Verify 80 class detection
- [ ] Fitness: Test push-up, squat, plank counting
- [ ] Gesture: Test 9 gesture classes
- [ ] Attendance: Register face, verify recognition
- [ ] PPE: Test hardhat, vest detection
- [ ] Security: Test motion, intrusion detection
- [ ] Analytics: Test line crossing counter
- [ ] ALPR: Test plate detection + OCR

### 3.3 Performance Benchmarks
Target on Jetson Nano with TensorRT FP16:

| Application | Target FPS | Target Latency |
|-------------|------------|----------------|
| Object Detection | 20-25 | <50ms |
| Fitness | 15-20 | <60ms |
| Gesture | 20-25 | <50ms |
| Attendance | 10-15 | <100ms |
| PPE | 20-25 | <50ms |
| Security | 20-25 | <50ms |
| Analytics | 20-25 | <50ms |
| ALPR | 10-15 | <100ms |

---

## Phase 4: Accuracy Testing (OPTIONAL)

### 4.1 Test INT8 Accuracy vs FP32
```bash
# Create test dataset
# Run inference on both models
# Compare mAP scores
```

### 4.2 Expected Accuracy Impact
| Model Type | Size | mAP Impact |
|------------|------|------------|
| FP32 (Original) | 12.3 MB | Baseline |
| FP16 | 6.2 MB | < 0.5% drop |
| INT8 | 3.4 MB | 1-2% drop |

If accuracy drop > 3%, consider:
1. Static INT8 quantization with calibration data
2. Use FP16 instead of INT8
3. Fine-tune with quantization-aware training

---

## Phase 5: Production Deployment (FUTURE)

### 5.1 Docker Deployment
```bash
# Build Jetson Docker image
docker build -f docker/Dockerfile.jetson -t edge-ai:jetson .

# Run container
docker run --runtime nvidia -it --rm \
    -v /dev/video0:/dev/video0 \
    -p 8000:8000 \
    edge-ai:jetson
```

### 5.2 System Service
```bash
# Create systemd service for auto-start
sudo systemctl enable edge-ai.service
sudo systemctl start edge-ai.service
```

### 5.3 Remote Monitoring
- Setup RTSP streaming for remote viewing
- Configure logging and alerts
- Dashboard for multiple cameras

---

## Phase 6: Advanced Optimizations (FUTURE)

### 6.1 Static INT8 Quantization
- Collect calibration images (100+ per application)
- Run static quantization for better accuracy
- Expected: Better accuracy than dynamic INT8

### 6.2 Custom TensorRT Plugins
- Optimize post-processing (NMS)
- Batch processing for multiple cameras

### 6.3 Model Pruning
- Remove unnecessary weights (30% pruning)
- Retrain to recover accuracy

### 6.4 Knowledge Distillation
- Train smaller student model from larger teacher
- Potential 50% additional speedup

---

## Quick Reference

### Immediate Next Steps
1. **Setup Jetson Nano** with JetPack 4.6.6
2. **Transfer files** using transfer_to_jetson.sh
3. **Install dependencies** on Jetson
4. **Convert to TensorRT** for optimal performance
5. **Test all 8 applications** with webcam

### Key Commands
```bash
# Check Jetson power mode
sudo nvpmodel -q

# Enable max performance
sudo nvpmodel -m 0 && sudo jetson_clocks

# Check GPU usage
tegrastats

# Check camera
ls /dev/video*
```

### Troubleshooting
| Issue | Solution |
|-------|----------|
| Low FPS | Enable MAXN mode, use TensorRT |
| Out of memory | Restart Jetson, use INT8 models |
| Camera not found | Check /dev/video*, use CSI camera |
| Model errors | Verify ONNX model compatibility |

---

## Files Location Summary

```
PC (~/self-project/edge-ai-deployment/)
├── models/compressed/
│   ├── int8/ (17 MB) - YOLOv8 INT8 models
│   ├── fp16/ (31 MB) - YOLOv8 FP16 models
│   └── insightface_int8/ (40 MB) - Face models
├── scripts/
│   ├── inference_*.py (8 files)
│   └── compression/
└── README.md, compression_plan.md, plan.md

Jetson (/home/jetson/edge-ai/)
├── models/
│   ├── yolov8/ - YOLOv8 INT8 + TensorRT engines
│   ├── insightface/ - Face recognition models
│   ├── gesture/ - Gesture classifier
│   └── ocr/ - EasyOCR models
├── scripts/ - Inference scripts
└── database/ - Face embeddings
```

---

**Status:** Ready for Jetson Nano deployment
**Total Transfer Size:** ~152 MB
**Estimated Setup Time:** 1-2 hours
