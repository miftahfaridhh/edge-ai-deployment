# Edge AI Model Compression Plan

Panduan lengkap untuk mengompres dan mengoptimasi model Edge AI untuk deployment di Jetson Nano.

---

## ✅ EXECUTION COMPLETED - 2025-12-30

### Actual Results Achieved

| Metric | Before | After | Target |
|--------|--------|-------|--------|
| Total Model Size | 456 MB | 151 MB | ~150 MB ✅ |
| Size Reduction | - | **66.9%** | 67% ✅ |

### Compression Summary

| Component | Original | Optimized | Reduction | Method |
|-----------|----------|-----------|-----------|--------|
| YOLOv8 (5 models) | 36.8 MB | 16.7 MB | 54.6% | INT8 Dynamic |
| InsightFace | 325.5 MB | 40.3 MB | 87.6% | buffalo_s + INT8 |
| EasyOCR | 93.7 MB | 93.7 MB | 0% | Keep PyTorch (GPU) |
| **Total** | **456 MB** | **150.8 MB** | **66.9%** | - |

### Files Created

```
edge-ai-deployment/models/compressed/
├── fp16/
│   ├── yolov8n_alpr_fp16.onnx (6.2 MB)
│   ├── yolov8n_analytics_fp16.onnx (6.2 MB)
│   ├── yolov8n_object_detection_fp16.onnx (6.2 MB)
│   ├── yolov8n_ppe_fp16.onnx (6.2 MB)
│   └── yolov8n_security_fp16.onnx (6.2 MB)
├── int8/
│   ├── yolov8n_alpr_int8.onnx (3.4 MB)
│   ├── yolov8n_analytics_int8.onnx (3.4 MB)
│   ├── yolov8n_object_detection_int8.onnx (3.4 MB)
│   ├── yolov8n_ppe_int8.onnx (3.4 MB)
│   └── yolov8n_security_int8.onnx (3.4 MB)
├── insightface_int8/
│   ├── 1k3d68_int8.onnx (35 MB)
│   ├── 2d106det_int8.onnx (1.4 MB)
│   ├── det_500m_int8.onnx (0.7 MB)
│   ├── genderage_int8.onnx (0.4 MB)
│   └── w600k_mbf_int8.onnx (3.4 MB)
├── benchmark_results.json
└── compression_results.json
```

---

## Ringkasan Eksekutif (Original Target)

| Metric | Before | Target After |
|--------|--------|--------------|
| Total Model Size | ~460 MB | ~150 MB |
| Inference Time (Jetson) | ~100ms | ~30-50ms |
| Memory Usage | ~2 GB | ~800 MB |
| Accuracy Drop | - | < 3% |

---

## Fase 1: Quantization (Prioritas Tinggi)

### 1.1 FP16 Quantization (Half Precision)

**Target Models:** Semua YOLOv8 ONNX models

```bash
# Konversi ONNX FP32 → FP16
python -c "
import onnx
from onnxconverter_common import float16

model = onnx.load('model_fp32.onnx')
model_fp16 = float16.convert_float_to_float16(model)
onnx.save(model_fp16, 'model_fp16.onnx')
"
```

**Expected Results:**
| Model | FP32 Size | FP16 Size | Reduction |
|-------|-----------|-----------|-----------|
| yolov8n_coco128.onnx | 12.8 MB | 6.4 MB | 50% |
| yolov8n_ppe.onnx | 12.8 MB | 6.4 MB | 50% |
| yolov8n_person.onnx | 12.8 MB | 6.4 MB | 50% |
| yolov8n_analytics.onnx | 12.8 MB | 6.4 MB | 50% |
| yolov8n_plate.onnx | 12.8 MB | 6.4 MB | 50% |

### 1.2 INT8 Quantization (Aggressive)

**Target Models:** YOLOv8 models untuk maximum compression

```python
# scripts/quantize_int8.py
import onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

def quantize_model(input_path, output_path):
    quantize_dynamic(
        input_path,
        output_path,
        weight_type=QuantType.QUInt8
    )
    print(f"Quantized: {input_path} -> {output_path}")

# Usage
quantize_model('yolov8n_coco128.onnx', 'yolov8n_coco128_int8.onnx')
```

**Expected Results:**
| Model | FP32 Size | INT8 Size | Reduction | Accuracy Impact |
|-------|-----------|-----------|-----------|-----------------|
| yolov8n_*.onnx | 12.8 MB | 3.2 MB | 75% | -1-2% mAP |

### 1.3 Static INT8 Quantization (Best Accuracy)

Membutuhkan calibration dataset untuk hasil optimal.

```python
# scripts/quantize_static_int8.py
from onnxruntime.quantization import quantize_static, CalibrationDataReader
import numpy as np
import cv2
import os

class CalibrationDataset(CalibrationDataReader):
    def __init__(self, calibration_folder, input_size=(640, 640)):
        self.images = []
        self.input_size = input_size
        self.index = 0

        for img_file in os.listdir(calibration_folder)[:100]:
            img_path = os.path.join(calibration_folder, img_file)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, input_size)
                img = img.astype(np.float32) / 255.0
                img = img.transpose(2, 0, 1)[np.newaxis, ...]
                self.images.append(img)

    def get_next(self):
        if self.index >= len(self.images):
            return None
        data = {'images': self.images[self.index]}
        self.index += 1
        return data

    def rewind(self):
        self.index = 0

# Usage
calibration_data = CalibrationDataset('calibration_images/')
quantize_static(
    'model_fp32.onnx',
    'model_int8_static.onnx',
    calibration_data,
    quant_format=QuantFormat.QDQ,
    per_channel=True,
    reduce_range=True
)
```

---

## Fase 2: TensorRT Optimization (Jetson Nano)

### 2.1 ONNX to TensorRT Engine

```bash
# Di Jetson Nano
/usr/src/tensorrt/bin/trtexec \
    --onnx=model.onnx \
    --saveEngine=model.engine \
    --fp16 \
    --workspace=1024 \
    --verbose

# Untuk INT8 (membutuhkan calibration)
/usr/src/tensorrt/bin/trtexec \
    --onnx=model.onnx \
    --saveEngine=model_int8.engine \
    --int8 \
    --calib=calibration_cache.txt \
    --workspace=1024
```

### 2.2 TensorRT Python API

```python
# scripts/convert_tensorrt.py
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit

def build_engine(onnx_path, engine_path, fp16=True, int8=False):
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)

    config = builder.create_builder_config()
    config.max_workspace_size = 1 << 30  # 1GB

    if fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    if int8:
        config.set_flag(trt.BuilderFlag.INT8)

    with open(onnx_path, 'rb') as f:
        if not parser.parse(f.read()):
            for error in range(parser.num_errors):
                print(parser.get_error(error))
            return None

    engine = builder.build_engine(network, config)

    with open(engine_path, 'wb') as f:
        f.write(engine.serialize())

    return engine

# Convert all models
models = [
    ('yolov8n_coco128.onnx', 'yolov8n_coco128.engine'),
    ('yolov8n_ppe.onnx', 'yolov8n_ppe.engine'),
    ('yolov8n_person.onnx', 'yolov8n_person.engine'),
    ('yolov8n_analytics.onnx', 'yolov8n_analytics.engine'),
    ('yolov8n_plate.onnx', 'yolov8n_plate.engine'),
]

for onnx_path, engine_path in models:
    build_engine(onnx_path, engine_path, fp16=True)
```

### 2.3 Expected TensorRT Performance

| Model | ONNX (FP32) | TensorRT FP16 | TensorRT INT8 |
|-------|-------------|---------------|---------------|
| Size | 12.8 MB | 8-10 MB | 4-5 MB |
| Jetson Inference | ~100ms | ~40ms | ~25ms |
| Memory | ~500 MB | ~300 MB | ~200 MB |

---

## Fase 3: Model Architecture Optimization

### 3.1 Input Resolution Reduction

Kurangi resolusi input untuk inference lebih cepat.

```python
# Konfigurasi resolusi per use-case
RESOLUTION_CONFIG = {
    'object_detection': (640, 640),  # Default
    'ppe': (416, 416),               # Reduce for faster
    'security': (416, 416),          # Reduce for faster
    'analytics': (320, 320),         # Low res OK for counting
    'alpr': (640, 640),              # Keep high for OCR accuracy
}
```

**Trade-offs:**

| Resolution | Speed Gain | Accuracy Impact | Recommended For |
|------------|------------|-----------------|-----------------|
| 640x640 | Baseline | Baseline | ALPR, small objects |
| 416x416 | +40% | -2-3% mAP | PPE, Security |
| 320x320 | +70% | -5-7% mAP | Analytics (counting) |

### 3.2 Use Smaller YOLO Variants

```bash
# Train dengan model lebih kecil
# YOLOv8n (nano) → YOLOv8pico (custom)

# Export YOLOv8n dengan channel pruning
yolo export model=yolov8n.pt format=onnx simplify=True
```

### 3.3 Backbone Optimization

```python
# Custom lightweight backbone untuk Jetson
# Ganti CSPDarknet dengan MobileNetV3 atau ShuffleNetV2

from ultralytics import YOLO

# Load dan modify architecture
model = YOLO('yolov8n.yaml')
# Reduce channels
model.model.yaml['width_multiple'] = 0.25  # 25% channels
model.model.yaml['depth_multiple'] = 0.33  # 33% layers
```

---

## Fase 4: InsightFace Optimization (Attendance)

### 4.1 Use Smaller Models

```python
# Ganti buffalo_l dengan model lebih kecil
INSIGHTFACE_MODELS = {
    'buffalo_l': {'size': '~300MB', 'accuracy': 'highest'},
    'buffalo_s': {'size': '~90MB', 'accuracy': 'high'},      # Recommended
    'buffalo_sc': {'size': '~20MB', 'accuracy': 'medium'},   # Fastest
}

# Update code
from insightface.app import FaceAnalysis
app = FaceAnalysis(name='buffalo_s')  # Smaller model
app.prepare(ctx_id=0, det_size=(320, 320))  # Smaller input
```

### 4.2 Quantize InsightFace Models

```python
# Quantize recognition model
import onnx
from onnxruntime.quantization import quantize_dynamic

# Quantize w600k_r50.onnx (recognition model)
quantize_dynamic(
    'w600k_r50.onnx',
    'w600k_r50_int8.onnx',
    weight_type=QuantType.QUInt8
)
```

### 4.3 Expected Size Reduction

| Component | Original | Optimized | Method |
|-----------|----------|-----------|--------|
| det_10g.onnx | 16 MB | 4 MB | INT8 |
| w600k_r50.onnx | 250 MB | 65 MB | INT8 + FP16 |
| Total | 300 MB | 80 MB | Combined |

---

## Fase 5: EasyOCR Optimization (ALPR)

### 5.1 Use Lightweight OCR

```python
# Option 1: Use smaller EasyOCR model
import easyocr
reader = easyocr.Reader(
    ['en'],
    gpu=True,
    model_storage_directory='./models/ocr',
    download_enabled=False,
    recog_network='english_g2'  # Smaller model
)

# Option 2: Replace with PaddleOCR-Lite
# pip install paddlepaddle paddleocr
from paddleocr import PaddleOCR
ocr = PaddleOCR(
    use_angle_cls=False,
    lang='en',
    use_gpu=True,
    det_model_dir='./models/ocr/det_mv3',      # Mobile model
    rec_model_dir='./models/ocr/rec_mv3_lite'  # Lite model
)
```

### 5.2 Custom Lightweight OCR for License Plates

```python
# Train custom CRNN untuk Indonesian plates
# Vocabulary: A-Z, 0-9 (36 chars vs 95 chars English)

PLATE_VOCAB = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"

# Smaller model dengan reduced vocabulary
class LiteCRNN(nn.Module):
    def __init__(self, num_classes=37):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.rnn = nn.LSTM(64 * 8, 128, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(256, num_classes)
```

### 5.3 Expected OCR Optimization

| Model | Original | Optimized | Speedup |
|-------|----------|-----------|---------|
| CRAFT (detector) | 90 MB | 25 MB | 2x |
| CRNN (recognizer) | 50 MB | 15 MB | 3x |
| Total | 140 MB | 40 MB | 2.5x |

---

## Fase 6: MediaPipe Optimization (Fitness & Gesture)

### 6.1 Use Lite Models

```python
# MediaPipe sudah optimized, gunakan model_complexity rendah
import mediapipe as mp

# Pose (Fitness)
pose = mp.solutions.pose.Pose(
    static_image_mode=False,
    model_complexity=0,  # 0=Lite, 1=Full, 2=Heavy
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Hands (Gesture)
hands = mp.solutions.hands.Hands(
    static_image_mode=False,
    max_num_hands=1,  # Reduce from 2
    model_complexity=0,  # Lite model
    min_detection_confidence=0.7
)
```

### 6.2 Performance Comparison

| model_complexity | Speed (Jetson) | Accuracy | Memory |
|------------------|----------------|----------|--------|
| 0 (Lite) | ~30ms | Good | ~100MB |
| 1 (Full) | ~60ms | Better | ~200MB |
| 2 (Heavy) | ~100ms | Best | ~300MB |

---

## Fase 7: Pruning & Knowledge Distillation

### 7.1 Structured Pruning

```python
# scripts/prune_model.py
import torch
import torch.nn.utils.prune as prune
from ultralytics import YOLO

def prune_yolo(model_path, amount=0.3):
    model = YOLO(model_path)

    # Prune conv layers
    for name, module in model.model.named_modules():
        if isinstance(module, torch.nn.Conv2d):
            prune.l1_unstructured(module, name='weight', amount=amount)
            prune.remove(module, 'weight')

    # Export pruned model
    model.export(format='onnx')
    return model

# Prune 30% of weights
pruned_model = prune_yolo('yolov8n.pt', amount=0.3)
```

### 7.2 Knowledge Distillation

```python
# Train smaller model dengan teacher guidance
from ultralytics import YOLO

# Teacher: YOLOv8s (larger)
teacher = YOLO('yolov8s.pt')

# Student: YOLOv8n (smaller)
student = YOLO('yolov8n.yaml')

# Distillation training
student.train(
    data='dataset.yaml',
    epochs=100,
    distill=True,
    teacher=teacher,
    temperature=4.0,
    alpha=0.5  # Balance between hard and soft labels
)
```

---

## Fase 8: ROI Optimization

### 8.1 Dynamic ROI untuk Faster Processing

```python
# scripts/roi_optimizer.py
import cv2
import numpy as np

class ROIOptimizer:
    def __init__(self, frame_shape, grid_size=(3, 3)):
        self.h, self.w = frame_shape[:2]
        self.grid_size = grid_size
        self.activity_map = np.zeros(grid_size)
        self.decay = 0.95

    def update_activity(self, detections):
        """Update activity map based on detections"""
        for det in detections:
            x1, y1, x2, y2 = det['bbox']
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Map to grid
            gx = min(int(cx / self.w * self.grid_size[1]), self.grid_size[1] - 1)
            gy = min(int(cy / self.h * self.grid_size[0]), self.grid_size[0] - 1)

            self.activity_map[gy, gx] += 1

        # Decay old activity
        self.activity_map *= self.decay

    def get_priority_regions(self, threshold=0.5):
        """Get high-activity regions for priority processing"""
        priority = self.activity_map > (self.activity_map.max() * threshold)
        regions = []

        cell_h = self.h // self.grid_size[0]
        cell_w = self.w // self.grid_size[1]

        for gy in range(self.grid_size[0]):
            for gx in range(self.grid_size[1]):
                if priority[gy, gx]:
                    x1 = gx * cell_w
                    y1 = gy * cell_h
                    x2 = min((gx + 1) * cell_w, self.w)
                    y2 = min((gy + 1) * cell_h, self.h)
                    regions.append((x1, y1, x2, y2))

        return regions

    def crop_frame(self, frame, regions):
        """Crop frame to ROI regions"""
        if not regions:
            return frame, (0, 0)

        # Merge overlapping regions
        x1 = min(r[0] for r in regions)
        y1 = min(r[1] for r in regions)
        x2 = max(r[2] for r in regions)
        y2 = max(r[3] for r in regions)

        # Add padding
        pad = 50
        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(self.w, x2 + pad)
        y2 = min(self.h, y2 + pad)

        return frame[y1:y2, x1:x2], (x1, y1)
```

### 8.2 Skip Frame Strategy

```python
# Process every N frames, interpolate between
class FrameSkipper:
    def __init__(self, skip_frames=2):
        self.skip_frames = skip_frames
        self.frame_count = 0
        self.last_results = []

    def should_process(self):
        self.frame_count += 1
        return self.frame_count % (self.skip_frames + 1) == 0

    def get_interpolated_results(self, current_results=None):
        if current_results is not None:
            self.last_results = current_results
        return self.last_results
```

### 8.3 Multi-Scale Detection

```python
# Use different scales for different object sizes
class MultiScaleDetector:
    def __init__(self, model, scales=[640, 416, 320]):
        self.model = model
        self.scales = scales

    def detect(self, frame):
        all_results = []

        for scale in self.scales:
            # Resize
            resized = cv2.resize(frame, (scale, scale))

            # Detect
            results = self.model.detect(resized)

            # Scale back coordinates
            scale_factor = frame.shape[1] / scale
            for r in results:
                r['bbox'] = [int(x * scale_factor) for x in r['bbox']]

            all_results.extend(results)

        # NMS across scales
        return self.nms(all_results)
```

---

## Fase 9: Implementation Schedule

### Week 1: Quantization

| Day | Task | Models |
|-----|------|--------|
| 1-2 | FP16 conversion | All YOLOv8 |
| 3-4 | INT8 dynamic quantization | All YOLOv8 |
| 5 | Accuracy testing | All models |

### Week 2: TensorRT

| Day | Task | Models |
|-----|------|--------|
| 1-2 | TensorRT FP16 conversion | YOLOv8 |
| 3-4 | TensorRT INT8 + calibration | YOLOv8 |
| 5 | Benchmark on Jetson | All engines |

### Week 3: InsightFace & EasyOCR

| Day | Task | Target |
|-----|------|--------|
| 1-2 | Switch to buffalo_s | Attendance |
| 3-4 | Quantize face models | Attendance |
| 5 | Optimize EasyOCR | ALPR |

### Week 4: Testing & Fine-tuning

| Day | Task |
|-----|------|
| 1-2 | End-to-end testing |
| 3-4 | ROI optimization implementation |
| 5 | Final benchmarks & documentation |

---

## Fase 10: Compression Scripts

### 10.1 Master Compression Script

```bash
#!/bin/bash
# scripts/compress_all_models.sh

PROJECT_ROOT=~/self-project

echo "=== Edge AI Model Compression ==="

# 1. Quantize YOLOv8 models to FP16
echo "Converting to FP16..."
python3 scripts/quantize_fp16.py \
    --input $PROJECT_ROOT/edge-ai-object-detection/models/onnx/yolov8n_coco128.onnx \
    --output $PROJECT_ROOT/edge-ai-object-detection/models/onnx/yolov8n_coco128_fp16.onnx

python3 scripts/quantize_fp16.py \
    --input $PROJECT_ROOT/edge-ai-ppe/models/onnx/yolov8n_ppe.onnx \
    --output $PROJECT_ROOT/edge-ai-ppe/models/onnx/yolov8n_ppe_fp16.onnx

python3 scripts/quantize_fp16.py \
    --input $PROJECT_ROOT/edge-ai-security/models/onnx/yolov8n_person.onnx \
    --output $PROJECT_ROOT/edge-ai-security/models/onnx/yolov8n_person_fp16.onnx

python3 scripts/quantize_fp16.py \
    --input $PROJECT_ROOT/edge-ai-analytics/models/onnx/yolov8n_analytics.onnx \
    --output $PROJECT_ROOT/edge-ai-analytics/models/onnx/yolov8n_analytics_fp16.onnx

python3 scripts/quantize_fp16.py \
    --input $PROJECT_ROOT/edge-ai-alpr/models/onnx/yolov8n_plate.onnx \
    --output $PROJECT_ROOT/edge-ai-alpr/models/onnx/yolov8n_plate_fp16.onnx

echo "=== Compression Complete ==="
```

### 10.2 Benchmark Script

```python
# scripts/benchmark_models.py
import time
import numpy as np
import onnxruntime as ort

def benchmark_model(model_path, input_shape=(1, 3, 640, 640), iterations=100):
    session = ort.InferenceSession(model_path, providers=['CUDAExecutionProvider'])
    input_name = session.get_inputs()[0].name

    # Warmup
    dummy_input = np.random.randn(*input_shape).astype(np.float32)
    for _ in range(10):
        session.run(None, {input_name: dummy_input})

    # Benchmark
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        times.append(time.perf_counter() - start)

    return {
        'mean': np.mean(times) * 1000,
        'std': np.std(times) * 1000,
        'min': np.min(times) * 1000,
        'max': np.max(times) * 1000
    }

# Benchmark all models
models = [
    ('FP32', 'yolov8n_coco128.onnx'),
    ('FP16', 'yolov8n_coco128_fp16.onnx'),
    ('INT8', 'yolov8n_coco128_int8.onnx'),
]

print("Model Benchmark Results (ms)")
print("-" * 50)
for name, path in models:
    try:
        result = benchmark_model(path)
        print(f"{name}: {result['mean']:.2f} ± {result['std']:.2f} ms")
    except Exception as e:
        print(f"{name}: Error - {e}")
```

---

## Expected Final Results

### Model Size Comparison

| Model | Original | FP16 | INT8 | TensorRT |
|-------|----------|------|------|----------|
| Object Detection | 12.8 MB | 6.4 MB | 3.2 MB | 4-5 MB |
| PPE | 12.8 MB | 6.4 MB | 3.2 MB | 4-5 MB |
| Security | 12.8 MB | 6.4 MB | 3.2 MB | 4-5 MB |
| Analytics | 12.8 MB | 6.4 MB | 3.2 MB | 4-5 MB |
| ALPR | 12.8 MB | 6.4 MB | 3.2 MB | 4-5 MB |
| Attendance | 300 MB | 150 MB | 80 MB | 60 MB |
| OCR | 95 MB | 50 MB | 30 MB | 25 MB |
| **Total** | **~460 MB** | **~240 MB** | **~130 MB** | **~110 MB** |

### Inference Speed (Jetson Nano)

| Model | ONNX FP32 | TensorRT FP16 | TensorRT INT8 |
|-------|-----------|---------------|---------------|
| YOLOv8n | ~100 ms | ~40 ms | ~25 ms |
| InsightFace | ~150 ms | ~80 ms | ~50 ms |
| EasyOCR | ~200 ms | ~100 ms | ~70 ms |

### Memory Usage

| Configuration | RAM Usage | GPU Memory |
|---------------|-----------|------------|
| Original | ~2.5 GB | ~1.5 GB |
| Optimized | ~1.2 GB | ~600 MB |

---

## Next Steps

1. **Immediate**: Run FP16 quantization on all models
2. **Short-term**: Set up TensorRT on Jetson Nano
3. **Medium-term**: Implement INT8 with calibration
4. **Long-term**: Custom model training with distillation

---

## References

- [ONNX Quantization](https://onnxruntime.ai/docs/performance/quantization.html)
- [TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/)
- [YOLOv8 Export Options](https://docs.ultralytics.com/modes/export/)
- [InsightFace Models](https://github.com/deepinsight/insightface)
- [Jetson Nano Optimization](https://developer.nvidia.com/embedded/jetson-nano)
