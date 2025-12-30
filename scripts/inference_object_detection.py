#!/usr/bin/env python3
"""
Edge AI Object Detection - Jetson Nano Inference
Uses YOLOv8 with TensorRT for optimized inference
"""

import cv2
import numpy as np
import time
import argparse
from pathlib import Path

# Try TensorRT first, fallback to ONNX
try:
    import tensorrt as trt
    import pycuda.driver as cuda
    import pycuda.autoinit
    USE_TENSORRT = True
except ImportError:
    USE_TENSORRT = False
    print("TensorRT not available, using ONNX Runtime")

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class ObjectDetector:
    def __init__(self, model_path, conf_threshold=0.5, iou_threshold=0.45):
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = (640, 640)

        # COCO class names
        self.class_names = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
            'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
            'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
            'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]

        self.model_path = model_path
        self._load_model()

    def _load_model(self):
        """Load ONNX model with ONNX Runtime"""
        if ort is None:
            raise ImportError("onnxruntime not installed")

        # Use CUDA if available on Jetson
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(self.model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        print(f"Model loaded: {self.model_path}")
        print(f"Providers: {self.session.get_providers()}")

    def preprocess(self, image):
        """Preprocess image for inference"""
        # Resize and pad
        h, w = image.shape[:2]
        scale = min(self.input_size[0] / h, self.input_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized = cv2.resize(image, (new_w, new_h))

        # Pad to input size
        pad_h = (self.input_size[0] - new_h) // 2
        pad_w = (self.input_size[1] - new_w) // 2

        padded = np.full((self.input_size[0], self.input_size[1], 3), 114, dtype=np.uint8)
        padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized

        # Normalize and transpose
        blob = padded.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]

        return blob, scale, pad_h, pad_w

    def postprocess(self, outputs, scale, pad_h, pad_w, orig_shape):
        """Post-process model outputs"""
        predictions = outputs[0]  # Shape: (1, 84, 8400)
        predictions = predictions[0].T  # Shape: (8400, 84)

        # Extract boxes and scores
        boxes = predictions[:, :4]  # x_center, y_center, width, height
        scores = predictions[:, 4:]  # 80 class scores

        # Get max scores and class ids
        max_scores = np.max(scores, axis=1)
        class_ids = np.argmax(scores, axis=1)

        # Filter by confidence
        mask = max_scores > self.conf_threshold
        boxes = boxes[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]

        if len(boxes) == 0:
            return []

        # Convert to x1, y1, x2, y2
        x_center, y_center, width, height = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = x_center - width / 2
        y1 = y_center - height / 2
        x2 = x_center + width / 2
        y2 = y_center + height / 2

        # Remove padding and scale
        x1 = (x1 - pad_w) / scale
        y1 = (y1 - pad_h) / scale
        x2 = (x2 - pad_w) / scale
        y2 = (y2 - pad_h) / scale

        # Clip to image bounds
        x1 = np.clip(x1, 0, orig_shape[1])
        y1 = np.clip(y1, 0, orig_shape[0])
        x2 = np.clip(x2, 0, orig_shape[1])
        y2 = np.clip(y2, 0, orig_shape[0])

        # NMS
        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        indices = cv2.dnn.NMSBoxes(
            boxes_xyxy.tolist(), max_scores.tolist(),
            self.conf_threshold, self.iou_threshold
        )

        results = []
        for i in indices:
            idx = i[0] if isinstance(i, (list, np.ndarray)) else i
            results.append({
                'bbox': [int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])],
                'score': float(max_scores[idx]),
                'class_id': int(class_ids[idx]),
                'class_name': self.class_names[class_ids[idx]]
            })

        return results

    def detect(self, image):
        """Run detection on image"""
        blob, scale, pad_h, pad_w = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: blob})
        results = self.postprocess(outputs, scale, pad_h, pad_w, image.shape)
        return results

    def draw_results(self, image, results):
        """Draw detection results on image"""
        for det in results:
            x1, y1, x2, y2 = det['bbox']
            label = f"{det['class_name']} {det['score']:.2f}"

            # Draw box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw label
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(image, (x1, y1 - 20), (x1 + w, y1), (0, 255, 0), -1)
            cv2.putText(image, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

        return image


def main():
    parser = argparse.ArgumentParser(description='Object Detection Inference')
    parser.add_argument('--model', type=str, default='models/onnx/yolov8n_coco128.onnx',
                        help='Path to ONNX model')
    parser.add_argument('--source', type=str, default='0',
                        help='Video source (0 for webcam, or video file path)')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--save', action='store_true', help='Save output video')
    args = parser.parse_args()

    # Initialize detector
    detector = ObjectDetector(args.model, conf_threshold=args.conf)

    # Open video source
    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source {args.source}")
        return

    # Video writer
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter('output_detection.mp4', fourcc, fps, (w, h))

    print("Starting detection... Press 'q' to quit")

    fps_counter = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        # Detect objects
        results = detector.detect(frame)

        # Draw results
        frame = detector.draw_results(frame, results)

        # Calculate FPS
        fps = 1.0 / (time.time() - start_time)
        fps_counter.append(fps)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        avg_fps = sum(fps_counter) / len(fps_counter)

        # Draw FPS
        cv2.putText(frame, f'FPS: {avg_fps:.1f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(frame, f'Objects: {len(results)}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        # Save frame
        if writer:
            writer.write(frame)

        # Display
        cv2.imshow('Object Detection', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print(f"Average FPS: {avg_fps:.1f}")


if __name__ == '__main__':
    main()
