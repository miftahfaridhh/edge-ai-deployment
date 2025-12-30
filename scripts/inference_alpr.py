#!/usr/bin/env python3
"""
Edge AI ALPR - Jetson Nano Inference
License Plate Detection and Recognition
"""

import cv2
import numpy as np
import time
import argparse
from datetime import datetime
import json
import os

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import easyocr
    EASYOCR_AVAILABLE = True
except ImportError:
    EASYOCR_AVAILABLE = False
    print("Warning: EasyOCR not available")


class ALPRSystem:
    def __init__(self, detector_path, conf_threshold=0.5):
        self.conf_threshold = conf_threshold
        self.input_size = (640, 640)

        # Plate log
        self.plate_log = []
        self.seen_plates = {}

        self._load_detector(detector_path)
        self._load_ocr()

    def _load_detector(self, model_path):
        """Load plate detector"""
        if ort is None:
            raise ImportError("onnxruntime not installed")

        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.detector = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.detector.get_inputs()[0].name
        print(f"Detector loaded: {model_path}")

    def _load_ocr(self):
        """Load OCR reader"""
        if EASYOCR_AVAILABLE:
            self.ocr = easyocr.Reader(['en'], gpu=True, verbose=False)
            print("EasyOCR loaded")
        else:
            self.ocr = None
            print("OCR not available - detection only mode")

    def preprocess(self, image):
        h, w = image.shape[:2]
        scale = min(self.input_size[0] / h, self.input_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized = cv2.resize(image, (new_w, new_h))
        pad_h = (self.input_size[0] - new_h) // 2
        pad_w = (self.input_size[1] - new_w) // 2

        padded = np.full((self.input_size[0], self.input_size[1], 3), 114, dtype=np.uint8)
        padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized

        blob = padded.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]

        return blob, scale, pad_h, pad_w

    def detect_plates(self, image):
        """Detect license plates"""
        blob, scale, pad_h, pad_w = self.preprocess(image)
        outputs = self.detector.run(None, {self.input_name: blob})

        predictions = outputs[0][0].T
        boxes = predictions[:, :4]
        scores = predictions[:, 4:]

        # Get max scores (assuming single class or use all)
        max_scores = np.max(scores, axis=1)
        mask = max_scores > self.conf_threshold

        boxes = boxes[mask]
        max_scores = max_scores[mask]

        if len(boxes) == 0:
            return []

        h, w = image.shape[:2]
        x_center, y_center, width, height = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = (x_center - width / 2 - pad_w) / scale
        y1 = (y_center - height / 2 - pad_h) / scale
        x2 = (x_center + width / 2 - pad_w) / scale
        y2 = (y_center + height / 2 - pad_h) / scale

        x1 = np.clip(x1, 0, w).astype(int)
        y1 = np.clip(y1, 0, h).astype(int)
        x2 = np.clip(x2, 0, w).astype(int)
        y2 = np.clip(y2, 0, h).astype(int)

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        indices = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), max_scores.tolist(), self.conf_threshold, 0.45)

        results = []
        for i in indices:
            idx = i[0] if isinstance(i, (list, np.ndarray)) else i
            results.append({
                'bbox': [int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])],
                'score': float(max_scores[idx])
            })

        return results

    def read_plate(self, image, bbox):
        """Read plate text using OCR"""
        if self.ocr is None:
            return None, 0.0

        x1, y1, x2, y2 = bbox
        plate_img = image[y1:y2, x1:x2]

        if plate_img.size == 0:
            return None, 0.0

        # Preprocess plate image
        plate_img = cv2.resize(plate_img, (200, 60))
        gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
        gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

        # OCR
        results = self.ocr.readtext(gray, detail=1, paragraph=False)

        if not results:
            # Try on original color image
            results = self.ocr.readtext(plate_img, detail=1, paragraph=False)

        if results:
            # Combine all text
            texts = []
            total_conf = 0
            for (bbox_ocr, text, conf) in results:
                # Filter out noise
                clean_text = ''.join(c for c in text.upper() if c.isalnum())
                if len(clean_text) >= 2:
                    texts.append(clean_text)
                    total_conf += conf

            if texts:
                plate_text = ' '.join(texts)
                avg_conf = total_conf / len(texts)
                return plate_text, avg_conf

        return None, 0.0

    def process_frame(self, frame):
        """Process frame for plate detection and recognition"""
        detections = self.detect_plates(frame)

        results = []
        for det in detections:
            plate_text, ocr_conf = self.read_plate(frame, det['bbox'])

            result = {
                'bbox': det['bbox'],
                'det_score': det['score'],
                'plate_text': plate_text,
                'ocr_conf': ocr_conf
            }
            results.append(result)

            # Log new plates
            if plate_text and ocr_conf > 0.5:
                if plate_text not in self.seen_plates or \
                   time.time() - self.seen_plates.get(plate_text, 0) > 60:
                    self.seen_plates[plate_text] = time.time()
                    self.plate_log.append({
                        'timestamp': datetime.now().isoformat(),
                        'plate': plate_text,
                        'confidence': ocr_conf
                    })

        return results

    def draw_results(self, frame, results):
        """Draw detection results"""
        for det in results:
            x1, y1, x2, y2 = det['bbox']

            # Color based on OCR success
            color = (0, 255, 0) if det['plate_text'] else (0, 165, 255)

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw plate text
            if det['plate_text']:
                label = f"{det['plate_text']} ({det['ocr_conf']:.2f})"
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                cv2.rectangle(frame, (x1, y1 - 30), (x1 + w, y1), color, -1)
                cv2.putText(frame, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
            else:
                cv2.putText(frame, "Detecting...", (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Draw log panel
        h = frame.shape[0]
        cv2.rectangle(frame, (10, h - 150), (350, h - 10), (0, 0, 0), -1)
        cv2.putText(frame, "Recent Plates:", (20, h - 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        for i, log in enumerate(self.plate_log[-4:]):
            y_pos = h - 100 + i * 25
            text = f"{log['plate']} ({log['timestamp'][-8:]})"
            cv2.putText(frame, text, (20, y_pos),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        return frame

    def save_log(self, path='plate_log.json'):
        """Save plate log"""
        with open(path, 'w') as f:
            json.dump(self.plate_log, f, indent=2)
        print(f"Plate log saved to {path}")


def main():
    parser = argparse.ArgumentParser(description='License Plate Recognition')
    parser.add_argument('--model', type=str, default='models/onnx/yolov8n_plate.onnx',
                        help='Path to plate detector model')
    parser.add_argument('--source', type=str, default='0', help='Video source')
    parser.add_argument('--conf', type=float, default=0.3, help='Detection confidence')
    parser.add_argument('--save', action='store_true', help='Save output video')
    args = parser.parse_args()

    alpr = ALPRSystem(args.model, conf_threshold=args.conf)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source {args.source}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        writer = cv2.VideoWriter('output_alpr.mp4', fourcc, fps, (w, h))

    print("Starting ALPR system... Press 'q' to quit")

    fps_counter = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        results = alpr.process_frame(frame)
        frame = alpr.draw_results(frame, results)

        fps = 1.0 / (time.time() - start_time)
        fps_counter.append(fps)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        avg_fps = sum(fps_counter) / len(fps_counter)

        cv2.putText(frame, f'FPS: {avg_fps:.1f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'Plates: {len(results)}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if writer:
            writer.write(frame)

        cv2.imshow('ALPR System', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Save log
    alpr.save_log()

    print(f"\nTotal plates detected: {len(alpr.plate_log)}")
    for log in alpr.plate_log:
        print(f"  {log['timestamp']}: {log['plate']}")


if __name__ == '__main__':
    main()
