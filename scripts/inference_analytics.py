#!/usr/bin/env python3
"""
Edge AI Analytics - Jetson Nano Inference
Person counting, heatmap generation, and traffic analytics
"""

import cv2
import numpy as np
import time
import argparse
from collections import defaultdict
from datetime import datetime
import json
import os

try:
    import onnxruntime as ort
except ImportError:
    ort = None


class AnalyticsSystem:
    def __init__(self, model_path, conf_threshold=0.5):
        self.conf_threshold = conf_threshold
        self.input_size = (640, 640)

        # Analytics data
        self.heatmap = None
        self.count_history = []
        self.line_counters = {}
        self.track_history = defaultdict(list)

        # Tracking
        self.next_id = 0
        self.objects = {}
        self.disappeared = defaultdict(int)

        self._load_model(model_path)

    def _load_model(self, model_path):
        if ort is None:
            raise ImportError("onnxruntime not installed")

        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        self.session = ort.InferenceSession(model_path, providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        print(f"Model loaded: {model_path}")

    def init_heatmap(self, shape):
        """Initialize heatmap"""
        self.heatmap = np.zeros((shape[0], shape[1]), dtype=np.float32)

    def add_counting_line(self, name, p1, p2):
        """Add a counting line"""
        self.line_counters[name] = {
            'p1': p1,
            'p2': p2,
            'count_in': 0,
            'count_out': 0,
            'crossed': set()
        }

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

    def detect(self, image):
        """Detect persons"""
        blob, scale, pad_h, pad_w = self.preprocess(image)
        outputs = self.session.run(None, {self.input_name: blob})

        predictions = outputs[0][0].T
        boxes = predictions[:, :4]
        scores = predictions[:, 4:]

        person_scores = scores[:, 0]
        mask = person_scores > self.conf_threshold

        boxes = boxes[mask]
        person_scores = person_scores[mask]

        if len(boxes) == 0:
            return []

        h, w = image.shape[:2]
        x_center, y_center, width, height = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
        x1 = (x_center - width / 2 - pad_w) / scale
        y1 = (y_center - height / 2 - pad_h) / scale
        x2 = (x_center + width / 2 - pad_w) / scale
        y2 = (y_center + height / 2 - pad_h) / scale

        x1 = np.clip(x1, 0, w)
        y1 = np.clip(y1, 0, h)
        x2 = np.clip(x2, 0, w)
        y2 = np.clip(y2, 0, h)

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)
        indices = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), person_scores.tolist(), self.conf_threshold, 0.45)

        results = []
        for i in indices:
            idx = i[0] if isinstance(i, (list, np.ndarray)) else i
            cx = int((x1[idx] + x2[idx]) / 2)
            cy = int((y1[idx] + y2[idx]) / 2)
            results.append({
                'bbox': [int(x1[idx]), int(y1[idx]), int(x2[idx]), int(y2[idx])],
                'centroid': (cx, cy)
            })

        return results

    def update_tracking(self, detections):
        """Simple centroid tracking"""
        centroids = [d['centroid'] for d in detections]

        if len(centroids) == 0:
            for oid in list(self.disappeared.keys()):
                self.disappeared[oid] += 1
                if self.disappeared[oid] > 30:
                    del self.objects[oid]
                    del self.disappeared[oid]
            return

        if len(self.objects) == 0:
            for c in centroids:
                self.objects[self.next_id] = c
                self.next_id += 1
        else:
            object_ids = list(self.objects.keys())
            object_centroids = list(self.objects.values())

            D = np.zeros((len(object_centroids), len(centroids)))
            for i, oc in enumerate(object_centroids):
                for j, c in enumerate(centroids):
                    D[i, j] = np.linalg.norm(np.array(oc) - np.array(c))

            rows = D.min(axis=1).argsort()
            cols = D.argmin(axis=1)[rows]

            used_rows, used_cols = set(), set()

            for row, col in zip(rows, cols):
                if row in used_rows or col in used_cols or D[row, col] > 100:
                    continue

                oid = object_ids[row]
                old_pos = self.objects[oid]
                new_pos = centroids[col]

                # Check line crossing
                self.check_line_crossing(oid, old_pos, new_pos)

                self.objects[oid] = new_pos
                self.track_history[oid].append(new_pos)
                if len(self.track_history[oid]) > 50:
                    self.track_history[oid].pop(0)

                self.disappeared[oid] = 0
                used_rows.add(row)
                used_cols.add(col)

            for row in set(range(len(object_centroids))) - used_rows:
                oid = object_ids[row]
                self.disappeared[oid] += 1
                if self.disappeared[oid] > 30:
                    del self.objects[oid]
                    del self.disappeared[oid]
                    if oid in self.track_history:
                        del self.track_history[oid]

            for col in set(range(len(centroids))) - used_cols:
                self.objects[self.next_id] = centroids[col]
                self.next_id += 1

    def check_line_crossing(self, oid, old_pos, new_pos):
        """Check if object crossed counting line"""
        for name, line in self.line_counters.items():
            p1, p2 = line['p1'], line['p2']

            # Line equation
            def sign(p):
                return (p2[0] - p1[0]) * (p[1] - p1[1]) - (p2[1] - p1[1]) * (p[0] - p1[0])

            old_sign = sign(old_pos)
            new_sign = sign(new_pos)

            if old_sign * new_sign < 0 and oid not in line['crossed']:
                line['crossed'].add(oid)
                if new_sign > 0:
                    line['count_in'] += 1
                else:
                    line['count_out'] += 1

    def update_heatmap(self, detections):
        """Update heatmap with detection positions"""
        if self.heatmap is None:
            return

        for det in detections:
            cx, cy = det['centroid']
            cv2.circle(self.heatmap, (cx, cy), 30, 1, -1)

        # Decay
        self.heatmap *= 0.99

    def process_frame(self, frame):
        """Process frame"""
        if self.heatmap is None:
            self.init_heatmap(frame.shape)

        detections = self.detect(frame)
        self.update_tracking(detections)
        self.update_heatmap(detections)

        # Record count
        self.count_history.append({
            'timestamp': datetime.now().isoformat(),
            'count': len(detections)
        })
        if len(self.count_history) > 1000:
            self.count_history.pop(0)

        return detections

    def get_heatmap_overlay(self, frame):
        """Get heatmap overlay"""
        if self.heatmap is None:
            return frame

        heatmap_norm = cv2.normalize(self.heatmap, None, 0, 255, cv2.NORM_MINMAX)
        heatmap_color = cv2.applyColorMap(heatmap_norm.astype(np.uint8), cv2.COLORMAP_JET)
        return cv2.addWeighted(frame, 0.7, heatmap_color, 0.3, 0)

    def draw_results(self, frame, detections, show_heatmap=False):
        """Draw analytics results"""
        if show_heatmap:
            frame = self.get_heatmap_overlay(frame)

        # Draw detections and tracks
        for oid, pos in self.objects.items():
            cv2.circle(frame, pos, 5, (0, 255, 0), -1)
            cv2.putText(frame, str(oid), (pos[0] + 10, pos[1]),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            # Draw track history
            if oid in self.track_history and len(self.track_history[oid]) > 1:
                pts = np.array(self.track_history[oid], dtype=np.int32)
                cv2.polylines(frame, [pts], False, (255, 0, 0), 2)

        # Draw counting lines
        for name, line in self.line_counters.items():
            cv2.line(frame, line['p1'], line['p2'], (0, 255, 255), 3)
            mid = ((line['p1'][0] + line['p2'][0]) // 2, (line['p1'][1] + line['p2'][1]) // 2)
            cv2.putText(frame, f"{name}: In={line['count_in']} Out={line['count_out']}",
                        (mid[0] - 50, mid[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        # Draw stats panel
        h = frame.shape[0]
        cv2.rectangle(frame, (10, h - 100), (250, h - 10), (0, 0, 0), -1)
        cv2.putText(frame, f"Current Count: {len(detections)}", (20, h - 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"Tracked IDs: {len(self.objects)}", (20, h - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if self.count_history:
            avg = sum(c['count'] for c in self.count_history[-100:]) / min(100, len(self.count_history))
            cv2.putText(frame, f"Avg Count: {avg:.1f}", (20, h - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        return frame

    def save_analytics(self, path='analytics_data.json'):
        """Save analytics data"""
        data = {
            'count_history': self.count_history[-1000:],
            'line_counters': {k: {'count_in': v['count_in'], 'count_out': v['count_out']}
                              for k, v in self.line_counters.items()}
        }
        with open(path, 'w') as f:
            json.dump(data, f, indent=2)
        print(f"Analytics saved to {path}")


def main():
    parser = argparse.ArgumentParser(description='People Analytics')
    parser.add_argument('--model', type=str, default='models/onnx/yolov8n_analytics.onnx',
                        help='Path to ONNX model')
    parser.add_argument('--source', type=str, default='0', help='Video source')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold')
    parser.add_argument('--heatmap', action='store_true', help='Show heatmap overlay')
    parser.add_argument('--save', action='store_true', help='Save output video')
    args = parser.parse_args()

    analytics = AnalyticsSystem(args.model, conf_threshold=args.conf)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source {args.source}")
        return

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Add default counting line
    analytics.add_counting_line("Entrance", (w//2, 0), (w//2, h))

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        writer = cv2.VideoWriter('output_analytics.mp4', fourcc, fps, (w, h))

    print("Starting people analytics... Press 'q' to quit, 'h' to toggle heatmap")

    fps_counter = []
    show_heatmap = args.heatmap

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        detections = analytics.process_frame(frame)
        frame = analytics.draw_results(frame, detections, show_heatmap)

        fps = 1.0 / (time.time() - start_time)
        fps_counter.append(fps)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        avg_fps = sum(fps_counter) / len(fps_counter)

        cv2.putText(frame, f'FPS: {avg_fps:.1f}', (w - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if writer:
            writer.write(frame)

        cv2.imshow('People Analytics', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('h'):
            show_heatmap = not show_heatmap

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Save analytics data
    analytics.save_analytics()


if __name__ == '__main__':
    main()
