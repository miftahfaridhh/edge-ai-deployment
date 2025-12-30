#!/usr/bin/env python3
"""
ROI Optimizer for Edge AI Models
Dynamically focuses on high-activity regions for faster processing
"""

import cv2
import numpy as np
from collections import deque


class ROIOptimizer:
    """
    Optimizes inference by focusing on regions of interest.
    Tracks activity patterns and prioritizes high-activity areas.
    """

    def __init__(self, frame_shape, grid_size=(4, 4), decay=0.95, min_roi_size=0.3):
        """
        Initialize ROI optimizer.

        Args:
            frame_shape: (height, width) of input frames
            grid_size: (rows, cols) for activity grid
            decay: Activity decay rate per frame
            min_roi_size: Minimum ROI size as fraction of frame
        """
        self.h, self.w = frame_shape[:2]
        self.grid_size = grid_size
        self.decay = decay
        self.min_roi_size = min_roi_size

        # Activity tracking
        self.activity_map = np.zeros(grid_size, dtype=np.float32)
        self.detection_history = deque(maxlen=30)

        # ROI state
        self.current_roi = None
        self.roi_stability_counter = 0
        self.roi_stability_threshold = 5

    def update_activity(self, detections):
        """
        Update activity map based on detections.

        Args:
            detections: List of dicts with 'bbox' key [x1, y1, x2, y2]
        """
        # Decay existing activity
        self.activity_map *= self.decay

        # Add new activity
        for det in detections:
            bbox = det.get('bbox', det.get('box', None))
            if bbox is None:
                continue

            x1, y1, x2, y2 = bbox
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

            # Map to grid cell
            gx = min(int(cx / self.w * self.grid_size[1]), self.grid_size[1] - 1)
            gy = min(int(cy / self.h * self.grid_size[0]), self.grid_size[0] - 1)

            # Increase activity (with spread to neighbors)
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    ny, nx = gy + dy, gx + dx
                    if 0 <= ny < self.grid_size[0] and 0 <= nx < self.grid_size[1]:
                        weight = 1.0 if (dy == 0 and dx == 0) else 0.5
                        self.activity_map[ny, nx] += weight

        # Store detection count history
        self.detection_history.append(len(detections))

    def get_roi(self, threshold=0.3):
        """
        Get the optimal ROI based on activity.

        Args:
            threshold: Activity threshold relative to max

        Returns:
            (x1, y1, x2, y2) or None if full frame should be used
        """
        max_activity = self.activity_map.max()

        if max_activity < 0.1:
            # No significant activity, use full frame
            self.current_roi = None
            return None

        # Find active cells
        active_cells = self.activity_map > (max_activity * threshold)

        if not active_cells.any():
            self.current_roi = None
            return None

        # Find bounding box of active cells
        active_rows = np.where(active_cells.any(axis=1))[0]
        active_cols = np.where(active_cells.any(axis=0))[0]

        if len(active_rows) == 0 or len(active_cols) == 0:
            self.current_roi = None
            return None

        cell_h = self.h / self.grid_size[0]
        cell_w = self.w / self.grid_size[1]

        y1 = int(active_rows[0] * cell_h)
        y2 = int((active_rows[-1] + 1) * cell_h)
        x1 = int(active_cols[0] * cell_w)
        x2 = int((active_cols[-1] + 1) * cell_w)

        # Add padding
        pad_x = int(cell_w)
        pad_y = int(cell_h)
        x1 = max(0, x1 - pad_x)
        y1 = max(0, y1 - pad_y)
        x2 = min(self.w, x2 + pad_x)
        y2 = min(self.h, y2 + pad_y)

        # Enforce minimum size
        min_w = int(self.w * self.min_roi_size)
        min_h = int(self.h * self.min_roi_size)

        if (x2 - x1) < min_w:
            cx = (x1 + x2) // 2
            x1 = max(0, cx - min_w // 2)
            x2 = min(self.w, x1 + min_w)

        if (y2 - y1) < min_h:
            cy = (y1 + y2) // 2
            y1 = max(0, cy - min_h // 2)
            y2 = min(self.h, y1 + min_h)

        new_roi = (x1, y1, x2, y2)

        # Smooth ROI transitions
        if self.current_roi is not None:
            new_roi = self._smooth_roi(self.current_roi, new_roi)

        self.current_roi = new_roi
        return new_roi

    def _smooth_roi(self, old_roi, new_roi, alpha=0.3):
        """Smooth ROI transitions to prevent jittering"""
        smoothed = tuple(
            int(old * (1 - alpha) + new * alpha)
            for old, new in zip(old_roi, new_roi)
        )
        return smoothed

    def crop_frame(self, frame, roi=None):
        """
        Crop frame to ROI.

        Args:
            frame: Input frame
            roi: ROI tuple or None to use current ROI

        Returns:
            (cropped_frame, offset) where offset is (x, y) for coordinate mapping
        """
        if roi is None:
            roi = self.get_roi()

        if roi is None:
            return frame, (0, 0)

        x1, y1, x2, y2 = roi
        return frame[y1:y2, x1:x2], (x1, y1)

    def map_detections_to_original(self, detections, offset):
        """
        Map detection coordinates back to original frame.

        Args:
            detections: List of detections with 'bbox' key
            offset: (x, y) offset from crop_frame

        Returns:
            Detections with adjusted coordinates
        """
        ox, oy = offset

        for det in detections:
            if 'bbox' in det:
                x1, y1, x2, y2 = det['bbox']
                det['bbox'] = [x1 + ox, y1 + oy, x2 + ox, y2 + oy]
            if 'centroid' in det:
                cx, cy = det['centroid']
                det['centroid'] = (cx + ox, cy + oy)

        return detections

    def get_activity_heatmap(self, size=None):
        """
        Get activity map as a heatmap image.

        Args:
            size: Output size (width, height) or None for original

        Returns:
            BGR heatmap image
        """
        # Normalize activity map
        if self.activity_map.max() > 0:
            normalized = self.activity_map / self.activity_map.max()
        else:
            normalized = self.activity_map

        # Scale to 0-255
        heatmap = (normalized * 255).astype(np.uint8)

        # Resize to frame size
        if size is None:
            size = (self.w, self.h)

        heatmap = cv2.resize(heatmap, size, interpolation=cv2.INTER_LINEAR)

        # Apply colormap
        heatmap_color = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

        return heatmap_color

    def draw_debug_overlay(self, frame):
        """
        Draw debug overlay showing ROI and activity.

        Args:
            frame: Input frame

        Returns:
            Frame with debug overlay
        """
        overlay = frame.copy()

        # Draw activity heatmap
        heatmap = self.get_activity_heatmap((frame.shape[1], frame.shape[0]))
        overlay = cv2.addWeighted(overlay, 0.7, heatmap, 0.3, 0)

        # Draw current ROI
        roi = self.get_roi()
        if roi is not None:
            x1, y1, x2, y2 = roi
            cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Calculate ROI coverage
            roi_area = (x2 - x1) * (y2 - y1)
            frame_area = self.w * self.h
            coverage = roi_area / frame_area * 100

            cv2.putText(overlay, f"ROI: {coverage:.1f}%", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Draw grid
        cell_h = self.h // self.grid_size[0]
        cell_w = self.w // self.grid_size[1]

        for i in range(1, self.grid_size[0]):
            cv2.line(overlay, (0, i * cell_h), (self.w, i * cell_h), (100, 100, 100), 1)
        for j in range(1, self.grid_size[1]):
            cv2.line(overlay, (j * cell_w, 0), (j * cell_w, self.h), (100, 100, 100), 1)

        return overlay


class FrameSkipper:
    """
    Skip frames for faster processing, interpolate results.
    """

    def __init__(self, skip_frames=1, interpolate=True):
        """
        Args:
            skip_frames: Number of frames to skip between processing
            interpolate: Whether to interpolate bounding boxes
        """
        self.skip_frames = skip_frames
        self.interpolate = interpolate
        self.frame_count = 0
        self.last_results = []
        self.prev_results = []

    def should_process(self):
        """Check if current frame should be processed"""
        self.frame_count += 1
        return (self.frame_count - 1) % (self.skip_frames + 1) == 0

    def update_results(self, results):
        """Update with new detection results"""
        self.prev_results = self.last_results
        self.last_results = results

    def get_results(self):
        """Get results for current frame (processed or interpolated)"""
        if not self.interpolate or not self.prev_results:
            return self.last_results

        # Calculate interpolation factor
        t = (self.frame_count % (self.skip_frames + 1)) / (self.skip_frames + 1)

        if t == 0:
            return self.last_results

        # Interpolate between previous and last results
        interpolated = []
        for curr in self.last_results:
            # Find matching detection in previous frame
            best_match = None
            best_iou = 0

            for prev in self.prev_results:
                iou = self._calculate_iou(curr.get('bbox', [0, 0, 0, 0]),
                                          prev.get('bbox', [0, 0, 0, 0]))
                if iou > best_iou:
                    best_iou = iou
                    best_match = prev

            if best_match and best_iou > 0.3:
                # Interpolate bounding box
                curr_bbox = curr['bbox']
                prev_bbox = best_match['bbox']
                interp_bbox = [
                    int(prev_bbox[i] + (curr_bbox[i] - prev_bbox[i]) * t)
                    for i in range(4)
                ]
                result = curr.copy()
                result['bbox'] = interp_bbox
                interpolated.append(result)
            else:
                interpolated.append(curr)

        return interpolated

    def _calculate_iou(self, box1, box2):
        """Calculate IoU between two boxes"""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])

        if x2 <= x1 or y2 <= y1:
            return 0.0

        intersection = (x2 - x1) * (y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection

        return intersection / union if union > 0 else 0.0


if __name__ == '__main__':
    # Demo
    import argparse

    parser = argparse.ArgumentParser(description='ROI Optimizer Demo')
    parser.add_argument('--source', type=str, default='0', help='Video source')
    args = parser.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    ret, frame = cap.read()
    if not ret:
        print("Error: Cannot open video source")
        exit(1)

    roi_optimizer = ROIOptimizer(frame.shape)

    print("ROI Optimizer Demo")
    print("Click on the frame to simulate detections")
    print("Press 'q' to quit")

    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            # Simulate detection at click position
            det = {'bbox': [x - 50, y - 50, x + 50, y + 50]}
            roi_optimizer.update_activity([det])

    cv2.namedWindow('ROI Demo')
    cv2.setMouseCallback('ROI Demo', mouse_callback)

    while True:
        ret, frame = cap.read()
        if not ret:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue

        # Draw debug overlay
        display = roi_optimizer.draw_debug_overlay(frame)

        cv2.imshow('ROI Demo', display)

        if cv2.waitKey(30) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
