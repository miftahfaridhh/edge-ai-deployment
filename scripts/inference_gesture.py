#!/usr/bin/env python3
"""
Edge AI Gesture Recognition - Jetson Nano Inference
Uses MediaPipe Hands + Trained Classifier
"""

import cv2
import numpy as np
import time
import argparse
import pickle
import mediapipe as mp


class GestureRecognizer:
    def __init__(self, classifier_path='models/weights/gesture_classifier.pkl'):
        # MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.mp_draw = mp.solutions.drawing_utils
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.5
        )

        # Load classifier
        self.classifier = None
        self.gestures = {0: 'fist', 1: 'open_palm', 2: 'thumbs_up', 3: 'peace', 4: 'pointing'}

        try:
            with open(classifier_path, 'rb') as f:
                data = pickle.load(f)
                self.classifier = data['classifier']
                self.gestures = data['gestures']
            print(f"Classifier loaded: {classifier_path}")
            print(f"Gestures: {list(self.gestures.values())}")
        except FileNotFoundError:
            print(f"Warning: Classifier not found at {classifier_path}")
            print("Using simple rule-based gesture detection")

    def extract_landmarks(self, hand_landmarks):
        """Extract 63 features from hand landmarks"""
        landmarks = []
        for lm in hand_landmarks.landmark:
            landmarks.extend([lm.x, lm.y, lm.z])
        return np.array(landmarks)

    def rule_based_gesture(self, hand_landmarks):
        """Simple rule-based gesture detection"""
        # Get fingertip positions relative to hand
        tips = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky tips
        pips = [3, 6, 10, 14, 18]  # PIP joints

        fingers_up = []
        for tip, pip in zip(tips[1:], pips[1:]):  # Skip thumb
            tip_y = hand_landmarks.landmark[tip].y
            pip_y = hand_landmarks.landmark[pip].y
            fingers_up.append(tip_y < pip_y)

        # Thumb (check x position)
        thumb_tip = hand_landmarks.landmark[4].x
        thumb_pip = hand_landmarks.landmark[3].x
        thumb_up = abs(thumb_tip - thumb_pip) > 0.05

        num_fingers = sum(fingers_up)

        if num_fingers == 0 and not thumb_up:
            return 'fist'
        elif num_fingers == 4:
            return 'open_palm'
        elif num_fingers == 0 and thumb_up:
            return 'thumbs_up'
        elif num_fingers == 2 and fingers_up[0] and fingers_up[1]:
            return 'peace'
        elif num_fingers == 1 and fingers_up[0]:
            return 'pointing'
        else:
            return 'unknown'

    def predict_gesture(self, hand_landmarks):
        """Predict gesture from landmarks"""
        if self.classifier is not None:
            features = self.extract_landmarks(hand_landmarks).reshape(1, -1)
            prediction = self.classifier.predict(features)[0]
            return self.gestures.get(prediction, 'unknown')
        else:
            return self.rule_based_gesture(hand_landmarks)

    def process_frame(self, frame):
        """Process frame and detect gestures"""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb)

        detections = []

        if results.multi_hand_landmarks:
            for idx, hand_landmarks in enumerate(results.multi_hand_landmarks):
                # Draw hand landmarks
                self.mp_draw.draw_landmarks(
                    frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS,
                    self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2),
                    self.mp_draw.DrawingSpec(color=(255, 0, 0), thickness=2, circle_radius=2)
                )

                # Get gesture
                gesture = self.predict_gesture(hand_landmarks)

                # Get hand label (left/right)
                hand_label = 'Right' if results.multi_handedness[idx].classification[0].label == 'Right' else 'Left'

                # Get bounding box
                x_coords = [lm.x * w for lm in hand_landmarks.landmark]
                y_coords = [lm.y * h for lm in hand_landmarks.landmark]
                x1, y1 = int(min(x_coords)) - 20, int(min(y_coords)) - 20
                x2, y2 = int(max(x_coords)) + 20, int(max(y_coords)) + 20

                detections.append({
                    'gesture': gesture,
                    'hand': hand_label,
                    'bbox': [x1, y1, x2, y2]
                })

                # Draw bounding box and label
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                label = f"{hand_label}: {gesture}"
                cv2.putText(frame, label, (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        return frame, detections


def main():
    parser = argparse.ArgumentParser(description='Gesture Recognition')
    parser.add_argument('--model', type=str, default='models/weights/gesture_classifier.pkl',
                        help='Path to classifier model')
    parser.add_argument('--source', type=str, default='0', help='Video source')
    parser.add_argument('--save', action='store_true', help='Save output video')
    args = parser.parse_args()

    recognizer = GestureRecognizer(args.model)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source {args.source}")
        return

    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter('output_gesture.mp4', fourcc, fps, (w, h))

    print("Starting gesture recognition... Press 'q' to quit")

    fps_counter = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        # Process frame
        frame, detections = recognizer.process_frame(frame)

        # FPS
        fps = 1.0 / (time.time() - start_time)
        fps_counter.append(fps)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        avg_fps = sum(fps_counter) / len(fps_counter)

        # Draw info
        cv2.putText(frame, f'FPS: {avg_fps:.1f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'Hands: {len(detections)}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if writer:
            writer.write(frame)

        cv2.imshow('Gesture Recognition', frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
