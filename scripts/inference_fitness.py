#!/usr/bin/env python3
"""
Edge AI Fitness - Jetson Nano Inference
Uses MediaPipe Pose for exercise tracking and rep counting
"""

import cv2
import numpy as np
import time
import argparse
import mediapipe as mp


class FitnessTracker:
    def __init__(self):
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,  # 0=lite, 1=full, 2=heavy
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # Exercise counters
        self.counters = {
            'squat': 0,
            'pushup': 0,
            'bicep_curl': 0
        }
        self.stages = {
            'squat': None,
            'pushup': None,
            'bicep_curl': None
        }

    def calculate_angle(self, a, b, c):
        """Calculate angle between three points"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)

        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians * 180.0 / np.pi)

        if angle > 180.0:
            angle = 360 - angle

        return angle

    def get_landmark_coords(self, landmarks, landmark_id, w, h):
        """Get landmark coordinates"""
        lm = landmarks.landmark[landmark_id]
        return [lm.x * w, lm.y * h]

    def count_squats(self, landmarks, w, h):
        """Count squat reps"""
        hip = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_HIP, w, h)
        knee = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_KNEE, w, h)
        ankle = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_ANKLE, w, h)

        angle = self.calculate_angle(hip, knee, ankle)

        if angle > 160:
            self.stages['squat'] = 'up'
        if angle < 90 and self.stages['squat'] == 'up':
            self.stages['squat'] = 'down'
            self.counters['squat'] += 1

        return angle

    def count_pushups(self, landmarks, w, h):
        """Count pushup reps"""
        shoulder = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_SHOULDER, w, h)
        elbow = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_ELBOW, w, h)
        wrist = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_WRIST, w, h)

        angle = self.calculate_angle(shoulder, elbow, wrist)

        if angle > 160:
            self.stages['pushup'] = 'up'
        if angle < 90 and self.stages['pushup'] == 'up':
            self.stages['pushup'] = 'down'
            self.counters['pushup'] += 1

        return angle

    def count_bicep_curls(self, landmarks, w, h):
        """Count bicep curl reps"""
        shoulder = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_SHOULDER, w, h)
        elbow = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_ELBOW, w, h)
        wrist = self.get_landmark_coords(landmarks, self.mp_pose.PoseLandmark.LEFT_WRIST, w, h)

        angle = self.calculate_angle(shoulder, elbow, wrist)

        if angle > 160:
            self.stages['bicep_curl'] = 'down'
        if angle < 30 and self.stages['bicep_curl'] == 'down':
            self.stages['bicep_curl'] = 'up'
            self.counters['bicep_curl'] += 1

        return angle

    def process_frame(self, frame, exercise='squat'):
        """Process frame and detect pose"""
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.pose.process(rgb)

        angle = 0
        if results.pose_landmarks:
            # Draw pose
            self.mp_draw.draw_landmarks(
                frame, results.pose_landmarks, self.mp_pose.POSE_CONNECTIONS,
                self.mp_draw.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
                self.mp_draw.DrawingSpec(color=(245, 66, 230), thickness=2, circle_radius=2)
            )

            # Count reps based on exercise
            if exercise == 'squat':
                angle = self.count_squats(results.pose_landmarks, w, h)
            elif exercise == 'pushup':
                angle = self.count_pushups(results.pose_landmarks, w, h)
            elif exercise == 'bicep_curl':
                angle = self.count_bicep_curls(results.pose_landmarks, w, h)

        return frame, angle, self.counters[exercise], self.stages[exercise]

    def draw_ui(self, frame, exercise, angle, reps, stage):
        """Draw exercise UI"""
        h, w = frame.shape[:2]

        # Draw info box
        cv2.rectangle(frame, (0, 0), (300, 120), (0, 0, 0), -1)
        cv2.putText(frame, f'Exercise: {exercise.upper()}', (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f'Reps: {reps}', (10, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'Angle: {int(angle)}', (10, 85),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.putText(frame, f'Stage: {stage or "---"}', (10, 115),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        return frame


def main():
    parser = argparse.ArgumentParser(description='Fitness Tracker')
    parser.add_argument('--source', type=str, default='0', help='Video source')
    parser.add_argument('--exercise', type=str, default='squat',
                        choices=['squat', 'pushup', 'bicep_curl'], help='Exercise type')
    parser.add_argument('--save', action='store_true', help='Save output video')
    args = parser.parse_args()

    tracker = FitnessTracker()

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
        writer = cv2.VideoWriter('output_fitness.mp4', fourcc, fps, (w, h))

    print(f"Starting fitness tracking ({args.exercise})... Press 'q' to quit")
    print("Press 1=squat, 2=pushup, 3=bicep_curl to switch exercise")

    exercise = args.exercise
    fps_counter = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        # Process frame
        frame, angle, reps, stage = tracker.process_frame(frame, exercise)

        # Draw UI
        frame = tracker.draw_ui(frame, exercise, angle, reps, stage)

        # FPS
        fps = 1.0 / (time.time() - start_time)
        fps_counter.append(fps)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        avg_fps = sum(fps_counter) / len(fps_counter)

        cv2.putText(frame, f'FPS: {avg_fps:.1f}', (frame.shape[1] - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if writer:
            writer.write(frame)

        cv2.imshow('Fitness Tracker', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('1'):
            exercise = 'squat'
        elif key == ord('2'):
            exercise = 'pushup'
        elif key == ord('3'):
            exercise = 'bicep_curl'

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    print(f"\nFinal counts:")
    for ex, count in tracker.counters.items():
        print(f"  {ex}: {count} reps")


if __name__ == '__main__':
    main()
