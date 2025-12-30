#!/usr/bin/env python3
"""
Edge AI Attendance - Jetson Nano Inference
Uses InsightFace for face detection and recognition
"""

import cv2
import numpy as np
import time
import argparse
import os
import pickle
from datetime import datetime

try:
    from insightface.app import FaceAnalysis
    INSIGHTFACE_AVAILABLE = True
except ImportError:
    INSIGHTFACE_AVAILABLE = False
    print("Warning: InsightFace not available")


class AttendanceSystem:
    def __init__(self, database_path='database/embeddings.pkl'):
        if not INSIGHTFACE_AVAILABLE:
            raise ImportError("InsightFace is required")

        # Initialize face analysis
        self.app = FaceAnalysis(
            name='buffalo_l',
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.app.prepare(ctx_id=0, det_size=(640, 640))

        # Face database
        self.database = {}
        self.database_path = database_path
        self.load_database()

        # Attendance log
        self.attendance_log = {}
        self.recognition_threshold = 0.5

    def load_database(self):
        """Load face embeddings database"""
        if os.path.exists(self.database_path):
            with open(self.database_path, 'rb') as f:
                self.database = pickle.load(f)
            print(f"Loaded {len(self.database)} faces from database")
        else:
            print("No database found, starting fresh")

    def save_database(self):
        """Save face embeddings database"""
        os.makedirs(os.path.dirname(self.database_path), exist_ok=True)
        with open(self.database_path, 'wb') as f:
            pickle.dump(self.database, f)
        print(f"Saved {len(self.database)} faces to database")

    def register_face(self, frame, name):
        """Register a new face"""
        faces = self.app.get(frame)
        if len(faces) == 0:
            return False, "No face detected"
        if len(faces) > 1:
            return False, "Multiple faces detected, please show only one face"

        embedding = faces[0].embedding
        self.database[name] = {
            'embedding': embedding,
            'registered_at': datetime.now().isoformat()
        }
        self.save_database()
        return True, f"Registered {name} successfully"

    def recognize_face(self, embedding):
        """Recognize face from embedding"""
        if len(self.database) == 0:
            return None, 0.0

        best_match = None
        best_score = 0.0

        for name, data in self.database.items():
            # Cosine similarity
            similarity = np.dot(embedding, data['embedding'])
            similarity /= (np.linalg.norm(embedding) * np.linalg.norm(data['embedding']))

            if similarity > best_score:
                best_score = similarity
                best_match = name

        if best_score > self.recognition_threshold:
            return best_match, best_score
        return None, best_score

    def mark_attendance(self, name):
        """Mark attendance for a person"""
        today = datetime.now().strftime('%Y-%m-%d')
        now = datetime.now().strftime('%H:%M:%S')

        if name not in self.attendance_log:
            self.attendance_log[name] = {}

        if today not in self.attendance_log[name]:
            self.attendance_log[name][today] = {
                'check_in': now,
                'check_out': None
            }
            return f"{name} checked in at {now}"
        else:
            self.attendance_log[name][today]['check_out'] = now
            return f"{name} checked out at {now}"

    def process_frame(self, frame):
        """Process frame for face detection and recognition"""
        faces = self.app.get(frame)
        results = []

        for face in faces:
            bbox = face.bbox.astype(int)
            embedding = face.embedding

            # Recognize face
            name, score = self.recognize_face(embedding)

            results.append({
                'bbox': bbox.tolist(),
                'name': name or 'Unknown',
                'score': float(score),
                'age': int(face.age) if hasattr(face, 'age') else None,
                'gender': 'M' if face.gender == 1 else 'F' if hasattr(face, 'gender') else None
            })

        return results

    def draw_results(self, frame, results):
        """Draw detection results"""
        for face in results:
            x1, y1, x2, y2 = face['bbox']

            # Color based on recognition
            color = (0, 255, 0) if face['name'] != 'Unknown' else (0, 0, 255)

            # Draw box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw label
            label = f"{face['name']}"
            if face['score'] > 0:
                label += f" ({face['score']:.2f})"

            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # Draw age/gender if available
            if face['age'] and face['gender']:
                info = f"{face['gender']}, {face['age']}"
                cv2.putText(frame, info, (x1, y2 + 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        return frame


def main():
    parser = argparse.ArgumentParser(description='Attendance System')
    parser.add_argument('--source', type=str, default='0', help='Video source')
    parser.add_argument('--database', type=str, default='database/embeddings.pkl',
                        help='Path to face database')
    parser.add_argument('--register', type=str, help='Register new face with given name')
    parser.add_argument('--save', action='store_true', help='Save output video')
    args = parser.parse_args()

    if not INSIGHTFACE_AVAILABLE:
        print("Error: InsightFace is required for this application")
        return

    system = AttendanceSystem(args.database)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        print(f"Error: Cannot open video source {args.source}")
        return

    # Registration mode
    if args.register:
        print(f"Registration mode: capturing face for '{args.register}'")
        print("Press 'c' to capture, 'q' to quit")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            cv2.imshow('Register Face', frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('c'):
                success, msg = system.register_face(frame, args.register)
                print(msg)
                if success:
                    break
            elif key == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        return

    # Recognition mode
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        writer = cv2.VideoWriter('output_attendance.mp4', fourcc, fps, (w, h))

    print("Starting attendance system... Press 'q' to quit, 'a' to mark attendance")

    fps_counter = []
    last_results = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        start_time = time.time()

        # Process frame
        results = system.process_frame(frame)
        last_results = results

        # Draw results
        frame = system.draw_results(frame, results)

        # FPS
        fps = 1.0 / (time.time() - start_time)
        fps_counter.append(fps)
        if len(fps_counter) > 30:
            fps_counter.pop(0)
        avg_fps = sum(fps_counter) / len(fps_counter)

        # Draw info
        cv2.putText(frame, f'FPS: {avg_fps:.1f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'Faces: {len(results)}', (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f'Database: {len(system.database)}', (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if writer:
            writer.write(frame)

        cv2.imshow('Attendance System', frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('a'):
            # Mark attendance for recognized faces
            for face in last_results:
                if face['name'] != 'Unknown':
                    msg = system.mark_attendance(face['name'])
                    print(msg)

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    # Print attendance log
    print("\nAttendance Log:")
    for name, dates in system.attendance_log.items():
        print(f"  {name}:")
        for date, times in dates.items():
            print(f"    {date}: in={times['check_in']}, out={times['check_out']}")


if __name__ == '__main__':
    main()
