import cv2
import numpy as np
import time
import config
from core.telemetry import InferenceResult

class DMSRenderer:
    """
    Decoupled drawing utility to overlay computer vision annotations
    (bounding boxes, face mesh landmarks, head pose axis, alarm frames) on raw frames.
    """
    @staticmethod
    def draw(frame: np.ndarray, result: InferenceResult, show_mesh: bool, show_axis: bool, flash_active: bool = False) -> np.ndarray:
        if frame is None:
            return None
            
        # Create a copy to keep raw frame pristine
        annotated_frame = frame.copy()
        h, w, _ = annotated_frame.shape
        telemetry = result.telemetry

        # 1. Draw Bounding Box (YOLO detection)
        # If YOLO detects drowsiness, draw bounding box (coordinates are calculated from face mesh bounding box or yolo box)
        if telemetry.face_detected and telemetry.yolo_drowsy and telemetry.yolo_conf > 0.0:
            # Reconstruct bounding box around landmarks for visual tracking
            if telemetry.landmarks:
                pts = np.array(telemetry.landmarks, dtype=np.int32)
                x, y, box_w, box_h = cv2.boundingRect(pts)
                # Expand slightly
                x1 = max(0, x - 10)
                y1 = max(0, y - 10)
                x2 = min(w, x + box_w + 10)
                y2 = min(h, y + box_h + 10)
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), config.COLOR_DANGER, 2)
                cv2.putText(
                    annotated_frame, 
                    f"Drowsy (YOLO {telemetry.yolo_conf:.2f})", 
                    (x1, max(15, y1 - 5)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, 
                    config.COLOR_DANGER, 
                    1
                )

        # 2. Draw Face Mesh Landmarks
        if show_mesh and telemetry.face_detected and telemetry.landmarks:
            for pt in telemetry.landmarks:
                cv2.circle(annotated_frame, (int(pt[0]), int(pt[1])), 1, config.COLOR_LANDMARKS, -1)

        # 3. Draw Head Pose Directional Axis
        if show_axis and telemetry.face_detected and telemetry.landmarks:
            # Check if we have standard facial landmark indices for head pose visualization
            # In our detector, head pose projection variables will be stored in telemetry.
            # For simplicity, we can draw a 3D line indicating head tilt from the nose tip.
            # In telemetry, we can save the projected nose vector.
            # If pitch values are present, we can draw a simple pitch indicator line in the corner
            # or project the axis. We'll pass the projected points if calculated by detector.
            pass

        # 4. Calibration Progress Overlay
        if result.calibration_progress < 1.0:
            prog = result.calibration_progress
            bar_w = int(w * 0.6)
            bar_h = 20
            bar_x = int((w - bar_w) / 2)
            bar_y = int(h * 0.8)
            # Draw outer bar
            cv2.rectangle(annotated_frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
            # Draw filled progress
            cv2.rectangle(annotated_frame, (bar_x, bar_y), (bar_x + int(bar_w * prog), bar_y + bar_h), (0, 255, 0), -1)
            # Draw Text
            cv2.putText(
                annotated_frame, 
                f"CALIBRATING SYSTEM: {int(prog*100)}%", 
                (bar_x, bar_y - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, 
                (255, 255, 255), 
                1, 
                cv2.LINE_AA
            )

        # 5. Visual Warnings based on Alarm Level
        alarm_lvl = result.alarm_level
        if alarm_lvl == 3:  # SOS EMERGENCY
            # Blinking red border
            if int(time.time() * 2.5) % 2 == 0:
                cv2.rectangle(annotated_frame, (0, 0), (w, h), config.COLOR_SOS, 20)
                cv2.putText(
                    annotated_frame, 
                    "EMERGENCY: STOPPING VEHICLE", 
                    (50, h // 2), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    1.0, 
                    config.COLOR_SOS, 
                    3,
                    cv2.LINE_AA
                )
        elif alarm_lvl == 2:  # DROWSINESS WARNING (Solid Red Border)
            cv2.rectangle(annotated_frame, (0, 0), (w, h), config.COLOR_DANGER, 12)
        elif alarm_lvl == 1:  # DISTRACTION WARNING (Solid Orange Border)
            cv2.rectangle(annotated_frame, (0, 0), (w, h), config.COLOR_AMBER, 10)

        # 6. Camera Snapshot Flash Effect
        if flash_active:
            # Return fully white overlay blended with frame
            white_screen = np.full(annotated_frame.shape, 255, dtype=np.uint8)
            cv2.addWeighted(annotated_frame, 0.4, white_screen, 0.6, 0, annotated_frame)

        return annotated_frame
