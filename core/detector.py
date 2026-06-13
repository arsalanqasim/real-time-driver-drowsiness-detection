import cv2
import time
import os
import numpy as np
import mediapipe as mp
import pygame
from datetime import datetime
import config
from core.logger import get_logger
from core.telemetry import FaceTelemetry, InferenceResult
from core.calibration import CalibrationEngine

logger = get_logger()

class DrowsinessLogic:
    """
    Handles the core Driver Monitoring System (DMS) computer vision pipeline.
    Runs face landmark analysis (MediaPipe) and appearance-based classification (YOLO),
    applies adaptive calibration, and evaluates driver alert states.
    """
    def __init__(self):
        # State & Settings
        self.show_mesh = False
        self.show_axis = False
        self.volume = 0.5
        self.flash_counter = 0
        self.alarm_active = False
        
        # Frame Counters / Timers
        self.yolo_drowsy_frames = 0
        self.no_face_frames = 0
        self.drowsy_start_time = None
        self.sos_active = False
        self.sos_triggered_once = False
        
        # Calibration Engine (Targeting 150 frames, approx 5 seconds at 30fps)
        self.calibration = CalibrationEngine(target_frames=150)
        
        # Event handlers (Observer Pattern for decoupling external actions)
        self._event_handlers = []
        
        # Hardware directories
        self.hard_negative_dir = config.HARD_NEGATIVE_DIR
        if not os.path.exists(self.hard_negative_dir):
            os.makedirs(self.hard_negative_dir)
            
        # Initialization
        self.init_audio()
        self.init_yolo()
        self.init_mediapipe()

    # --- Observer Pattern Event Bus ---
    def register_event_handler(self, handler_callback):
        """Registers a callback function to listen to safety events."""
        self._event_handlers.append(handler_callback)

    def _emit_event(self, event_name: str, payload: dict):
        """Dispatches an event to all registered observers."""
        for handler in self._event_handlers:
            try:
                handler(event_name, payload)
            except Exception as e:
                logger.error(f"Error in event handler for {event_name}: {e}")

    # --- Hardware & Resource Initialization ---
    def init_audio(self):
        try:
            pygame.mixer.init()
            if os.path.exists(config.ALARM_PATH):
                self.sound = pygame.mixer.Sound(config.ALARM_PATH)
                self.sound.set_volume(self.volume)
                logger.info(f"Alarm audio loaded successfully from {config.ALARM_PATH}")
            else:
                logger.warning(f"Alarm sound file not found at {config.ALARM_PATH}")
                self.sound = None
        except Exception as e:
            logger.warning(f"Audio engine disabled (pygame initialization failed): {e}")
            self.sound = None

    def init_yolo(self):
        """
        Loads the YOLOv8 model.
        Prioritizes ONNX Runtime for production performance, with backward
        compatibility fallback to PyTorch if available, and final headless fallback.
        """
        self.yolo_onnx = None
        self.yolo_pytorch = None
        
        # Paths
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        onnx_path = os.path.join(base_dir, 'models', 'best.onnx')
        pt_path = config.MODEL_PATH
        
        # 1. Attempt ONNX Runtime (Production Standard)
        if os.path.exists(onnx_path):
            try:
                import onnxruntime as ort
                logger.info(f"Loading YOLO ONNX model from {onnx_path}...")
                # Run with CPU provider. Can add CUDA if GPU is available.
                self.yolo_onnx = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
                self.yolo_input_name = self.yolo_onnx.get_inputs()[0].name
                self.yolo_output_names = [out.name for out in self.yolo_onnx.get_outputs()]
                logger.info("ONNX Runtime YOLO inference engine active.")
                return
            except Exception as e:
                logger.warning(f"Failed to initialize ONNX Runtime for YOLO: {e}")
        
        # 2. Fallback to PyTorch (if package is installed and file exists)
        if os.path.exists(pt_path):
            try:
                from ultralytics import YOLO
                logger.info(f"ONNX model not found/loaded. Loading PyTorch YOLO from {pt_path}...")
                self.yolo_pytorch = YOLO(pt_path)
                logger.info("PyTorch YOLO inference engine active (Fallback).")
                return
            except Exception as e:
                logger.warning(f"PyTorch fallback YOLO loader failed: {e}")

        logger.warning("No YOLO detector loaded. Running in LANDMARKS-ONLY mode.")

    def init_mediapipe(self):
        try:
            self.mp_face_mesh = mp.solutions.face_mesh
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            logger.info("MediaPipe Face Mesh engine initialized.")
        except Exception as e:
            logger.critical(f"Critical error initializing MediaPipe: {e}")
            raise e
            
        # Model points for solvePnP head pose estimation (Standard 3D landmarks)
        self.model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye left corner
            (225.0, 170.0, -135.0),      # Right eye right corner
            (-150.0, -150.0, -125.0),    # Left mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ], dtype=np.float64)

    # --- Parameter Controls ---
    def update_settings(self, ear_thresh, volume, show_mesh, show_axis):
        """Allows client application to adjust telemetry settings dynamically."""
        self.volume = volume
        self.show_mesh = show_mesh
        self.show_axis = show_axis
        
        # If user overrides EAR manually, adjust it
        if self.calibration.calibrated:
            self.calibration.ear_threshold = ear_thresh
            
        if self.sound:
            self.sound.set_volume(self.volume)
        logger.debug(f"Settings Updated: Vol={volume}, Mesh={show_mesh}, Axis={show_axis}")

    def trigger_alarm(self, active: bool):
        """Thread-safe activation of alert acoustics."""
        if active:
            if not self.alarm_active and self.sound:
                try:
                    self.sound.play(-1)
                    self.alarm_active = True
                    logger.warning("ALARM ACOUSTICS ENGAGED")
                except Exception as e:
                    logger.error(f"Failed to play alarm: {e}")
        else:
            if self.alarm_active and self.sound:
                try:
                    self.sound.stop()
                    self.alarm_active = False
                    logger.info("ALARM ACOUSTICS SILENCED")
                except Exception as e:
                    logger.error(f"Failed to stop alarm: {e}")

    def reset_sos(self):
        self.sos_active = False
        self.sos_triggered_once = False
        self.drowsy_start_time = None
        self.trigger_alarm(False)
        self._emit_event("SOS_RESET", {})
        logger.info("DMS SOS Protocol manually reset.")

    # --- Geometric Calculations ---
    def calculate_ear(self, landmarks, w, h) -> tuple:
        """Calculates Eye Aspect Ratio (EAR) using Euclidean distance of key eyelids."""
        def dist(p1, p2):
            return np.linalg.norm(np.array([p1.x * w, p1.y * h]) - np.array([p2.x * w, p2.y * h]))
            
        def get_ear(idx):
            # (vertical distances) / (2 * horizontal distance)
            return (dist(landmarks[idx[1]], landmarks[idx[5]]) + 
                    dist(landmarks[idx[2]], landmarks[idx[4]])) / (2.0 * dist(landmarks[idx[0]], landmarks[idx[3]]))
                    
        # Landmark index mappings for left and right eyes
        l_idx = [33, 160, 158, 133, 153, 144]
        r_idx = [362, 385, 387, 263, 373, 380]
        
        ear = (get_ear(l_idx) + get_ear(r_idx)) / 2.0
        
        # Accumulate coordinate tuples for visual drawing
        all_pts = []
        for i in l_idx + r_idx:
            all_pts.append((landmarks[i].x * w, landmarks[i].y * h))
            
        return ear, all_pts

    def calculate_mar(self, landmarks, w, h) -> float:
        """Calculates Mouth Aspect Ratio (MAR) to evaluate yawning."""
        top = np.array([landmarks[13].x * w, landmarks[13].y * h])
        bottom = np.array([landmarks[14].x * w, landmarks[14].y * h])
        left = np.array([landmarks[78].x * w, landmarks[78].y * h])
        right = np.array([landmarks[308].x * w, landmarks[308].y * h])
        
        dist_h = np.linalg.norm(left - right)
        if dist_h == 0:
            return 0.0
        return float(np.linalg.norm(top - bottom) / dist_h)

    def calculate_head_pose(self, landmarks, w, h) -> float:
        """Estimates driver head tilt (pitch angle) using POSIT algorithm."""
        image_points = np.array([
            (landmarks[1].x * w, landmarks[1].y * h),       # Nose tip
            (landmarks[152].x * w, landmarks[152].y * h),   # Chin
            (landmarks[33].x * w, landmarks[33].y * h),     # Left eye
            (landmarks[263].x * w, landmarks[263].y * h),   # Right eye
            (landmarks[61].x * w, landmarks[61].y * h),     # Left mouth corner
            (landmarks[291].x * w, landmarks[291].y * h)    # Right mouth corner
        ], dtype=np.float64)
        
        cam_matrix = np.array([
            [w, 0, w / 2],
            [0, w, h / 2],
            [0, 0, 1]
        ], dtype=np.float64)
        
        success, rot_vec, trans_vec = cv2.solvePnP(
            self.model_points, image_points, cam_matrix, np.zeros((4, 1))
        )
        if not success:
            return 0.0
            
        rmat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        pitch = float(angles[0])
        return pitch

    # --- YOLO ONNX Inference Runner ---
    def run_yolo_onnx(self, frame) -> tuple:
        """Executes YOLOv8 object detection on ONNX runtime (CPU/GPU)."""
        h, w, _ = frame.shape
        img = cv2.resize(frame, (640, 640))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
        img = np.expand_dims(img, axis=0)   # CHW -> BCHW

        try:
            outputs = self.yolo_onnx.run(self.yolo_output_names, {self.yolo_input_name: img})
            predictions = outputs[0][0]  # shape: (6, 8400) - bounding box channels + class confidence
            
            # Row index 5 corresponds to 'drowsy' class probability
            drowsy_scores = predictions[5, :]
            max_idx = np.argmax(drowsy_scores)
            max_conf = float(drowsy_scores[max_idx])
            
            if max_conf > config.CONF_THRESHOLD:
                return True, max_conf
        except Exception as e:
            logger.error(f"YOLO ONNX inference error: {e}")
            
        return False, 0.0

    # --- Core Processing Loop ---
    def process_frame(self, frame) -> InferenceResult:
        """
        Runs mathematical analysis on a frame.
        Does NOT draw directly on the frame (decoupled from rendering).
        
        Returns:
            InferenceResult containing structured telemetry metrics and overall status.
        """
        if frame is None:
            return InferenceResult(FaceTelemetry())

        # Flip horizontally for mirrored webcam display
        frame_flipped = cv2.flip(frame, 1)
        h, w, _ = frame_flipped.shape
        
        # 1. Run YOLO Object Detection (if loaded)
        yolo_drowsy = False
        yolo_conf = 0.0
        
        if self.yolo_onnx:
            yolo_drowsy, yolo_conf = self.run_yolo_onnx(frame_flipped)
        elif self.yolo_pytorch:
            try:
                results = self.yolo_pytorch(frame_flipped, verbose=False, iou=0.5)[0]
                for box in results.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    if self.yolo_pytorch.names[cls_id] == 'drowsy' and conf > config.CONF_THRESHOLD:
                        yolo_drowsy = True
                        yolo_conf = conf
                        break
            except Exception as e:
                logger.error(f"YOLO PyTorch inference error: {e}")

        # 2. Run Face Landmarks via MediaPipe
        rgb = cv2.cvtColor(frame_flipped, cv2.COLOR_BGR2RGB)
        mp_results = self.face_mesh.process(rgb)
        
        face_detected = False
        ear = 0.28  # Safe baseline fallback
        mar = 0.15
        pitch = 0.0
        landmarks_pts = None
        
        if mp_results.multi_face_landmarks:
            face_detected = True
            self.no_face_frames = 0
            lm = mp_results.multi_face_landmarks[0].landmark
            
            # Geometry
            ear, landmarks_pts = self.calculate_ear(lm, w, h)
            mar = self.calculate_mar(lm, w, h)
            pitch = self.calculate_head_pose(lm, w, h)
        else:
            self.no_face_frames += 1

        # Instantiate raw metrics
        telemetry = FaceTelemetry(
            face_detected=face_detected,
            ear=ear,
            mar=mar,
            pitch=pitch,
            yolo_conf=yolo_conf,
            yolo_drowsy=yolo_drowsy,
            landmarks=landmarks_pts
        )

        # 3. State Engine & Fusion Logic
        status = "AWAKE"
        alarm_level = 0
        calibration_progress = self.calibration.get_progress()

        # Handle system calibration
        if not self.calibration.calibrated:
            status = "CALIBRATING"
            alarm_level = 0
            if face_detected:
                calibration_finished = self.calibration.process_frame(ear, mar, pitch)
                if calibration_finished:
                    self._emit_event("CALIBRATION_COMPLETE", {
                        "ear_threshold": self.calibration.ear_threshold,
                        "mar_threshold": self.calibration.mar_threshold
                    })
        else:
            # Main DMS Logic (Run only after calibration completes)
            attention_required = False
            
            # Check for driver distraction or absence
            if self.no_face_frames > config.NO_FACE_LIMIT:
                attention_required = True
            elif face_detected and (pitch > self.calibration.pitch_threshold_high or pitch < self.calibration.pitch_threshold_low):
                attention_required = True
                
            # Check for drowsiness
            is_drowsy_logic = False
            if face_detected:
                if ear < self.calibration.ear_threshold:
                    is_drowsy_logic = True
                    status = "DROWSY (EAR)"
                elif yolo_drowsy:
                    is_drowsy_logic = True
                    status = "DROWSY (YOLO)"
            
            # Temporal Drowsiness Evaluation
            if is_drowsy_logic:
                self.yolo_drowsy_frames += 1
                if self.yolo_drowsy_frames > config.DROWSY_FRAMES:
                    alarm_level = 2
                    
                    # Manage SOS escalation
                    if self.drowsy_start_time is None:
                        self.drowsy_start_time = time.time()
                    elif (time.time() - self.drowsy_start_time) > config.SOS_THRESHOLD_SECONDS:
                        self.sos_active = True
            else:
                self.yolo_drowsy_frames = max(0, self.yolo_drowsy_frames - 1)
                if not self.sos_active:
                    self.drowsy_start_time = None
                    
            # If drowsiness alarm is not triggered, let distraction warning persist
            if alarm_level < 2 and attention_required:
                alarm_level = 1
                if self.no_face_frames > config.NO_FACE_LIMIT:
                    status = "DRIVER ABSENT"
                else:
                    status = "DISTRACTED (PITCH)"
            
            # SOS State Actions (Decoupled Observer Notification)
            if self.sos_active:
                status = "SOS ACTIVE"
                alarm_level = 3
                if not self.sos_triggered_once:
                    logger.critical("SOS Protocol Triggered: Driver unresponsive for > 5 seconds.")
                    self._emit_event("SOS_TRIGGERED", {
                        "drowsy_duration": time.time() - (self.drowsy_start_time or time.time())
                    })
                    self.sos_triggered_once = True

        # Acoustic Alarms
        self.trigger_alarm(alarm_level >= 2)
        
        # Calculate Fatigue Score (0-100)
        self.fatigue_score = min(100, int((self.yolo_drowsy_frames / config.DROWSY_FRAMES) * 100))
        
        return InferenceResult(
            telemetry=telemetry,
            status=status,
            alarm_level=alarm_level,
            fatigue_score=self.fatigue_score,
            sos_active=self.sos_active,
            calibration_progress=calibration_progress,
            timestamp=time.time()
        )

    # --- Active Learning Utility ---
    def save_hard_negative(self, frame, yolo_conf, ear_value):
        """Saves current image to dataset for iterative model retraining."""
        if frame is None:
            return
            
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename_base = os.path.join(self.hard_negative_dir, f"error_frame_{timestamp}")
        
        try:
            cv2.imwrite(f"{filename_base}.jpg", frame)
            with open(f"{filename_base}.txt", "w") as f:
                f.write(f"YOLO Conf: {yolo_conf:.3f}\nEAR Value: {ear_value:.3f}\n")
            self.flash_counter = 5
            logger.info(f"Saved hard negative frame for retraining: {filename_base}.jpg")
        except Exception as e:
            logger.error(f"Failed to save hard negative snapshot: {e}")
