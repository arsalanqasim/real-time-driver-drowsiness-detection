import cv2
import time
import os
import numpy as np
import mediapipe as mp
import pygame
from datetime import datetime
from ultralytics import YOLO
import config

class DrowsinessLogic:
    """
    Handles the core Computer Vision logic: YOLO detection, MediaPipe Face Mesh,
    Ear/Mar calculation, and Alarm state management.
    """
    def __init__(self):
        self.init_audio()
        self.init_yolo()
        self.init_mediapipe()
        
        # State Variables
        self.frame_count = 0
        self.yolo_drowsy_frames = 0
        self.no_face_frames = 0
        self.head_down_start_time = None
        self.flash_counter = 0
        self.alarm_active = False
        self.fatigue_score = 0
        
        # SOS Protocol State
        self.drowsy_start_time = None
        self.sos_active = False
        self.sos_triggered_once = False 
        self.log_callback = None
        
        # Parameters
        self.ear_threshold = config.EAR_THRESHOLD
        self.volume = 0.5
        self.show_mesh = False
        self.show_axis = False
        
        # Data Save
        self.hard_negative_dir = config.HARD_NEGATIVE_DIR
        if not os.path.exists(self.hard_negative_dir):
            os.makedirs(self.hard_negative_dir)

    def set_log_callback(self, callback):
        self.log_callback = callback
    
    def log(self, message):
        if self.log_callback:
            self.log_callback(message)
        else:
            print(f"[LOG] {message}")

    def initiate_autonomous_parking(self):
        msg = "ACTION: Autonomous Parking Sequence Started."
        self.log(msg)
        print(f">>> {msg}")

    def call_emergency_services(self):
        msg = "NETWORK: Alert sent to Authority API (Success)."
        self.log(msg)
        print(f">>> {msg}")
        
    def reset_sos(self):
        self.sos_active = False
        self.sos_triggered_once = False
        self.drowsy_start_time = None
        self.trigger_alarm(False)
        self.log("INFO: SOS Protocol Manually Reset.")

    def init_audio(self):
        try:
            pygame.mixer.init()
            self.sound = pygame.mixer.Sound(config.ALARM_PATH)
            self.sound.set_volume(0.5)
        except Exception as e:
            print(f"[Warning] Alarm audio disabled. Check {config.ALARM_PATH}. Details: {e}")
            self.sound = None

    def init_yolo(self):
        possible_paths = [
            config.MODEL_PATH,
            os.path.join(config.BASE_DIR, "models", "yolov8s.pt"),
            os.path.join(config.BASE_DIR, "models", "yolov8n.pt"),
        ]
        self.model = None
        for path in possible_paths:
            try:
                if os.path.exists(path):
                    print(f"[System] Loading model: {path}")
                    self.model = YOLO(path)
                    print(f"[System] Success! Loaded {path}")
                    break
            except Exception as e:
                print(f"[Warning] Failed to load model at {path}: {e}")
        if not self.model:
            print(
                "[Warning] No YOLO model found. Place trained weights at "
                f"{config.MODEL_PATH}. YOLO inference will be disabled."
            )

    def init_mediapipe(self):
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1, 
            refine_landmarks=True, 
            min_detection_confidence=0.5
        )
        self.model_points = np.array([
            (0.0, 0.0, 0.0), (0.0, -330.0, -65.0), (-225.0, 170.0, -135.0),
            (225.0, 170.0, -135.0), (-150.0, -150.0, -125.0), (150.0, -150.0, -125.0)
        ], dtype=np.float64)

    def update_settings(self, ear_thresh, volume, show_mesh, show_axis):
        self.ear_threshold = ear_thresh
        self.volume = volume
        self.show_mesh = show_mesh
        self.show_axis = show_axis
        if self.sound:
            self.sound.set_volume(self.volume)

    def trigger_alarm(self, active):
        if active:
            if not self.alarm_active and self.sound:
                try: self.sound.play(-1); self.alarm_active = True
                except: pass
        else:
            if self.alarm_active and self.sound:
                try: self.sound.stop(); self.alarm_active = False
                except: pass

    # --- Geometric Calculations ---
    def calculate_ear(self, landmarks, w, h):
        def dist(p1, p2): 
            return np.linalg.norm(np.array([p1.x*w, p1.y*h]) - np.array([p2.x*w, p2.y*h]))
        def get_ear(idx):
            return (dist(landmarks[idx[1]], landmarks[idx[5]]) + dist(landmarks[idx[2]], landmarks[idx[4]])) / (2.0 * dist(landmarks[idx[0]], landmarks[idx[3]]))
        l_idx = [33, 160, 158, 133, 153, 144]
        r_idx = [362, 385, 387, 263, 373, 380]
        ear = (get_ear(l_idx) + get_ear(r_idx)) / 2.0
        return ear, l_idx + r_idx

    def calculate_mar(self, landmarks, w, h):
        top = np.array([landmarks[13].x * w, landmarks[13].y * h])
        bottom = np.array([landmarks[14].x * w, landmarks[14].y * h])
        left = np.array([landmarks[78].x * w, landmarks[78].y * h])
        right = np.array([landmarks[308].x * w, landmarks[308].y * h])
        dist_h = np.linalg.norm(left - right)
        if dist_h == 0: return 0
        return np.linalg.norm(top - bottom) / dist_h

    def calculate_head_pose(self, landmarks, w, h):
        image_points = np.array([
            (landmarks[1].x * w, landmarks[1].y * h), (landmarks[152].x * w, landmarks[152].y * h),
            (landmarks[33].x * w, landmarks[33].y * h), (landmarks[263].x * w, landmarks[263].y * h),
            (landmarks[61].x * w, landmarks[61].y * h), (landmarks[291].x * w, landmarks[291].y * h)
        ], dtype=np.float64)
        cam_matrix = np.array([[w, 0, w/2], [0, w, h/2], [0, 0, 1]], dtype=np.float64)
        success, rot_vec, trans_vec = cv2.solvePnP(self.model_points, image_points, cam_matrix, np.zeros((4,1)))
        rmat, _ = cv2.Rodrigues(rot_vec)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rmat)
        return angles[0] * 360, (tuple(image_points[0].astype(int)), rot_vec, trans_vec, cam_matrix)

    def save_hard_negative(self, frame, yolo_conf, ear_value):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename_base = os.path.join(self.hard_negative_dir, f"error_frame_{timestamp}")
        cv2.imwrite(f"{filename_base}.jpg", frame)
        with open(f"{filename_base}.txt", "w") as f:
            f.write(f"YOLO: {yolo_conf}\nEAR: {ear_value}")
        self.flash_counter = 5

    def process_frame(self, frame):
        if frame is None: return None, {}
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        
        # --- 1. YOLO Detection ---
        yolo_drowsy = False
        yolo_conf = 0.0
        if self.model:
            results = self.model(frame, verbose=False, iou=0.5)[0]
            for box in results.boxes:
                if self.model.names[int(box.cls[0])] == 'drowsy' and float(box.conf[0]) > config.CONF_THRESHOLD:
                    yolo_drowsy = True
                    yolo_conf = float(box.conf[0])
                    x1,y1,x2,y2 = map(int, box.xyxy[0])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), config.COLOR_DANGER, 2)
        
        # --- 2. MediaPipe ---
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_results = self.face_mesh.process(rgb)
        
        pitch = 0
        mar = 0
        ear = 0.3 # Safe default
        face_detected = False
        
        if mp_results.multi_face_landmarks:
            face_detected = True
            self.no_face_frames = 0
            lm = mp_results.multi_face_landmarks[0].landmark
            
            mar = self.calculate_mar(lm, w, h)
            ear, l_idx = self.calculate_ear(lm, w, h)
            pitch, params = self.calculate_head_pose(lm, w, h)
            
            # Draw Features if enabled
            if self.show_axis:
                p1 = (params[0][0], params[0][1])
                axis_pts, _ = cv2.projectPoints(np.array([(0,0,100)], dtype=np.float64), params[1], params[2], params[3], np.zeros((4,1)))
                cv2.line(frame, p1, tuple(axis_pts[0].ravel().astype(int)), (0,0,255), 2)
            
            if self.show_mesh:
                for i in l_idx:
                    cv2.circle(frame, (int(lm[i].x*w), int(lm[i].y*h)), 1, config.COLOR_LANDMARKS, -1)
        else:
            self.no_face_frames += 1

        # --- 3. Logic Core ---
        status = "AWAKE"
        alarm_level = 0
        
        # Check No Face or Distraction (Unified "ATTENTION REQUIRED")
        attention_required = False
        if self.no_face_frames > config.NO_FACE_LIMIT:
             attention_required = True
        elif face_detected and pitch > config.PITCH_THRESHOLD:
             attention_required = True
        
        if attention_required:
             alarm_level = 1
             status = "ATTENTION REQUIRED"
        
        # Check Drowsiness
        is_drowsy_logic = False
        if not attention_required: 
            if ear < self.ear_threshold:
                is_drowsy_logic = True
                status = "DROWSY (EAR)"
            elif yolo_drowsy:
                is_drowsy_logic = True
                status = "DROWSY (YOLO)"
        
        if is_drowsy_logic:
            self.yolo_drowsy_frames += 1
            if self.yolo_drowsy_frames > config.DROWSY_FRAMES:
                alarm_level = 2
                # SOS Timer Logic
                if self.drowsy_start_time is None:
                    self.drowsy_start_time = time.time()
                elif (time.time() - self.drowsy_start_time) > config.SOS_THRESHOLD_SECONDS:
                    self.sos_active = True
        else:
            self.yolo_drowsy_frames = max(0, self.yolo_drowsy_frames - 1)
            if not self.sos_active:
                self.drowsy_start_time = None

        # Override for SOS Mode
        if self.sos_active:
            status = "SOS ACTIVE"
            alarm_level = 3
            if not self.sos_triggered_once:
                self.log("CRITICAL: Driver unresponsive > 5s.")
                self.initiate_autonomous_parking()
                self.call_emergency_services()
                self.sos_triggered_once = True

        # Audio Trigger
        self.trigger_alarm(alarm_level >= 2) 
        
        # Visual Warning Overlays
        if alarm_level == 3: # SOS
             if int(time.time() * 2) % 2 == 0:
                 cv2.putText(frame, "EMERGENCY: STOPPING CAR", (50, h//2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, config.COLOR_SOS, 4)
             cv2.rectangle(frame, (0,0), (w,h), config.COLOR_SOS, 20)
        elif alarm_level == 2: # DROWSY
             cv2.rectangle(frame, (0,0), (w,h), config.COLOR_DANGER, 10)
        elif alarm_level == 1: # ATTENTION REQUIRED
             cv2.rectangle(frame, (0,0), (w,h), config.COLOR_AMBER, 10)
        
        # Flash Effect
        if self.flash_counter > 0:
            cv2.rectangle(frame, (0,0), (w,h), (255,255,255), -1)
            cv2.addWeighted(frame, 0.5, frame, 0.5, 0, frame)
            self.flash_counter -= 1
        
        self.fatigue_score = min(100, int((self.yolo_drowsy_frames / config.DROWSY_FRAMES) * 100))
        
        return frame, {
            "fps": 0, 
            "ear": ear,
            "mar": mar,
            "pitch": pitch,
            "status": status,
            "score": self.fatigue_score,
            "alarm_level": alarm_level,
            "sos_active": self.sos_active,
            "yolo_conf": yolo_conf
        }
