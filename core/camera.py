import threading
import cv2
import time
import config

class VideoThread(threading.Thread):
    def __init__(self, logic_instance):
        super().__init__()
        self.logic = logic_instance
        self.running = False
        self.capture = cv2.VideoCapture(config.CAMERA_INDEX)
        if self.capture.isOpened():
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, config.FRAME_WIDTH)
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        else:
            print(f"[Error] Camera index {config.CAMERA_INDEX} is not available.")
        
        self.latest_frame = None
        self.latest_data = {
            "status": "CAMERA UNAVAILABLE",
            "alarm_level": 1,
            "score": 0,
            "fps": 0,
            "ear": 0,
            "mar": 0,
        }
        self.lock = threading.Lock()
        
        self.prev_time = time.time()

    def run(self):
        self.running = True
        if not self.capture.isOpened():
            self.running = False
            return

        while self.running:
            ret, frame = self.capture.read()
            if not ret:
                time.sleep(0.05)
                continue
            
            # Process logic
            processed_frame, data = self.logic.process_frame(frame)
            
            # FPS
            curr_time = time.time()
            fps = 1 / (curr_time - self.prev_time) if (curr_time - self.prev_time) > 0 else 0
            self.prev_time = curr_time
            data["fps"] = fps
            
            # Update Shared State
            with self.lock:
                self.latest_frame = processed_frame
                self.latest_data = data
            
    def stop(self):
        self.running = False
        if self.capture.isOpened():
            self.capture.release()
