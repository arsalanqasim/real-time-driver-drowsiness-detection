import queue
import threading
import time
import cv2
import numpy as np
import config
from core.logger import get_logger
from core.telemetry import InferenceResult, FaceTelemetry
from core.renderer import DMSRenderer

logger = get_logger()

class IngestionThread(threading.Thread):
    """
    Ingests frames asynchronously from the camera as fast as possible,
    keeping only the single most recent frame in the queue to eliminate latency.
    """
    def __init__(self, camera_index: int, width: int, height: int, input_queue: queue.Queue):
        super().__init__(daemon=True, name="IngestionThread")
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.input_queue = input_queue
        self.running = False
        self.cap = None

    def run(self):
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            logger.error(f"Camera index {self.camera_index} could not be opened.")
            self.running = False
            return
            
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        
        self.running = True
        logger.info(f"Frame ingestion started on camera index {self.camera_index}")
        
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.01)
                continue
                
            # Keep only the freshest frame in the queue to prevent latency buildup
            if self.input_queue.full():
                try:
                    self.input_queue.get_nowait()
                except queue.Empty:
                    pass
            try:
                self.input_queue.put_nowait(frame)
            except queue.Full:
                pass
                
        self.cap.release()
        logger.info("Frame ingestion stopped.")

    def stop(self):
        self.running = False


class ProcessingThread(threading.Thread):
    """
    Consumes frames from the input queue, runs computer vision logic,
    coordinates drawing, and updates the shared pipeline state.
    """
    def __init__(self, input_queue: queue.Queue, detector, pipeline):
        super().__init__(daemon=True, name="ProcessingThread")
        self.input_queue = input_queue
        self.detector = detector
        self.pipeline = pipeline
        self.running = False
        self.prev_time = time.time()

    def run(self):
        self.running = True
        logger.info("Processing thread started.")
        
        while self.running:
            try:
                frame = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            
            # 1. Run inference (Pure CV Math)
            result = self.detector.process_frame(frame)
            
            # 2. Update Performance Stats
            curr_time = time.time()
            fps = 1.0 / (curr_time - self.prev_time) if (curr_time - self.prev_time) > 0 else 0.0
            self.prev_time = curr_time
            result.fps = fps
            
            # 3. Handle Rendering/Visualization
            # Render annotations on the raw frame copy.
            # DrowsinessLogic settings are accessed to check if face mesh/axis should be drawn.
            annotated_frame = DMSRenderer.draw(
                frame=frame,
                result=result,
                show_mesh=self.detector.show_mesh,
                show_axis=self.detector.show_axis,
                flash_active=self.detector.flash_counter > 0
            )
            
            # Handle snap/flash decrement
            if self.detector.flash_counter > 0:
                self.detector.flash_counter -= 1
            
            # Convert InferenceResult to dictionary to match UI expectations
            # (which reads thread.latest_data as dict)
            data_dict = {
                "fps": result.fps,
                "ear": result.telemetry.ear,
                "mar": result.telemetry.mar,
                "pitch": result.telemetry.pitch,
                "status": result.status,
                "score": result.fatigue_score,
                "alarm_level": result.alarm_level,
                "sos_active": result.sos_active,
                "yolo_conf": result.telemetry.yolo_conf,
                "calibration_progress": result.calibration_progress
            }
            
            # 4. Update Shared Pipeline State (Locked)
            with self.pipeline.lock:
                self.pipeline.latest_frame = annotated_frame
                self.pipeline.latest_data = data_dict
                
        logger.info("Processing thread stopped.")

    def stop(self):
        self.running = False


class DMSPipeline:
    """
    Main manager that coordinates the Ingestion and Processing threads.
    Implements the same API interface as the original VideoThread for backward compatibility.
    """
    def __init__(self, detector):
        self.detector = detector
        self.lock = threading.Lock()
        
        self.input_queue = queue.Queue(maxsize=1)
        self.latest_frame = None
        self.latest_data = {
            "status": "INITIALIZING",
            "alarm_level": 0,
            "score": 0,
            "fps": 0,
            "ear": 0,
            "mar": 0,
            "calibration_progress": 0.0
        }
        
        self.ingestion_thread = IngestionThread(
            camera_index=config.CAMERA_INDEX,
            width=config.FRAME_WIDTH,
            height=config.FRAME_HEIGHT,
            input_queue=self.input_queue
        )
        self.processing_thread = ProcessingThread(
            input_queue=self.input_queue,
            detector=self.detector,
            pipeline=self
        )

    def start(self):
        logger.info("Starting DMSPipeline...")
        self.ingestion_thread.start()
        self.processing_thread.start()

    def stop(self):
        logger.info("Stopping DMSPipeline...")
        self.ingestion_thread.stop()
        self.processing_thread.stop()
        self.ingestion_thread.join(timeout=1.0)
        self.processing_thread.join(timeout=1.0)
        logger.info("DMSPipeline stopped successfully.")
