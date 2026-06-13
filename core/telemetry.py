from dataclasses import dataclass, field
from typing import Optional, List, Tuple
import numpy as np

@dataclass
class FaceTelemetry:
    """
    Data class representing structured telemetry of the driver's face metrics
    extracted during a single video frame inference.
    """
    face_detected: bool = False
    ear: float = 0.0
    mar: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    yolo_conf: float = 0.0
    yolo_drowsy: bool = False
    
    # Store landmarks for optional drawing in the UI layer
    landmarks: Optional[List[Tuple[float, float]]] = None

@dataclass
class InferenceResult:
    """
    Data class representing the overall system decision, metrics, and state.
    """
    telemetry: FaceTelemetry
    status: str = "INITIALIZING"
    alarm_level: int = 0  # 0: OK, 1: Attention, 2: Drowsy Alert, 3: SOS Active
    fatigue_score: int = 0
    fps: float = 0.0
    sos_active: bool = False
    calibration_progress: float = 0.0  # 0.0 to 1.0 representing calibration completion
    timestamp: float = 0.0
