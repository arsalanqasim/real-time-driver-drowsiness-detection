import pytest
import numpy as np
from core.calibration import CalibrationEngine
from core.telemetry import FaceTelemetry, InferenceResult

class MockLandmark:
    def __init__(self, x, y, z=0.0):
        self.x = x
        self.y = y
        self.z = z

# Test Calibration Engine
def test_calibration_progress():
    engine = CalibrationEngine(target_frames=10)
    assert engine.get_progress() == 0.0
    
    # Process 5 frames
    for _ in range(5):
        engine.process_frame(ear=0.3, mar=0.15, pitch=0.0)
    assert engine.get_progress() == 0.5
    assert not engine.calibrated
    
    # Process remaining 5 frames
    for i in range(5):
        engine.process_frame(ear=0.3, mar=0.15, pitch=0.0)
    assert engine.get_progress() == 1.0
    assert engine.calibrated

def test_calibration_outlier_filtering():
    engine = CalibrationEngine(target_frames=20)
    # Collect some stable frames first
    for _ in range(16):
        engine.process_frame(ear=0.3, mar=0.15, pitch=0.0)
        
    # Introduce a blink outlier (EAR = 0.1)
    # Since 0.1 < 0.65 * 0.3 (0.195), it should be filtered out
    blink_processed = engine.process_frame(ear=0.1, mar=0.15, pitch=0.0)
    assert not blink_processed
    assert len(engine.ear_values) == 16  # Should not be appended

def test_calibration_threshold_calculation():
    engine = CalibrationEngine(target_frames=10)
    for _ in range(10):
        engine.process_frame(ear=0.30, mar=0.10, pitch=5.0)
        
    assert engine.calibrated
    # Base EAR should be exactly 0.30
    assert pytest.approx(engine.base_ear) == 0.30
    # EAR Threshold should be 72% of baseline: 0.30 * 0.72 = 0.216
    assert pytest.approx(engine.ear_threshold) == 0.216
    
    # Base MAR should be 0.10. Threshold is base_mar + 0.45 = 0.55
    assert pytest.approx(engine.mar_threshold) == 0.55
    
    # Pitch threshold high = base_pitch + 25 = 30.0
    assert engine.pitch_threshold_high == 30.0
    # Pitch threshold low = base_pitch - 25 = -20.0
    assert engine.pitch_threshold_low == -20.0

# Test Telemetry Dataclass Structures
def test_telemetry_structure():
    telemetry = FaceTelemetry(
        face_detected=True,
        ear=0.25,
        mar=0.12,
        pitch=2.0,
        yolo_conf=0.85,
        yolo_drowsy=True
    )
    
    result = InferenceResult(
        telemetry=telemetry,
        status="DROWSY (YOLO)",
        alarm_level=2,
        fatigue_score=100
    )
    
    assert result.telemetry.face_detected
    assert result.telemetry.ear == 0.25
    assert result.status == "DROWSY (YOLO)"
    assert result.alarm_level == 2
    assert result.fatigue_score == 100
