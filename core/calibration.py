import numpy as np
from core.logger import get_logger

logger = get_logger()

class CalibrationEngine:
    """
    Manages the startup calibration sequence to dynamically calculate baseline
    facial metrics (EAR, MAR, Head Pose) per driver. This eliminates issues
    caused by unique facial anatomy, camera positioning, and distance.
    """
    def __init__(self, target_frames: int = 150):
        self.target_frames = target_frames
        self.ear_values = []
        self.mar_values = []
        self.pitch_values = []
        self.calibrated = False
        
        # Baselines (Safe initial values)
        self.base_ear = 0.28
        self.base_mar = 0.15
        self.base_pitch = 0.0
        
        # Dynamic Thresholds
        self.ear_threshold = 0.20
        self.mar_threshold = 0.60
        self.pitch_threshold_high = 25.0
        self.pitch_threshold_low = -25.0

    def get_progress(self) -> float:
        """Returns the calibration progress percentage as a float from 0.0 to 1.0."""
        if self.calibrated:
            return 1.0
        if self.target_frames <= 0:
            return 0.0
        return min(len(self.ear_values) / self.target_frames, 1.0)

    def process_frame(self, ear: float, mar: float, pitch: float) -> bool:
        """
        Accumulates metrics for a single frame. Discards frames where the eye is closed
        (to prevent blinks from biasing the baseline open EAR).
        
        Returns:
            bool: True if calibration has just completed on this frame, False otherwise.
        """
        if self.calibrated:
            return False
            
        # Basic blink filtering during calibration
        if len(self.ear_values) > 15:
            running_mean = np.mean(self.ear_values)
            # If user blinks, the EAR drops significantly. Discard this outlier.
            if ear < 0.65 * running_mean:
                logger.debug(f"Calibration: Ignored frame. Filtered blink (EAR={ear:.3f}, Running Mean={running_mean:.3f})")
                return False
                
        self.ear_values.append(ear)
        self.mar_values.append(mar)
        self.pitch_values.append(pitch)
        
        if len(self.ear_values) >= self.target_frames:
            self._finalize_calibration()
            return True
            
        return False

    def _finalize_calibration(self):
        """Computes statistical means and defines dynamic triggers."""
        self.base_ear = float(np.mean(self.ear_values))
        self.base_mar = float(np.mean(self.mar_values))
        self.base_pitch = float(np.mean(self.pitch_values))
        
        # Set dynamic thresholds relative to driver baselines
        # Dynamic EAR is set to 70% of the baseline open eye EAR (within a safety floor/ceiling)
        self.ear_threshold = max(0.16, min(0.24, 0.72 * self.base_ear))
        
        # Dynamic MAR triggers if it goes significantly above normal mouth relaxation
        self.mar_threshold = max(0.50, min(0.75, self.base_mar + 0.45))
        
        # Head pitch deflection (pitching down or up too far from baseline)
        self.pitch_threshold_high = self.base_pitch + 25.0
        self.pitch_threshold_low = self.base_pitch - 25.0
        
        self.calibrated = True
        
        logger.info("--- CALIBRATION SEQUENCE COMPLETE ---")
        logger.info(f"Baseline EAR: {self.base_ear:.3f} | Dynamic Threshold: {self.ear_threshold:.3f}")
        logger.info(f"Baseline MAR: {self.base_mar:.3f} | Dynamic Threshold: {self.mar_threshold:.3f}")
        logger.info(f"Baseline Pitch: {self.base_pitch:.1f} | Window: ({self.pitch_threshold_low:.1f}°, {self.pitch_threshold_high:.1f}°)")

    def reset(self):
        """Resets the calibration engine to force recalibration."""
        self.ear_values.clear()
        self.mar_values.clear()
        self.pitch_values.clear()
        self.calibrated = False
        logger.info("Calibration engine has been reset.")
