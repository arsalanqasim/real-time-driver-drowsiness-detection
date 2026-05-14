import os

# --- Paths ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'best.pt')
ALARM_PATH = os.path.join(BASE_DIR, 'assets', 'wake_up.mp3')
HARD_NEGATIVE_DIR = os.path.join(BASE_DIR, 'dataset', 'hard_negatives')

# --- Detection Thresholds ---
CONF_THRESHOLD = 0.5
MAR_THRESHOLD = 0.6
EAR_THRESHOLD = 0.20
PITCH_THRESHOLD = 25
HEAD_DOWN_TIME = 1.5
DROWSY_FRAMES = 15
NO_FACE_LIMIT = 50 # Increased slightly for robustness
SOS_THRESHOLD_SECONDS = 5.0

# --- Colors (BGR for OpenCV) ---
COLOR_OK = (0, 255, 0)          # Green
COLOR_WARN = (0, 165, 255)      # Orange
COLOR_AMBER = (0, 215, 255)     # Amber/Gold
COLOR_DANGER = (0, 0, 255)      # Red
COLOR_SOS = (0, 0, 255)         # Red (Same as Danger, used for blinking)
COLOR_HUD = (255, 255, 0)       # Cyan/Yellowish
COLOR_LANDMARKS = (0, 255, 0)   # Green

# --- Camera Settings ---
CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
