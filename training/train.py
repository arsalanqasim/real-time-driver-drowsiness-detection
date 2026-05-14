from ultralytics import YOLO
import os

# Ensure we can run from root if called directly (though typically run via main or CLI)
# Add parent dir to path if needed, but relative paths usually assume CWD is root.

def train_model():
    # Load the Small model (better accuracy than Nano)
    print("Loading YOLOv8s (Small) model...")
    # Using relative path assuming script is run from project root
    model_path = 'models/yolov8s.pt' 
    if not os.path.exists(model_path):
        # Fallback to standard if local not found, or let YOLO download
        model_path = 'yolov8s.pt'
        
    model = YOLO(model_path) 

    # Train the model with 'Heavy' augmentations
    # degrees: +/- 15 degrees image rotation (simulates head tilt)
    # hsv_v: Fraction of HSV-Value channel (brightness/exposure) variability
    # mosaic: Image mosaic probability (mixes 4 images)
    print("Starting training with pro-grade augmentations...")
    
    model.train(
        data='data.yaml',           # relative to project root
        epochs=50,                  # Adjustable
        imgsz=640,
        batch=16,
        name='yolov8s_drowsy_pro',  # Custom name for the run
        
        # --- Heavy Augmentations ---
        degrees=15.0,
        hsv_v=0.4,
        mosaic=1.0,
        
        # Optional: Add more robustness
        fliplr=0.5,                 # Flip left-right (faces are symmetric)
    )
    
    print("Training Complete. Model saved in runs/detect/yolov8s_drowsy_pro")

if __name__ == '__main__':
    train_model()
