import os
from ultralytics import YOLO
from core.logger import get_logger

logger = get_logger()

def export_model():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(base_dir, 'models', 'best.pt')
    
    if not os.path.exists(model_path):
        logger.error(f"Trained model not found at {model_path}. Cannot export to ONNX.")
        # Fall back to checking other models in models/
        fallback_models = ['yolov8n.pt', 'yolov8s.pt', 'yolo11n.pt']
        for fm in fallback_models:
            path = os.path.join(base_dir, 'models', fm)
            if os.path.exists(path):
                logger.info(f"Using fallback model {path} for ONNX export.")
                model_path = path
                break
        else:
            logger.error("No fallback models found in models/. Export aborted.")
            return

    logger.info(f"Loading YOLO model from {model_path} for ONNX export...")
    try:
        model = YOLO(model_path)
        # Export the model to ONNX format
        # dynamic=True: dynamic input shapes (batch, height, width)
        # opset=12: compatible with standard ONNX Runtime
        logger.info("Exporting to ONNX format (dynamic=True, opset=12)...")
        onnx_file = model.export(format='onnx', dynamic=True, opset=12)
        logger.info(f"Export successful! ONNX model saved at: {onnx_file}")
    except Exception as e:
        logger.exception(f"Failed to export model to ONNX: {e}")

if __name__ == '__main__':
    export_model()
