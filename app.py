# Import path fix before any other imports
import sys
import os
current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.append(current_dir)

# Custom path fix for PosixPath issue
import torch
import pathlib
import pickle  # <-- IMPORT STANDARD PICKLE MODULE
import logging # Add logging for the patch itself

# Configure logging specifically for the patch if needed, or use the main logger
patch_logger = logging.getLogger(__name__ + "_patch") # Use a specific logger name
# Make sure your main logging is configured before this if using __name__
# logging.basicConfig(level=logging.INFO) # Ensure basicConfig is called somewhere

# Store the original torch.load function
original_torch_load = torch.load

# Define the custom unpickler using the standard pickle module's Unpickler
class PathFixingUnpickler(pickle.Unpickler): # <-- INHERIT FROM pickle.Unpickler
    """
    Custom Unpickler that maps PosixPath to WindowsPath when running on Windows.
    """
    def find_class(self, module, name):
        # Check if the class being loaded is pathlib.PosixPath
        if module == 'pathlib' and name == 'PosixPath':
            # If we are on Windows (os.name == 'nt'), substitute WindowsPath
            if os.name == 'nt':
                patch_logger.debug("Patching pathlib.PosixPath -> pathlib.WindowsPath")
                return pathlib.WindowsPath
            # If not on Windows, load PosixPath as usual
            else:
                 return pathlib.PosixPath # Or super().find_class(module, name)
        try:
            # For all other classes, fallback to the default behavior
            return super().find_class(module, name)
        except Exception as e:
             patch_logger.error(f"Error finding class {module}.{name} in PathFixingUnpickler: {e}", exc_info=True)
             raise # Re-raise the exception

def patched_torch_load(*args, **kwargs):
    """
    Patched version of torch.load that intercepts calls to use PathFixingUnpickler
    when appropriate (loading from file streams on Windows, not using weights_only).
    """
    patch_logger.debug(f"Patched torch.load called. args: {len(args)}, kwargs keys: {list(kwargs.keys())}")

    # Determine if patching is needed and possible for this call
    needs_patching = False
    # Patching is primarily needed when loading pickled objects from file streams/buffers
    # The 'weights_only' argument typically bypasses complex unpickling.
    if not kwargs.get('weights_only', False):
        # Check if the first argument is a file-like object (has a 'read' method)
        if len(args) > 0 and hasattr(args[0], 'read'):
             needs_patching = True
        # Note: Loading directly from a path string might behave differently
        # depending on the torch version, but patching stream loading is common.

    if needs_patching and os.name == 'nt': # Only apply patch logic if needed and on Windows
        patch_logger.info("Applying PosixPath patch for torch.load on Windows.")

        # Tell torch.load to use the standard 'pickle' module.
        # This allows our 'Unpickler' class in pickle_load_args to be found.
        # Avoid overriding if the user explicitly provided a different pickle module.
        if 'pickle_module' not in kwargs:
            kwargs['pickle_module'] = pickle # <-- SET TO STANDARD PICKLE
            patch_logger.debug("Set pickle_module to standard pickle.")
        elif kwargs['pickle_module'] != pickle:
            patch_logger.warning(
                "torch.load called with custom pickle_module (%s). "
                "PathFixingUnpickler may not be used.", kwargs['pickle_module']
            )

        # Inject our custom Unpickler class via pickle_load_args
        # Only do this if we are actually using the standard pickle module
        if kwargs.get('pickle_module') == pickle:
            if 'pickle_load_args' not in kwargs:
                kwargs['pickle_load_args'] = {}
            # Add or update the 'Unpickler' key
            kwargs['pickle_load_args']['Unpickler'] = PathFixingUnpickler
            patch_logger.debug("Injected PathFixingUnpickler into pickle_load_args.")

    else:
        # Log why patching is skipped
        if not needs_patching:
            reason = "'weights_only=True'" if kwargs.get('weights_only') else "not loading from file stream"
            patch_logger.debug(f"Skipping PosixPath patch: {reason}.")
        elif os.name != 'nt':
            patch_logger.debug("Skipping PosixPath patch: Not running on Windows.")

    # Call the original torch.load function with the (potentially modified) arguments
    try:
        return original_torch_load(*args, **kwargs)
    except Exception as e:
        patch_logger.error(f"Error during the call to original torch.load: {e}", exc_info=True)
        raise # Re-raise after logging

# CRITICAL: Replace the global torch.load with our patched version
torch.load = patched_torch_load
patch_logger.info("torch.load() has been patched for PosixPath compatibility.")

# ----- END OF PATCH CODE -----


# app.py - main imports
from fastapi import FastAPI, WebSocket, UploadFile, File, HTTPException, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import uvicorn
import cv2
import numpy as np
import face_recognition
import time
import json
import asyncio
from typing import List, Dict, Union, Optional
from pydantic import BaseModel
import logging
from io import BytesIO
from typing import List, Dict, Union, Optional, Tuple # <-- Add Tuple here
# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Initialize FastAPI
app = FastAPI(title="Advanced CCTV API")

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Adjust in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Model Loading ---
MODEL_PATH = "./best.pt"
yolo_model = None
class_names = {0: 'robbery', 1: 'fighting', 2: 'burglary', 3: 'person'} # Default/Fallback
conf_threshold = 0.5
iou_threshold = 0.45
onnx_model_path = MODEL_PATH.replace('.pt', '.onnx') # Define ONNX path
opencv_dnn_net = None # Hold OpenCV DNN net globally if loaded

def load_yolov5_model_pytorch(model_path):
    """Loads YOLOv5 model using PyTorch."""
    global yolo_model, class_names
    try:
        # Load model with our patched torch.load
        # Ensure map_location is set, especially if trained on GPU and running on CPU
        model_content = torch.load(model_path, map_location=torch.device('cpu'))

        # Extract model - Handles various checkpoint formats
        if isinstance(model_content, dict):
            # Common keys: 'model' (often a DetectMultiBackend instance), 'state_dict'
            model = model_content.get('model', model_content.get('state_dict'))
            if model is None:
                 # If neither key is found, maybe the dict itself is the state_dict
                 # This requires knowing the model architecture to instantiate it first.
                 # For simplicity, we'll assume 'model' or the raw object is present.
                 # If loading a state_dict, you need to create the model architecture first:
                 # model_arch = YourModelArchitecture()
                 # model_arch.load_state_dict(model_content)
                 # model = model_arch
                 raise ValueError("Could not find model or state_dict in the loaded file.")
            elif isinstance(model, torch.nn.Module): # Check if it's an actual model/module
                 pass # Model directly found
            else:
                 # It might be a state dict, but we need the architecture.
                 # For now, let's error if it's not a Module.
                 raise TypeError("Loaded 'model' or 'state_dict' is not a torch.nn.Module.")

        elif isinstance(model_content, torch.nn.Module):
            model = model_content # The loaded object is the model itself
        else:
            raise TypeError(f"Unsupported model format loaded from {model_path}")

        # Ensure the model has the necessary methods/attributes
        if not hasattr(model, 'eval') or not callable(model.eval):
             raise AttributeError("Loaded model does not have an 'eval' method.")
        if not hasattr(model, '__call__'):
             raise AttributeError("Loaded model is not callable for inference.")

        # Check for Autoshape or DetectMultiBackend wrappers which simplify inference
        if hasattr(model, 'model'):
             # Often the actual inference model is nested, e.g., in DetectMultiBackend
             # Check if the inner model is the one we should use
             if hasattr(model.model, 'eval') and callable(model.model.eval):
                  # Prefer the inner model if it seems valid
                  pass # Keep using the outer model wrapper as it might handle preprocessing
             # else: stick with the outer model

        model.eval() # Set model to evaluation mode

        # Get class names - handle different ways they might be stored
        if hasattr(model, 'names'):
             loaded_class_names = model.names
        elif isinstance(model_content, dict) and 'names' in model_content:
             loaded_class_names = model_content['names']
        else:
             logger.warning("Class names not found in the model file. Using default/fallback.")
             loaded_class_names = class_names # Use default

        # Ensure class_names is a dict {int: str}
        if isinstance(loaded_class_names, list):
             class_names = {i: name for i, name in enumerate(loaded_class_names)}
        elif isinstance(loaded_class_names, dict):
             # Check if keys are integers
             if all(isinstance(k, int) for k in loaded_class_names.keys()):
                  class_names = loaded_class_names
             else:
                  logger.warning("Model class names dict has non-integer keys. Using default.")
                  class_names = class_names # Use default
        else:
             logger.warning(f"Unexpected format for class names: {type(loaded_class_names)}. Using default.")
             class_names = class_names # Use default

        yolo_model = model # Assign to global variable
        logger.info(f"Successfully loaded YOLOv5 model from PyTorch file with classes: {class_names}")
        return True

    except ImportError as e:
         logger.error(f"ImportError loading YOLOv5 model: {e}. Ensure PyTorch and dependencies are installed correctly.")
         yolo_model = None
         return False
    except FileNotFoundError:
        logger.error(f"Model file not found: {model_path}")
        yolo_model = None
        return False
    except Exception as e:
        logger.error(f"Error loading YOLOv5 model via PyTorch: {e}", exc_info=True) # Log full traceback
        yolo_model = None
        return False

def load_yolov5_model_onnx(onnx_path):
    """Loads model using OpenCV DNN from ONNX file."""
    global opencv_dnn_net, class_names # Allow modification of global net
    if not os.path.exists(onnx_path):
        logger.warning(f"ONNX model file not found: {onnx_path}. OpenCV DNN fallback unavailable.")
        return False
    try:
        opencv_dnn_net = cv2.dnn.readNetFromONNX(onnx_path)
        # Try setting preferable backend and target (optional, might speed up)
        # opencv_dnn_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_CUDA) # If CUDA available
        # opencv_dnn_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CUDA) # If CUDA available
        # opencv_dnn_net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        # opencv_dnn_net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        logger.info(f"Successfully loaded YOLOv5 model from ONNX file: {onnx_path}")
        # Note: Class names should ideally be loaded from the PyTorch model
        # or stored separately if only using ONNX. We assume they were loaded before.
        return True
    except cv2.error as e:
         logger.error(f"OpenCV Error loading ONNX model: {e}. Check OpenCV version and ONNX file compatibility.")
         opencv_dnn_net = None
         return False
    except Exception as e:
        logger.error(f"Error loading ONNX model via OpenCV DNN: {e}", exc_info=True)
        opencv_dnn_net = None
        return False

# Attempt to load models
pytorch_loaded = load_yolov5_model_pytorch(MODEL_PATH)
onnx_loaded = False
if not pytorch_loaded:
    logger.warning("PyTorch model loading failed. Attempting to load ONNX model via OpenCV DNN.")
    onnx_loaded = load_yolov5_model_onnx(onnx_model_path)
    if not onnx_loaded:
         logger.error("FATAL: Could not load model using PyTorch or OpenCV DNN. Detection will not work.")
         # Depending on requirements, you might exit here or continue without detection.
else:
     # Optionally, still try loading ONNX for potential fallback or comparison
     # onnx_loaded = load_yolov5_model_onnx(onnx_model_path)
     pass


# --- Face Recognition Loading ---
known_face_encodings = []
known_face_names = []
KNOWN_FACES_DIR = "known_faces"

def load_known_faces():
    global known_face_encodings, known_face_names
    known_face_encodings = []
    known_face_names = []
    if os.path.exists(KNOWN_FACES_DIR):
        logger.info(f"Loading known faces from: {KNOWN_FACES_DIR}")
        for filename in os.listdir(KNOWN_FACES_DIR):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(KNOWN_FACES_DIR, filename)
                name = os.path.splitext(filename)[0]
                try:
                    image = face_recognition.load_image_file(img_path)
                    # Use CNN model for higher accuracy if GPU available and dlib compiled with CUDA
                    # face_locations = face_recognition.face_locations(image, model='cnn')
                    # Default HOG model is faster but less accurate
                    face_locations = face_recognition.face_locations(image)

                    if not face_locations:
                        logger.warning(f"No face found in {filename}. Skipping.")
                        continue
                    if len(face_locations) > 1:
                         logger.warning(f"Multiple faces found in {filename}. Using the first one for {name}.")

                    # Use large model for potentially better recognition
                    face_encodings = face_recognition.face_encodings(image, known_face_locations=face_locations, num_jitters=5, model='large')

                    if face_encodings:
                        known_face_encodings.append(face_encodings[0])
                        known_face_names.append(name)
                        logger.info(f"Loaded face: {name}")
                    else:
                        logger.warning(f"Could not encode face found in {filename}. Skipping.")
                except FileNotFoundError:
                     logger.error(f"Image file not found for face: {img_path}. Skipping.")
                except Exception as e:
                    logger.error(f"Error loading face {filename}: {e}", exc_info=True)
    else:
        logger.warning(f"Known faces directory '{KNOWN_FACES_DIR}' not found. Creating directory.")
        try:
             os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
        except OSError as e:
             logger.error(f"Could not create known faces directory: {e}")

load_known_faces() # Load faces on startup

# --- Pydantic Models ---
class DetectionResult(BaseModel):
    class_name: str
    confidence: float
    box: List[int]  # [x_min, y_min, x_max, y_max] - Standard format
    # center: List[int]  # [x, y] # Can be calculated if needed, removed for simplicity

class FaceResult(BaseModel):
    name: str
    box: List[int]  # [top, right, bottom, left] - face_recognition format
    confidence: Optional[float] = None # Confidence of the match (0 to 1)

class FrameResult(BaseModel):
    frame_id: int
    timestamp: float
    detections: List[DetectionResult]
    faces: List[FaceResult]
    alerts: List[str]

# --- Helper Functions ---
def get_alerts(detections: List[DetectionResult]) -> List[str]:
    """Generate alerts based on high-confidence detections"""
    alerts = set() # Use a set to avoid duplicate alert types
    alert_threshold = 0.6 # Only trigger alerts for higher confidence detections

    for d in detections:
        if d.confidence >= alert_threshold:
            if d.class_name == "robbery":
                alerts.add("ALERT: Potential robbery detected!")
            elif d.class_name == "fighting":
                alerts.add("ALERT: Potential fighting/riot detected!")
            elif d.class_name == "burglary":
                alerts.add("ALERT: Potential burglary detected!")
    return list(alerts)

def run_pytorch_inference(model, frame):
    """Run YOLOv5 inference using the PyTorch model."""
    detections = []
    try:
        # Model is expected to handle preprocessing if it's a common YOLOv5 wrapper
        # Or, preprocess manually if needed:
        # img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) # YOLO typically uses RGB
        # img = letterbox(img, new_shape=(640, 640))[0] # Example using a hypothetical letterbox function
        # img = img.transpose((2, 0, 1))[::-1]  # HWC to CHW, BGR to RGB (if not done above)
        # img = np.ascontiguousarray(img)
        # img = torch.from_numpy(img).to(model.device) # Move to model's device
        # img = img.float() / 255.0  # Normalize
        # if img.ndimension() == 3:
        #     img = img.unsqueeze(0) # Add batch dim

        # Simpler approach assuming model handles it (like DetectMultiBackend):
        results = model(frame) # Pass the raw frame (or RGB version)

        # Process results - Adjust based on the actual output format of your model/wrapper
        # Assuming 'results.xyxy[0]' format common in YOLOv5 repos
        if hasattr(results, 'xyxy'):
             preds = results.xyxy[0].cpu().numpy() # Get predictions for the first image in batch
             for *xyxy, conf, cls_idx in preds:
                 if conf >= conf_threshold: # Apply confidence threshold
                      x1, y1, x2, y2 = map(int, xyxy)
                      cls_id = int(cls_idx)
                      class_name = class_names.get(cls_id, f"unknown_class_{cls_id}")

                      detections.append(DetectionResult(
                          class_name=class_name,
                          confidence=float(conf),
                          box=[x1, y1, x2, y2] # Use x_min, y_min, x_max, y_max
                      ))
        else:
             # Add handling for other potential output formats if needed
             logger.warning("Unexpected model output format. Cannot parse detections.")

    except Exception as e:
        logger.error(f"Error during PyTorch inference: {e}", exc_info=True)
    return detections

def run_opencv_dnn_inference(net, frame):
    """Run inference using the OpenCV DNN loaded ONNX model."""
    detections = []
    if net is None:
        return detections

    try:
        height, width = frame.shape[:2]
        # YOLOv5 typical input size
        input_size = (640, 640)

        # Create blob from image
        blob = cv2.dnn.blobFromImage(frame, 1/255.0, input_size, swapRB=True, crop=False)

        # Set the input and perform inference
        net.setInput(blob)
        # Output layer names might be needed for some models, but often can be inferred
        # layer_names = net.getLayerNames()
        # output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers().flatten()]
        # outputs = net.forward(output_layers)
        outputs = net.forward() # Try without specifying output layers first

        # Process outputs (YOLOv5 format typically [batch, num_detections, 5+num_classes])
        # The exact parsing depends heavily on how the ONNX model was exported.
        # This is a common interpretation for models exported with standard tools.
        output_data = outputs[0] # Assuming first output contains detections
        rows = output_data.shape[0]

        boxes = []
        confidences = []
        class_ids = []

        for r in range(rows):
            row = output_data[r]
            confidence = row[4]
            if confidence >= conf_threshold:
                scores = row[5:] # Class scores start from index 5
                class_id = np.argmax(scores)
                class_score = scores[class_id]

                # Combine object confidence with class score
                # detection_confidence = confidence * class_score
                detection_confidence = confidence # Or just use object confidence

                if detection_confidence >= conf_threshold:
                    # Bbox coordinates are center_x, center_y, width, height (normalized)
                    cx, cy, w, h = row[:4]
                    x = int((cx - w / 2) * width)
                    y = int((cy - h / 2) * height)
                    box_w = int(w * width)
                    box_h = int(h * height)

                    boxes.append([x, y, box_w, box_h]) # OpenCV NMSBoxes expects [x, y, w, h]
                    confidences.append(float(detection_confidence))
                    class_ids.append(class_id)

        # Apply Non-Maximum Suppression
        indices = cv2.dnn.NMSBoxes(boxes, confidences, conf_threshold, iou_threshold)

        for i in indices:
            # i = i[0] # NMSBoxes can return a 2D array in some OpenCV versions
            box = boxes[i]
            x, y, w, h = box[0], box[1], box[2], box[3]
            class_id = class_ids[i]
            class_name = class_names.get(class_id, f"unknown_class_{class_id}")

            detections.append(DetectionResult(
                class_name=class_name,
                confidence=confidences[i],
                box=[x, y, x + w, y + h] # Convert to x_min, y_min, x_max, y_max
            ))

    except Exception as e:
        logger.error(f"Error during OpenCV DNN inference: {e}", exc_info=True)
    return detections


def draw_detections(frame, detections: List[DetectionResult]):
    """Draws detection boxes and labels on the frame."""
    for det in detections:
        x1, y1, x2, y2 = det.box
        label = f"{det.class_name} {det.confidence:.2f}"

        # Determine color based on class
        color = (0, 255, 0)  # Default green
        if det.class_name == "robbery": color = (0, 0, 255) # Red
        elif det.class_name == "fighting": color = (0, 165, 255) # Orange
        elif det.class_name == "burglary": color = (255, 0, 0) # Blue

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw label background
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        label_y = max(y1, text_height + 10) # Ensure label is not drawn above the image
        cv2.rectangle(frame, (x1, label_y - text_height - baseline), (x1 + text_width, label_y), color, cv2.FILLED)

        # Draw label text
        cv2.putText(frame, label, (x1, label_y - baseline // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

def draw_faces(frame, faces: List[FaceResult]):
    """Draws face boxes and names on the frame."""
    for face in faces:
        top, right, bottom, left = face.box
        name = face.name
        conf_text = f" ({face.confidence:.2f})" if face.confidence is not None else ""
        label = f"{name}{conf_text}"

        # Determine color
        face_color = (255, 0, 0) # Blue for unknown
        if name != "Unknown":
            face_color = (0, 255, 0) # Green for known

        # Draw bounding box
        cv2.rectangle(frame, (left, top), (right, bottom), face_color, 2)

        # Draw label background
        (text_width, text_height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.5, 1)
        label_bottom = bottom
        # Adjust if label background goes below image (less likely for faces at bottom)
        # label_top = max(top, label_bottom - text_height - baseline) # If drawing above box
        label_top = label_bottom - text_height - baseline - 5 # Adjust position slightly below box
        cv2.rectangle(frame, (left, label_top), (right, label_bottom), face_color, cv2.FILLED)

        # Draw label text
        cv2.putText(frame, label, (left + 6, label_bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)

def draw_alerts(frame, alerts: List[str]):
    """Draws alert messages on the frame."""
    for i, alert in enumerate(alerts):
        y_pos = 30 + 30 * i
        cv2.putText(frame, alert, (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)


def process_frame(frame: np.ndarray, frame_id: int) -> Tuple[np.ndarray, FrameResult]:
    """Process a single frame: detect objects, recognize faces, draw results."""
    start_time = time.time()
    processed_frame = frame.copy() # Work on a copy

    # --- Object Detection ---
    detections = []
    if yolo_model is not None:
        # logger.debug("Running PyTorch inference")
        detections = run_pytorch_inference(yolo_model, processed_frame)
    elif opencv_dnn_net is not None:
        # logger.debug("Running OpenCV DNN inference")
        detections = run_opencv_dnn_inference(opencv_dnn_net, processed_frame)
    else:
        # logger.warning("No model loaded. Skipping detection.")
        pass # No model available

    # --- Face Recognition ---
    # Resize frame for face recognition (smaller is faster)
    # Calculate scale if needed, otherwise use fixed size
    scale_percent = 50 # percent of original size
    width = int(processed_frame.shape[1] * scale_percent / 100)
    height = int(processed_frame.shape[0] * scale_percent / 100)
    dim = (width, height)
    small_frame = cv2.resize(processed_frame, dim, interpolation = cv2.INTER_AREA)

    # Convert the image from BGR color (which OpenCV uses) to RGB color (which face_recognition uses)
    rgb_small_frame = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    faces = []
    if known_face_encodings: # Only run if there are known faces to compare against
        # Find all the faces and face encodings in the current frame of video
        # Use 'hog' model for speed, 'cnn' for accuracy (if dlib compiled with CUDA & GPU)
        face_locations = face_recognition.face_locations(rgb_small_frame, model="hog")
        if face_locations: # Only encode if faces are found
             face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations, model='large') # Use 'large' model

             for face_encoding, face_location in zip(face_encodings, face_locations):
                 # Compare faces with known faces
                 matches = face_recognition.compare_faces(known_face_encodings, face_encoding, tolerance=0.5) # Adjust tolerance
                 face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)

                 name = "Unknown"
                 confidence = None
                 best_match_index = -1

                 if True in matches:
                      # Find the index of the best match (smallest distance)
                      best_match_index = np.argmin(face_distances)
                      # Check if the best match distance is within tolerance
                      if matches[best_match_index]:
                            name = known_face_names[best_match_index]
                            # Convert distance to confidence (lower distance = higher confidence)
                            # Simple linear conversion: confidence = 1 - distance
                            # Scale it to be more intuitive (e.g., closer to 1 is very confident)
                            # You might need to tune the scaling based on observed distances
                            raw_confidence = 1 - face_distances[best_match_index]
                            # Clamp confidence between 0 and 1, maybe scale it non-linearly
                            confidence = max(0.0, min(1.0, raw_confidence / 0.6)) # Example scaling (0.6 is max distance)


                 # Scale face locations back up to original image size
                 top, right, bottom, left = face_location
                 scale_x = processed_frame.shape[1] / width
                 scale_y = processed_frame.shape[0] / height
                 top = int(top * scale_y)
                 right = int(right * scale_x)
                 bottom = int(bottom * scale_y)
                 left = int(left * scale_x)

                 faces.append(FaceResult(
                     name=name,
                     box=[top, right, bottom, left],
                     confidence=float(confidence) if confidence is not None else None
                 ))

    # --- Drawing ---
    draw_detections(processed_frame, detections)
    draw_faces(processed_frame, faces)
    alerts = get_alerts(detections)
    draw_alerts(processed_frame, alerts)

    # --- Result Object ---
    result = FrameResult(
        frame_id=frame_id,
        timestamp=time.time(),
        detections=detections,
        faces=faces,
        alerts=alerts
    )

    end_time = time.time()
    # logger.info(f"Frame {frame_id} processed in {end_time - start_time:.4f} seconds")
    return processed_frame, result

# --- Routes ---
@app.get("/")
async def root():
    return {"message": "Advanced CCTV API is running"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    logger.info("WebSocket connection established.")
    frame_id = 0
    try:
        while True:
            try:
                data = await websocket.receive_bytes()
                nparr = np.frombuffer(data, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if frame is None:
                    logger.warning("Received empty/invalid frame data via WebSocket.")
                    continue

                # Process the frame
                processed_frame, result = process_frame(frame, frame_id)

                # Encode the processed frame to JPEG
                is_success, buffer = cv2.imencode(".jpg", processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 80]) # Adjust quality
                if not is_success:
                    logger.warning("Failed to encode processed frame.")
                    continue

                processed_bytes = buffer.tobytes()

                # Send results back
                await websocket.send_bytes(processed_bytes)
                await websocket.send_json(result.dict())

                frame_id += 1
                # Optional small sleep to prevent overwhelming client or server CPU
                # await asyncio.sleep(0.01)

            except WebSocketDisconnect:
                logger.info("WebSocket client disconnected.")
                break # Exit the loop cleanly when client disconnects
            except cv2.error as e:
                 logger.error(f"OpenCV error during frame processing: {e}", exc_info=True)
                 # Decide whether to continue or break on such errors
                 continue
            except Exception as e:
                # Log other unexpected errors within the loop
                logger.error(f"Error processing frame in WebSocket loop: {e}", exc_info=True)
                # Optionally send an error message back if the connection is still open
                # try:
                #     await websocket.send_text(f"Error processing frame: {e}")
                # except Exception:
                #     pass # Ignore send error if connection is already broken
                # Decide whether to continue or break
                continue # Try to process the next frame

    except Exception as e:
        # Log errors related to the initial connection or loop setup
        logger.error(f"Unhandled WebSocket error: {e}", exc_info=True)
    finally:
        logger.info("Closing WebSocket connection.")
        # No explicit websocket.close() needed here, FastAPI/Starlette handles it
        # when the function returns or raises WebSocketDisconnect


@app.post("/process-video")
async def process_video(file: UploadFile = File(...)):
    """Processes an uploaded video file and streams back processed frames."""
    temp_file_path = None
    # Use NamedTemporaryFile to handle temporary file creation and naming
    # delete=False prevents auto-deletion on close, so we can pass the path to OpenCV
    # and delete it manually in the finally block.
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as temp_file_obj:
        temp_file_path = temp_file_obj.name
        try:
            # Save uploaded file content to the temporary file
            content = await file.read()
            if not content:
                 raise HTTPException(status_code=400, detail="Uploaded file is empty")
            temp_file_obj.write(content)
            logger.info(f"Uploaded video saved to temporary file: {temp_file_path}")

        except Exception as e:
             logger.error(f"Error saving uploaded file: {e}", exc_info=True)
             # Clean up if temp file was created but writing failed
             if temp_file_path and os.path.exists(temp_file_path):
                  os.remove(temp_file_path)
             raise HTTPException(status_code=500, detail=f"Could not save uploaded file: {e}")

    # temp_file_obj is now closed, but the file persists because delete=False

    cap = None # Initialize cap to None
    try:
        cap = cv2.VideoCapture(temp_file_path)
        if not cap.isOpened():
            logger.error(f"Could not open video file: {temp_file_path}")
            raise HTTPException(status_code=400, detail="Could not open video file. It might be corrupted or an unsupported format.")

        logger.info(f"Successfully opened video file for processing: {temp_file_path}")
        # Get video properties (optional)
        # fps = cap.get(cv2.CAP_PROP_FPS)
        # frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        # logger.info(f"Video properties - FPS: {fps}, Frames: {frame_count}")

        async def generate_frames():
            nonlocal cap # Allow modifying the outer scope cap variable
            frame_id = 0
            try:
                while True:
                    success, frame = cap.read()
                    if not success:
                        logger.info("Reached end of video or cannot read frame.")
                        break

                    # Process the frame
                    processed_frame, result = process_frame(frame, frame_id) # result is not used here, but processed

                    # Encode frame for streaming
                    is_success, buffer = cv2.imencode(".jpg", processed_frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if not is_success:
                         logger.warning(f"Failed to encode frame {frame_id}. Skipping.")
                         continue

                    # Yield the frame in multipart format
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

                    frame_id += 1
                    # Add a small sleep to yield control, important for cooperative multitasking
                    await asyncio.sleep(0.001)
            except Exception as e:
                 logger.error(f"Error during frame generation: {e}", exc_info=True)
                 # You might want to yield an error frame or message here
            finally:
                if cap is not None and cap.isOpened():
                    logger.info("Releasing video capture object in generator.")
                    cap.release()


        # Return the streaming response
        return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")

    except HTTPException as he:
         # Re-raise HTTPExceptions directly
         raise he
    except Exception as e:
        logger.error(f"Error processing video upload: {e}", exc_info=True)
        # Ensure capture is released if it was opened before the error
        if cap is not None and cap.isOpened():
             cap.release()
        raise HTTPException(status_code=500, detail=f"Internal server error processing video: {e}")
    finally:
        # --- IMPORTANT: Clean up the temporary file ---
        # This block executes after the response starts streaming,
        # but the generate_frames function holds the cap object.
        # The file deletion MUST happen after generate_frames finishes and releases cap.
        # However, the structure makes this tricky. A better approach might be needed
        # if immediate deletion is required (e.g., background task for cleanup).
        # For now, we rely on the OS potentially cleaning temp dirs or manual cleanup later.
        # Let's try deleting here - it *might* work if the stream finishes quickly
        # or if the OS allows deletion once the VideoCapture handle is released inside the generator.
        if temp_file_path and os.path.exists(temp_file_path):
            # Attempt deletion, but don't crash if it fails immediately
            try:
                logger.info(f"Attempting to remove temporary file: {temp_file_path}")
                os.remove(temp_file_path)
                logger.info(f"Successfully removed temporary file: {temp_file_path}")
            except PermissionError as pe:
                 # This is the error you saw. It means the file is still locked.
                 logger.warning(f"Could not remove temporary file immediately (still in use?): {temp_file_path}. Error: {pe}")
                 # Consider scheduling deletion later or using a proper temp file context manager
                 # that spans the request/response lifecycle if possible with streaming.
            except Exception as e:
                 logger.error(f"Error removing temporary file {temp_file_path}: {e}", exc_info=True)


@app.post("/add-face")
async def add_face(name: str, file: UploadFile = File(...)):
    """Add a new face to the known faces directory and update in-memory store."""
    if not name.strip():
         raise HTTPException(status_code=400, detail="Name cannot be empty.")

    # Basic sanitization for filename
    safe_name = "".join(c for c in name if c.isalnum() or c in (' ', '_', '-')).rstrip()
    if not safe_name:
        raise HTTPException(status_code=400, detail="Invalid characters in name.")

    filename = f"{safe_name}.jpg"
    file_path = os.path.join(KNOWN_FACES_DIR, filename)

    if os.path.exists(file_path):
         logger.warning(f"File already exists for name '{name}'. Overwriting.")
         # Or raise HTTPException(status_code=409, detail=f"Face with name '{name}' already exists.")

    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file or format.")

        # Convert to RGB (face_recognition uses RGB)
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Detect faces - Use CNN for potentially better detection on add
        # face_locations = face_recognition.face_locations(rgb_img, model='cnn')
        face_locations = face_recognition.face_locations(rgb_img, model='hog') # Faster default

        if not face_locations:
            raise HTTPException(status_code=400, detail="No face detected in the uploaded image.")
        if len(face_locations) > 1:
             logger.warning(f"Multiple faces detected in upload for {name}. Using the largest one (or first).")
             # Optionally implement logic to select the largest face
             # For simplicity, we'll use the first one found.
             face_locations = [face_locations[0]]

        # Get face encodings - Use large model for better encoding quality
        face_encodings = face_recognition.face_encodings(rgb_img, face_locations, num_jitters=5, model='large')

        if not face_encodings:
            # Should be rare if face_locations found something, but check anyway
            raise HTTPException(status_code=500, detail="Could not encode the detected face.")

        # Save the original image (with BGR color) to the known faces directory
        os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
        cv2.imwrite(file_path, img)
        logger.info(f"Saved face image to: {file_path}")

        # --- Update in-memory store ---
        # Remove existing entry if overwriting
        if safe_name in known_face_names:
            try:
                idx = known_face_names.index(safe_name)
                del known_face_names[idx]
                del known_face_encodings[idx]
                logger.info(f"Removed existing in-memory encoding for {safe_name}.")
            except ValueError:
                 # Should not happen if name was in list, but handle defensively
                 logger.warning(f"Name {safe_name} was in list but index couldn't be found for removal.")
                 pass


        # Add the new face encoding
        known_face_encodings.append(face_encodings[0])
        known_face_names.append(safe_name)
        logger.info(f"Added new face encoding for {safe_name} to in-memory store.")

        return {"message": f"Face for '{safe_name}' added/updated successfully."}

    except HTTPException as he:
        # If an HTTPException was raised, remove the potentially saved file if it exists
        if os.path.exists(file_path):
             try:
                  os.remove(file_path)
             except Exception as e_rem:
                  logger.error(f"Could not remove file {file_path} after HTTPException: {e_rem}")
        raise he
    except Exception as e:
        logger.error(f"Error adding face for {name}: {e}", exc_info=True)
        # Clean up saved file if error occurred after saving but before finishing
        if os.path.exists(file_path):
             try:
                  os.remove(file_path)
             except Exception as e_rem:
                  logger.error(f"Could not remove file {file_path} after error: {e_rem}")
        raise HTTPException(status_code=500, detail=f"An unexpected error occurred: {e}")


# --- Main Execution ---
if __name__ == "__main__":
    # Consider disabling reload in production or when debugging file lock issues
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False) # Changed reload to False
