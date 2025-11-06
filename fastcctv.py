# app.py
from fastapi import FastAPI, WebSocket, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
import uvicorn
import cv2
import torch
import numpy as np
import face_recognition
import os
import time
import json
import asyncio
from typing import List, Dict, Union, Optional
from pydantic import BaseModel
import logging
from io import BytesIO

# Configure logging
logging.basicConfig(level=logging.INFO)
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

# Load YOLOv5 model
MODEL_PATH = "runs/train/exp3/weights/best.pt"  # Path to your custom trained model
model = torch.hub.load('ultralytics/yolov5', 'custom', path=MODEL_PATH)
model.conf = 0.5  # Confidence threshold
model.iou = 0.45  # NMS IoU threshold
model.classes = None  # All classes
model.multi_label = False  # Multiple labels per box

# Load known face encodings from directory
known_face_encodings = []
known_face_names = []

KNOWN_FACES_DIR = "known_faces"
if os.path.exists(KNOWN_FACES_DIR):
    for filename in os.listdir(KNOWN_FACES_DIR):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
            img_path = os.path.join(KNOWN_FACES_DIR, filename)
            try:
                image = face_recognition.load_image_file(img_path)
                face_encodings = face_recognition.face_encodings(image)
                if face_encodings:
                    known_face_encodings.append(face_encodings[0])
                    known_face_names.append(os.path.splitext(filename)[0])
                    logger.info(f"Loaded face: {os.path.splitext(filename)[0]}")
            except Exception as e:
                logger.error(f"Error loading face {filename}: {e}")
else:
    logger.warning(f"Known faces directory '{KNOWN_FACES_DIR}' not found.")
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)

# Response models
class DetectionResult(BaseModel):
    class_name: str
    confidence: float
    box: List[int]  # [x, y, width, height]
    center: List[int]  # [x, y]

class FaceResult(BaseModel):
    name: str
    box: List[int]  # [top, right, bottom, left]
    confidence: Optional[float] = None

class FrameResult(BaseModel):
    frame_id: int
    timestamp: float
    detections: List[DetectionResult]
    faces: List[FaceResult]
    alerts: List[str]

# Helper functions
def get_alerts(detections: List[DetectionResult]) -> List[str]:
    """Generate alerts based on detections"""
    alerts = []
    
    # Check for robbery
    if any(d.class_name == "robbery" for d in detections):
        alerts.append("ALERT: Potential robbery detected!")
    
    # Check for fighting/riot
    if any(d.class_name == "fighting" for d in detections):
        alerts.append("ALERT: Potential fighting/riot detected!")
        
    # Check for burglary
    if any(d.class_name == "burglary" for d in detections):
        alerts.append("ALERT: Potential burglary detected!")
    
    return alerts

def process_frame(frame, frame_id):
    """Process a single frame with YOLO and face recognition"""
    # Resize frame for consistent processing
    resized_frame = cv2.resize(frame, (640, 480))
    
    # YOLO detection
    results = model(resized_frame)
    
    # Extract detections
    detections = []
    for *box, conf, cls in results.xyxy[0].cpu().numpy():  # Bounding boxes (x1, y1, x2, y2, confidence, class)
        x1, y1, x2, y2 = [int(i) for i in box]
        class_id = int(cls)
        class_name = model.names[class_id]
        width = x2 - x1
        height = y2 - y1
        center_x = x1 + width // 2
        center_y = y1 + height // 2
        
        detections.append(DetectionResult(
            class_name=class_name,
            confidence=float(conf),
            box=[x1, y1, width, height],
            center=[center_x, center_y]
        ))
        
        # Draw bounding box on frame
        color = (0, 255, 0)  # Default green
        if class_name == "robbery":
            color = (0, 0, 255)  # Red for robbery
        elif class_name == "fighting":
            color = (0, 165, 255)  # Orange for fighting
        elif class_name == "burglary":
            color = (255, 0, 0)  # Blue for burglary
            
        cv2.rectangle(resized_frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(resized_frame, f"{class_name} {conf:.2f}", 
                   (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    
    # Face recognition
    rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
    face_locations = face_recognition.face_locations(rgb_frame)
    face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
    
    faces = []
    for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
        # Compare faces with known faces
        matches = []
        face_distances = []
        
        if known_face_encodings:
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
        
        name = "Unknown"
        confidence = None
        
        if len(face_distances) > 0:
            best_match_index = np.argmin(face_distances)
            if matches[best_match_index]:
                name = known_face_names[best_match_index]
                confidence = 1 - face_distances[best_match_index]  # Convert distance to confidence
        
        faces.append(FaceResult(
            name=name,
            box=[top, right, bottom, left],
            confidence=float(confidence) if confidence else None
        ))
        
        # Draw face box on frame
        face_color = (255, 0, 0)  # Blue for unknown
        if name != "Unknown":
            face_color = (0, 255, 0)  # Green for known
            
        cv2.rectangle(resized_frame, (left, top), (right, bottom), face_color, 2)
        cv2.rectangle(resized_frame, (left, bottom - 35), (right, bottom), face_color, cv2.FILLED)
        conf_text = f" ({confidence:.2f})" if confidence else ""
        cv2.putText(resized_frame, f"{name}{conf_text}", 
                   (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.5, (255, 255, 255), 1)
    
    # Generate alerts
    alerts = get_alerts(detections)
    
    # Add alerts to the frame
    for i, alert in enumerate(alerts):
        cv2.putText(resized_frame, alert, (10, 30 + 30*i), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    # Create result object
    result = FrameResult(
        frame_id=frame_id,
        timestamp=time.time(),
        detections=detections,
        faces=faces,
        alerts=alerts
    )
    
    return resized_frame, result

# Routes
@app.get("/")
async def root():
    return {"message": "Advanced CCTV API is running"}

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    
    try:
        frame_id = 0
        
        while True:
            # Receive the video frame from client
            data = await websocket.receive_bytes()
            
            # Convert bytes to numpy array
            nparr = np.frombuffer(data, np.uint8)
            frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            
            if frame is None:
                logger.warning("Received empty frame")
                continue
                
            # Process the frame
            processed_frame, result = process_frame(frame, frame_id)
            
            # Encode the processed frame
            _, buffer = cv2.imencode('.jpg', processed_frame)
            processed_bytes = buffer.tobytes()
            
            # Send both the processed frame and detection results
            await websocket.send_bytes(processed_bytes)
            await websocket.send_json(result.dict())
            
            frame_id += 1
            
    except Exception as e:
        logger.error(f"WebSocket error: {e}")
        await websocket.close()

@app.post("/process-video")
async def process_video(file: UploadFile = File(...)):
    """Process an uploaded video file"""
    # Temporary file path to save the uploaded video
    temp_file = f"temp_{int(time.time())}.mp4"
    
    try:
        # Save uploaded file
        with open(temp_file, "wb") as buffer:
            buffer.write(await file.read())
        
        # Open the video
        cap = cv2.VideoCapture(temp_file)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open video file")
        
        async def generate_frames():
            frame_id = 0
            
            while True:
                success, frame = cap.read()
                if not success:
                    break
                
                # Process the frame
                processed_frame, result = process_frame(frame, frame_id)
                
                # Encode the processed frame
                _, buffer = cv2.imencode('.jpg', processed_frame)
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
                
                frame_id += 1
                
            cap.release()
            
        return StreamingResponse(generate_frames(), media_type="multipart/x-mixed-replace; boundary=frame")
        
    except Exception as e:
        logger.error(f"Error processing video: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_file):
            os.remove(temp_file)

@app.post("/add-face")
async def add_face(name: str, file: UploadFile = File(...)):
    """Add a new face to the known faces directory"""
    try:
        # Read the uploaded image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Convert to RGB (face_recognition uses RGB)
        rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Detect faces in the image
        face_locations = face_recognition.face_locations(rgb_img)
        
        if not face_locations:
            raise HTTPException(status_code=400, detail="No face detected in the image")
        
        # Get face encodings
        face_encodings = face_recognition.face_encodings(rgb_img, face_locations)
        
        if not face_encodings:
            raise HTTPException(status_code=400, detail="Could not encode face")
        
        # Save the face image to the known faces directory
        os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
        filename = f"{name}.jpg"
        file_path = os.path.join(KNOWN_FACES_DIR, filename)
        
        cv2.imwrite(file_path, img)
        
        # Add the face encoding to the known faces
        known_face_encodings.append(face_encodings[0])
        known_face_names.append(name)
        
        return {"message": f"Face for {name} added successfully"}
        
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"Error adding face: {e}")
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=True)