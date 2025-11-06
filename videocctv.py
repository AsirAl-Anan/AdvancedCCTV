import cv2
import face_recognition
import numpy as np
import os
import time

# Load YOLO model
net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")
classes = []
with open("coco.names", "r") as f:
    classes = [line.strip() for line in f.readlines()]
layer_names = net.getUnconnectedOutLayersNames()

# Load known face encodings from directory
known_face_encodings = []
known_face_names = []

KNOWN_FACES_DIR = "known_faces"
if os.path.exists(KNOWN_FACES_DIR):
    for filename in os.listdir(KNOWN_FACES_DIR):
        img_path = os.path.join(KNOWN_FACES_DIR, filename)
        image = face_recognition.load_image_file(img_path)
        face_encodings = face_recognition.face_encodings(image)
        if face_encodings:
            known_face_encodings.append(face_encodings[0])
            known_face_names.append(os.path.splitext(filename)[0])
else:
    print(f"Warning: Known faces directory '{KNOWN_FACES_DIR}' not found.")

# Initialize camera
cap = cv2.VideoCapture(0)

# Dictionary to store previous positions and times for speed calculation
object_speeds = {}
frame_width = int(cap.get(3))
frame_height = int(cap.get(4))

# Enhanced tracking variables
vehicle_count = 0
max_speed = 0
average_speed = 0
all_vehicle_speeds = []

# Vehicle class colors for bounding boxes
VEHICLE_COLORS = {
    "car": (0, 255, 0),      # Green
    "motorbike": (255, 0, 0), # Blue
    "bus": (0, 0, 255),      # Red
    "truck": (255, 255, 0)   # Cyan
}

def get_speed(prev_center, curr_center, time_diff):
    if time_diff <= 0:
        return 0
    distance = np.linalg.norm(np.array(curr_center) - np.array(prev_center))
    # Adjust pixels per meter based on typical vehicle size
    PIXELS_PER_METER = 50  # More conservative estimate
    distance_meters = distance / PIXELS_PER_METER
    speed_mps = distance_meters / time_diff
    return max(0, speed_mps * 3.6 * 4)  # Convert to km/h

def calculate_iou(box1, box2):
    """Calculate Intersection over Union between two boxes"""
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Calculate coordinates of intersection rectangle
    x_left = max(x1, x2)
    y_top = max(y1, y2)
    x_right = min(x1 + w1, x2 + w2)
    y_bottom = min(y1 + h1, y2 + h2)
    
    # Check if intersection exists
    if x_right < x_left or y_bottom < y_top:
        return 0.0
    
    # Calculate intersection area
    intersection_area = (x_right - x_left) * (y_bottom - y_top)
    
    # Calculate union area
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - intersection_area
    
    # Calculate IoU
    iou = intersection_area / union_area
    return iou

def process_frame_generator():
    global cap, vehicle_count, max_speed, average_speed, all_vehicle_speeds
    prev_time = time.time()
    frame_count = 0
    FRAME_SKIP = 2  # Process every 2nd frame for better performance

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        # Skip frames to improve processing
        if frame_count % FRAME_SKIP != 0:
            continue

        # Resize frame for faster processing
        resized_frame = cv2.resize(frame, (640, 480))
        height, width, _ = resized_frame.shape

        # YOLO Detection
        blob = cv2.dnn.blobFromImage(resized_frame, 1/255.0, (416, 416), swapRB=True, crop=False)
        net.setInput(blob)
        outputs = net.forward(layer_names)

        boxes = []
        confidences = []
        class_ids = []
        centers = []

        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]

                if confidence > 0.5:
                    cx, cy, w, h = (detection[0:4] * np.array([width, height, width, height])).astype('int')
                    x = int(cx - w / 2)
                    y = int(cy - h / 2)

                    boxes.append([x, y, int(w), int(h)])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
                    centers.append((cx, cy))

        indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        current_time = time.time()

        # Process unique detections
        current_detections = []
        for i in indices:
            i = i[0] if isinstance(i, (list, tuple, np.ndarray)) else i

            box = boxes[i]
            x, y, w, h = box
            label = str(classes[class_ids[i]])
            center = centers[i]
            
            if label in {"car", "motorbike", "bus", "truck"}:
                current_detections.append({
                    'box': (x, y, w, h),
                    'class': label,
                    'confidence': confidences[i],
                    'center': center,
                    'index': i
                })

        # Process detections to remove duplicates
        unique_detections = []
        for detection in current_detections:
            is_duplicate = False
            for existing in unique_detections:
                if calculate_iou(detection['box'], existing['box']) > 0.5:
                    # Keep the detection with higher confidence
                    if detection['confidence'] > existing['confidence']:
                        unique_detections.remove(existing)
                        unique_detections.append(detection)
                    is_duplicate = True
                    break
            
            if not is_duplicate:
                unique_detections.append(detection)

        # Calculate and display speeds for unique detections
        for detection in unique_detections:
            i = detection['index']
            x, y, w, h = detection['box']
            label = detection['class']
            center = detection['center']
            
            # Calculate speed
            speed = 0
            if i in object_speeds:
                prev_center, prev_time_obj = object_speeds[i]
                speed = get_speed(prev_center, center, current_time - prev_time_obj)
                
                # Update global speed stats
                if speed > 0:
                    all_vehicle_speeds.append(speed)
                    max_speed = max(max_speed, speed)
            
            object_speeds[i] = (center, current_time)
            
            # Draw detection box with appropriate color
            box_color = VEHICLE_COLORS.get(label, (255, 255, 255))
            cv2.rectangle(resized_frame, (x, y), (x + w, y + h), box_color, 2)
            cv2.putText(resized_frame, f"{label} {speed:.1f} km/h", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Calculate average speed
        average_speed = sum(all_vehicle_speeds) / len(all_vehicle_speeds) if all_vehicle_speeds else 0
        
        # Display overall statistics
        cv2.putText(resized_frame, f"Vehicles: {vehicle_count}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(resized_frame, f"Max: {max_speed:.1f} km/h", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(resized_frame, f"Avg: {average_speed:.1f} km/h", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

        # Face Recognition
        rgb_small_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_small_frame)
        face_encodings = face_recognition.face_encodings(rgb_small_frame, face_locations)

        for (top, right, bottom, left), face_encoding in zip(face_locations, face_encodings):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"

            # Use the known face with the smallest distance to the new face
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]

            # Draw a box around the face
            cv2.rectangle(resized_frame, (left, top), (right, bottom), (255, 0, 0), 2)

            # Draw a label with a name below the face
            cv2.rectangle(resized_frame, (left, bottom - 35), (right, bottom), (255, 0, 0), cv2.FILLED)
            cv2.putText(resized_frame, name, (left + 6, bottom - 6), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 1)

        # Stream the frame
        ret, buffer = cv2.imencode('.jpg', resized_frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')