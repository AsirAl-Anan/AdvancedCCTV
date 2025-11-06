import cv2
import face_recognition
import numpy as np
import os
import sys
from collections import defaultdict
import time

try:
    # Load known face encodings
    known_face_encodings = []
    known_face_names = []

    # Path to folder containing known face images
    KNOWN_FACES_DIR = "known_faces"

    if not os.path.exists(KNOWN_FACES_DIR):
        print(f"Error: Directory '{KNOWN_FACES_DIR}' not found.")
        sys.exit(1)

    for filename in os.listdir(KNOWN_FACES_DIR):
        try:
            img_path = os.path.join(KNOWN_FACES_DIR, filename)
            image = face_recognition.load_image_file(img_path)
            face_encodings = face_recognition.face_encodings(image)
            if not face_encodings:
                print(f"No face found in {filename}. Skipping.")
                continue
            encoding = face_encodings[0]
            known_face_encodings.append(encoding)
            known_face_names.append(os.path.splitext(filename)[0])
        except Exception as e:
            print(f"Error processing {filename}: {e}")

    # Load YOLO
    net = cv2.dnn.readNet("yolov3.weights", "yolov3.cfg")
    with open("coco.names", "r") as f:
        classes = [line.strip() for line in f.readlines()]
    layer_names = net.getLayerNames()
    output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]

    # Define allowed categories - Now allowing all categories!
    allowed_categories = set(classes)

    # Tracking and speed calculation variables
    tracker_dict = defaultdict(lambda: None)  # Dictionary to store trackers for each vehicle
    prev_positions = defaultdict(lambda: None)  # Store previous positions
    prev_time = defaultdict(lambda: time.time())  # Store previous timestamps
    PIXELS_PER_METER = 20  # Calibration factor (adjust based on your camera setup)
    FPS = 30  # Frames per second (adjust based on your camera)

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        sys.exit(1)

    def calculate_speed(prev_pos, curr_pos, time_diff):
        """Calculate speed in km/h"""
        if prev_pos is None or time_diff <= 0:
            return 0
        distance_pixels = np.sqrt((curr_pos[0] - prev_pos[0])**2 +
                                 (curr_pos[1] - prev_pos[1])**2)
        distance_meters = distance_pixels / PIXELS_PER_METER
        speed_mps = distance_meters / time_diff  # meters per second
        speed_kmh = speed_mps * 3.6  # convert to km/h
        return speed_kmh

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        current_time = time.time()

        # Face recognition
        face_locations = face_recognition.face_locations(rgb_frame)
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)

        for face_encoding, face_location in zip(face_encodings, face_locations):
            matches = face_recognition.compare_faces(known_face_encodings, face_encoding)
            name = "Unknown"
            face_distances = face_recognition.face_distance(known_face_encodings, face_encoding)
            if len(face_distances) > 0:
                best_match_index = np.argmin(face_distances)
                if matches[best_match_index]:
                    name = known_face_names[best_match_index]
            top, right, bottom, left = face_location
            cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
            cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        # YOLO Object Detection with speed calculation
        height, width, _ = frame.shape
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), swapRB=True, crop=False)
        net.setInput(blob)
        detections = net.forward(output_layers)

        boxes = []
        confidences = []
        class_ids = []
        vehicle_boxes = []  # Store vehicle boxes separately

        for output in detections:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                if confidence > 0.5:
                    class_name = classes[class_id]
                    if class_name in allowed_categories:
                        center_x, center_y, w, h = (detection[:4] * np.array([width, height, width, height])).astype("int")
                        x = int(center_x - w / 2)
                        y = int(center_y - h / 2)
                        boxes.append([x, y, w, h])
                        confidences.append(float(confidence))
                        class_ids.append(class_id)
                        # Store vehicle boxes
                        if class_name in {'car', 'motorbike', 'bus', 'truck', 'motorcycle'}:
                            vehicle_boxes.append((class_id, x, y, w, h, center_x, center_y))

        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)

        # Update trackers and calculate speeds for vehicles
        new_tracker_dict = defaultdict(lambda: None)
        speeds = {}

        for i, (class_id, x, y, w, h, center_x, center_y) in enumerate(vehicle_boxes):
            box_id = f"{center_x}_{center_y}_{w}_{h}"  # Simple ID based on position and size

            if tracker_dict[box_id] is None:
                # Create new tracker for new vehicle
                tracker = cv2.TrackerCSRT_create()
                tracker.init(frame, (x, y, w, h))
                new_tracker_dict[box_id] = tracker
            else:
                # Update existing tracker
                success, box = tracker_dict[box_id].update(frame)
                if success:
                    new_tracker_dict[box_id] = tracker_dict[box_id]
                    x, y, w, h = [int(v) for v in box]
                    center_x, center_y = x + w//2, y + h//2

                    # Calculate speed
                    if prev_positions[box_id] is not None:
                        time_diff = current_time - prev_time[box_id]
                        speed = calculate_speed(prev_positions[box_id], (center_x, center_y), time_diff)
                        speeds[box_id] = speed

                    prev_positions[box_id] = (center_x, center_y)
                    prev_time[box_id] = current_time

        tracker_dict = new_tracker_dict

        # Draw boxes and display speeds
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                class_id = class_ids[i]
                confidence = confidences[i]
                label = f"{classes[class_id]}: {confidence * 100:.2f}%"
                class_name = classes[class_id]

                # Determine color
                if class_name == 'person':
                    color = (0, 305, 0)
                elif class_name in {'knife', 'gun', 'sword'}:
                    color = (0, 0, 255)
                elif class_name in {'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
                                     'elephant', 'bear', 'zebra', 'giraffe'}:
                    color = (255, 255, 0)
                else:  # Other objects
                    color = (255, 0, 255)

                # Add speed display for vehicles
                if class_name in {'car', 'motorbike', 'bus', 'truck', 'motorcycle'}:
                    center_x, center_y = x + w//2, y + h//2
                    box_id = f"{center_x}_{center_y}_{w}_{h}"
                    if box_id in speeds:
                        speed_text = f"Speed: {speeds[box_id]:.1f} km/h"
                        cv2.putText(frame, speed_text, (x, y - 25),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
                cv2.putText(frame, label, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.imshow("Face & Object Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except ImportError as e:
    print(f"Import Error: {e}")
    print("Please ensure all required libraries are installed.")
    print("Try running: pip install opencv-python face_recognition numpy")

except Exception as e:
    print(f"An unexpected error occurred: {e}")

finally:
    if 'cap' in locals():
        cap.release()
    cv2.destroyAllWindows()