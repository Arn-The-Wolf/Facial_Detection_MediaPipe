"""
Face Capture Script
Captures face images for training the LBPH face recognition model.
Uses MediaPipe for face detection.
Automatically trains the model after capturing.
"""

import cv2
import mediapipe as mp
import os
import json
import sys
import time
import warnings
from train import load_training_data, train_lbph_model, save_label_map

# Suppress protobuf deprecation warnings from MediaPipe
warnings.filterwarnings('ignore', category=UserWarning, module='google.protobuf')

# Initialize MediaPipe Face Detection
mp_face_detection = mp.solutions.face_detection
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

face_detection = mp_face_detection.FaceDetection(
    model_selection=0, min_detection_confidence=0.5
)

# Initialize Face Mesh for visualization
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def create_directory(person_name):
    """Create directory for storing captured images of a person."""
    directory = f"dataset/{person_name}"
    os.makedirs(directory, exist_ok=True)
    return directory

def capture_faces(person_name, capture_duration=45):
    """
    Capture face images for a person automatically for a specified duration.
    
    Args:
        person_name: Name of the person to capture
        capture_duration: Duration in seconds to capture (default: 45)
    """
    directory = create_directory(person_name)
    
    # Initialize webcam
    print("\nInitializing webcam...")
    cap = cv2.VideoCapture(0)
    
    # Give webcam time to initialize
    time.sleep(0.5)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        print("Please check:")
        print("  1. Webcam is connected")
        print("  2. No other application is using the webcam")
        print("  3. Try changing camera index (0, 1, 2, etc.) in the code")
        return False
    
    # Set webcam properties for better performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    print(f"\nCapturing images for {person_name}")
    print("=" * 40)
    print(f"Duration: {capture_duration} seconds")
    print("Instructions:")
    print("  - Position your face in front of the webcam")
    print("  - Images will be captured automatically")
    print("  - Press ESC to exit early")
    print("=" * 40)
    print("\nWebcam window should open now...")
    print("Starting capture in 3 seconds...")
    time.sleep(3)
    
    count = 0
    start_time = time.time()
    last_capture_time = 0
    capture_interval = 0.5  # Capture every 0.5 seconds when face is detected
    
    # Test read a frame first
    ret, test_frame = cap.read()
    if not ret:
        print("Error: Could not read frame from webcam")
        cap.release()
        return False
    
    print("Webcam is working! Capturing now...")
    
    while True:
        current_time = time.time()
        elapsed_time = current_time - start_time
        remaining_time = capture_duration - elapsed_time
        
        # Check if time is up
        if remaining_time <= 0:
            print(f"\nCapture duration complete ({capture_duration} seconds)")
            break
        
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)
        
        # Process face mesh for visualization (doesn't affect capture logic)
        mesh_results = face_mesh.process(rgb_frame)
        
        # Draw face detection and capture automatically
        if results.detections:
            for detection in results.detections:
                mp_drawing.draw_detection(frame, detection)
                
                # Get face bounding box
                bbox = detection.location_data.relative_bounding_box
                h, w, _ = frame.shape
                x = int(bbox.xmin * w)
                y = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                # Extract face region with padding
                padding = 20
                x1 = max(0, x - padding)
                y1 = max(0, y - padding)
                x2 = min(w, x + width + padding)
                y2 = min(h, y + height + padding)
                
                face_roi = frame[y1:y2, x1:x2]
                
                # Auto-capture if enough time has passed since last capture
                if face_roi.size > 0 and (current_time - last_capture_time) >= capture_interval:
                    face_roi_resized = cv2.resize(face_roi, (200, 200))
                    filename = f"{directory}/{count:04d}.jpg"
                    cv2.imwrite(filename, face_roi_resized)
                    count += 1
                    last_capture_time = current_time
                    print(f"Captured image {count} (Time remaining: {int(remaining_time)}s)")
                
                # Draw capture status
                cv2.putText(frame, f"Captured: {count}", 
                           (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                cv2.putText(frame, f"Time: {int(remaining_time)}s", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, "Auto-capturing...", 
                           (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        
        # Draw face mesh for visualization (if face detected)
        if mesh_results.multi_face_landmarks:
            for face_landmarks in mesh_results.multi_face_landmarks:
                mp_drawing.draw_landmarks(
                    frame,
                    face_landmarks,
                    mp_face_mesh.FACEMESH_CONTOURS,
                    None,
                    mp_drawing_styles.get_default_face_mesh_contours_style()
                )
                mp_drawing.draw_landmarks(
                    frame,
                    face_landmarks,
                    mp_face_mesh.FACEMESH_IRISES,
                    None,
                    mp_drawing_styles.get_default_face_mesh_iris_connections_style()
                )
        
        if not results.detections:
            cv2.putText(frame, "No face detected", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(frame, f"Time: {int(remaining_time)}s", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # Display frame - this should open the window
        cv2.imshow('Face Capture', frame)
        
        # waitKey is essential for window to display on Windows
        key = cv2.waitKey(1) & 0xFF
        
        # Exit on ESC
        if key == 27:
            print("\nCapture cancelled by user")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    
    if count > 0:
        print(f"\nCapture complete! Saved {count} images to {directory}")
    else:
        print("\nNo images were captured.")
    
    return count > 0  # Return True if images were captured

def train_after_capture():
    """Automatically train the model after capturing images."""
    print("\n" + "=" * 40)
    print("Starting automatic training...")
    print("=" * 40)
    
    # Load training data
    faces, labels, label_map = load_training_data()
    
    if faces is None:
        print("Warning: No training data found. Skipping training.")
        return False
    
    # Train the model
    recognizer = train_lbph_model(faces, labels)
    
    if recognizer is None:
        print("Warning: Training failed.")
        return False
    
    # Save label map
    save_label_map(label_map)
    
    print("\n" + "=" * 40)
    print("Training completed successfully!")
    print(f"Total images: {len(faces)}")
    print(f"Total persons: {len(label_map)}")
    print("=" * 40)
    
    return True

if __name__ == "__main__":
    print("Face Recognition - Image Capture")
    print("=" * 40)
    
    # Get person name from command-line argument or prompt
    if len(sys.argv) > 1:
        person_name = sys.argv[1].strip()
        print(f"Person name from command line: {person_name}")
    else:
        person_name = input("Enter person's name: ").strip()
    
    if not person_name:
        print("Error: Person name cannot be empty")
        print("Usage: python capture.py [person_name]")
        exit(1)
    
    # Get capture duration (optional second argument, in seconds)
    if len(sys.argv) > 2:
        try:
            capture_duration = int(sys.argv[2])
        except ValueError:
            capture_duration = 45
            print(f"Invalid duration, using default: {capture_duration} seconds")
    else:
        duration_input = input("Capture duration in seconds (default: 45): ").strip()
        capture_duration = int(duration_input) if duration_input.isdigit() else 45
    
    # Capture faces
    success = capture_faces(person_name, capture_duration)
    
    # Automatically train after capture
    if success:
        train_after_capture()
        print("\nYou can now run 'python predict.py' to test face recognition.")
        print("Or run 'python capture.py <person_name>' to add another person.")

