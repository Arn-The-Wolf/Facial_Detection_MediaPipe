"""
Prediction Script
Real-time face recognition using MediaPipe for detection
and LBPH for recognition.
"""

import cv2
import mediapipe as mp
import numpy as np
import json
import os
import warnings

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
    max_num_faces=2,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def load_model(model_path="models"):
    """
    Load trained LBPH model and label map.
    
    Args:
        model_path: Directory containing the model files
        
    Returns:
        recognizer: Loaded LBPH recognizer
        label_map: Dictionary mapping label IDs to person names
    """
    model_file = os.path.join(model_path, "lbph_model.yml")
    label_map_file = os.path.join(model_path, "label_map.json")
    
    if not os.path.exists(model_file):
        print(f"Error: Model file not found at {model_file}")
        print("Please run 'python train.py' first to train the model.")
        return None, None
    
    if not os.path.exists(label_map_file):
        print(f"Error: Label map file not found at {label_map_file}")
        return None, None
    
    # Load LBPH recognizer
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(model_file)
    
    # Load label map
    with open(label_map_file, 'r') as f:
        label_map = json.load(f)
    
    # Convert string keys to integers (JSON stores keys as strings)
    label_map = {int(k): v for k, v in label_map.items()}
    
    print(f"Model loaded successfully!")
    print(f"Recognizing {len(label_map)} person(s): {list(label_map.values())}")
    
    return recognizer, label_map

def recognize_face(face_image, recognizer, label_map, confidence_threshold=70):
    """
    Recognize a face using the trained LBPH model.
    
    Args:
        face_image: Grayscale face image
        recognizer: Trained LBPH recognizer
        label_map: Dictionary mapping label IDs to person names
        confidence_threshold: Minimum confidence for recognition
        
    Returns:
        name: Recognized person's name or "Unknown"
        confidence: Confidence score
    """
    # Resize face to match training size
    face_image = cv2.resize(face_image, (200, 200))
    
    # Predict
    label, confidence = recognizer.predict(face_image)
    
    # Lower confidence means better match in LBPH
    if confidence < confidence_threshold:
        name = label_map.get(label, "Unknown")
    else:
        name = "Unknown"
    
    return name, confidence

def main():
    """Main function for real-time face recognition."""
    print("Face Recognition - Real-time Prediction")
    print("=" * 40)
    
    # Load model
    recognizer, label_map = load_model()
    
    if recognizer is None or label_map is None:
        return
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("\nStarting face recognition...")
    print("Press ESC to exit")
    print("-" * 40)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
        
        # Flip frame horizontally for mirror effect
        frame = cv2.flip(frame, 1)
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_detection.process(rgb_frame)
        
        # Process face mesh for visualization (doesn't affect recognition logic)
        mesh_results = face_mesh.process(rgb_frame)
        
        # Process detections
        if results.detections:
            for detection in results.detections:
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
                
                if face_roi.size > 0:
                    # Convert to grayscale for recognition
                    face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                    
                    # Recognize face
                    name, confidence = recognize_face(face_gray, recognizer, label_map)
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Draw recognition result
                    if name != "Unknown":
                        color = (0, 255, 0)  # Green for recognized
                        text = f"{name} ({confidence:.1f})"
                    else:
                        color = (0, 0, 255)  # Red for unknown
                        text = f"Unknown ({confidence:.1f})"
                    
                    # Draw text with background
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    font_scale = 0.7
                    thickness = 2
                    
                    # Get text size for background
                    (text_width, text_height), baseline = cv2.getTextSize(
                        text, font, font_scale, thickness
                    )
                    
                    # Draw background rectangle
                    cv2.rectangle(
                        frame,
                        (x1, y1 - text_height - 10),
                        (x1 + text_width, y1),
                        (0, 0, 0),
                        -1
                    )
                    
                    # Draw text
                    cv2.putText(
                        frame,
                        text,
                        (x1, y1 - 5),
                        font,
                        font_scale,
                        color,
                        thickness
                    )
        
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
        
        # Display frame
        cv2.imshow('Face Recognition', frame)
        
        # Exit on ESC
        if cv2.waitKey(1) & 0xFF == 27:
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("\nFace recognition stopped.")

if __name__ == "__main__":
    main()

