"""
Training Script
Trains an LBPH (Local Binary Pattern Histogram) face recognition model
using captured face images.
"""

import cv2
import os
import json
import numpy as np
from pathlib import Path

def load_training_data(dataset_path="dataset"):
    """
    Load training images and labels from dataset directory.
    
    Args:
        dataset_path: Path to dataset directory
        
    Returns:
        faces: List of face images
        labels: List of corresponding labels
        label_map: Dictionary mapping label IDs to person names
    """
    faces = []
    labels = []
    label_map = {}
    
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset directory '{dataset_path}' not found")
        return None, None, None
    
    # Get all person directories
    person_dirs = [d for d in os.listdir(dataset_path) 
                   if os.path.isdir(os.path.join(dataset_path, d))]
    
    if not person_dirs:
        print(f"Error: No person directories found in '{dataset_path}'")
        return None, None, None
    
    label_id = 0
    
    for person_name in sorted(person_dirs):
        person_path = os.path.join(dataset_path, person_name)
        image_files = [f for f in os.listdir(person_path) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not image_files:
            print(f"Warning: No images found for {person_name}")
            continue
        
        label_map[label_id] = person_name
        
        for image_file in image_files:
            image_path = os.path.join(person_path, image_file)
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            
            if image is not None:
                faces.append(image)
                labels.append(label_id)
        
        print(f"Loaded {len(image_files)} images for {person_name} (label: {label_id})")
        label_id += 1
    
    return faces, labels, label_map

def train_lbph_model(faces, labels, model_path="models"):
    """
    Train LBPH face recognizer.
    
    Args:
        faces: List of face images
        labels: List of corresponding labels
        model_path: Directory to save the model
        
    Returns:
        recognizer: Trained LBPH recognizer
    """
    if not faces or not labels:
        print("Error: No training data available")
        return None
    
    # Create models directory if it doesn't exist
    os.makedirs(model_path, exist_ok=True)
    
    # Initialize LBPH Face Recognizer
    # Parameters:
    #   radius: The radius used for building the Circular Local Binary Pattern
    #   neighbors: The number of sample points to build a Circular Local Binary Pattern
    #   grid_x: Number of cells in horizontal direction
    #   grid_y: Number of cells in vertical direction
    #   threshold: The threshold applied in the prediction
    recognizer = cv2.face.LBPHFaceRecognizer_create(
        radius=1,
        neighbors=8,
        grid_x=8,
        grid_y=8
    )
    
    print(f"\nTraining LBPH model with {len(faces)} images...")
    recognizer.train(faces, np.array(labels))
    
    # Save the trained model
    model_file = os.path.join(model_path, "lbph_model.yml")
    recognizer.save(model_file)
    print(f"Model saved to {model_file}")
    
    return recognizer

def save_label_map(label_map, model_path="models"):
    """
    Save label mapping to JSON file.
    
    Args:
        label_map: Dictionary mapping label IDs to person names
        model_path: Directory to save the label map
    """
    os.makedirs(model_path, exist_ok=True)
    label_map_file = os.path.join(model_path, "label_map.json")
    
    with open(label_map_file, 'w') as f:
        json.dump(label_map, f, indent=2)
    
    print(f"Label map saved to {label_map_file}")

if __name__ == "__main__":
    print("Face Recognition - Model Training")
    print("=" * 40)
    
    # Load training data
    faces, labels, label_map = load_training_data()
    
    if faces is None:
        print("\nTraining failed. Please ensure you have captured images first.")
        print("Run 'python capture.py' to capture face images.")
        exit(1)
    
    # Train the model
    recognizer = train_lbph_model(faces, labels)
    
    if recognizer is None:
        print("\nTraining failed.")
        exit(1)
    
    # Save label map
    save_label_map(label_map)
    
    print("\n" + "=" * 40)
    print("Training completed successfully!")
    print(f"Total images: {len(faces)}")
    print(f"Total persons: {len(label_map)}")
    print("\nYou can now run 'python predict.py' to test face recognition.")

