# Face Recognition using MediaPipe & LBPH

This project implements a complete face recognition pipeline using **MediaPipe** for face detection and **LBPH (Local Binary Pattern Histogram)** for classical feature-based recognition. This is an AI-Without-ML approach that demonstrates how detection and recognition stages work together.

## Overview

The system consists of three main components:
1. **Face Detection**: Uses MediaPipe to detect faces in real-time
2. **Face Recognition**: Uses LBPH (a classical computer vision algorithm) to recognize detected faces
3. **Training Pipeline**: Captures and trains on face images to build a recognition model

## Features

- Real-time face detection using MediaPipe
- Face recognition using LBPH algorithm (no deep learning required)
- Simple training pipeline for adding new faces
- Support for multiple persons recognition
- Confidence scoring for recognition results

## Requirements

- Python 3.7 or higher
- Webcam
- Required Python packages (see `requirements.txt`)

## Installation

1. Clone this repository:
```bash
git clone <your-repo-url>
cd "FACIAL RECOGNITION"
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

**Note**: If you encounter issues installing `opencv-contrib-python`, you may need to install it separately:
```bash
pip install opencv-contrib-python
```

## Project Structure

```
FACIAL RECOGNITION/
├── capture.py          # Script to capture face images for training
├── train.py            # Script to train the LBPH model
├── predict.py          # Script for real-time face recognition
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── models/             # Directory for trained models
│   ├── lbph_model.yml # Trained LBPH model (generated after training)
│   └── label_map.json # Mapping of labels to person names (generated after training)
└── dataset/            # Directory for training images (generated after capture)
    ├── person1/       # Images of person 1
    └── person2/       # Images of person 2
```

## Usage

### Step 1: Capture Face Images and Train

Run the capture script to collect face images for each person. The script will automatically train the model after capturing:

**Option 1: With command-line argument (recommended)**
```bash
python capture.py Alice
```

**Option 2: Interactive mode**
```bash
python capture.py
```

**Instructions:**
1. If using command-line: `python capture.py <person_name> [duration]`
2. If using interactive mode: Enter the person's name when prompted
3. Enter the capture duration in seconds (default: 45 seconds)
4. Position yourself in front of the webcam
5. Images will be captured **automatically** every 0.5 seconds when your face is detected
6. The capture will run for the specified duration (default: 45 seconds)
7. Press **ESC** to exit early if needed
8. The model will automatically train after capture completes

**To add another person**, simply run:
```bash
python capture.py Bob
```

The script will:
- Capture images for the specified person
- Automatically retrain the model with all captured persons
- Save the updated model and label map

**Example:**
```bash
# First person - capture for 45 seconds (default)
python capture.py Alice
# Images captured automatically for 45 seconds
# Model automatically trains

# Second person - capture for 45 seconds
python capture.py Bob
# Images captured automatically for 45 seconds
# Model automatically retrains with both Alice and Bob

# Custom duration (e.g., 60 seconds)
python capture.py Charlie 60
```

**Note:** You can also manually train the model separately if needed:
```bash
python train.py
```

### Step 2: Run Face Recognition

Start real-time face recognition:

```bash
python predict.py
```

**Instructions:**
- The webcam will open showing detected faces
- Recognized faces will be labeled with the person's name and confidence score
- Unknown faces will be labeled as "Unknown"
- Press **ESC** to exit

## How It Works

### Face Detection (MediaPipe)
- MediaPipe uses a lightweight deep learning model optimized for real-time face detection
- Detects face bounding boxes in video frames
- Provides normalized coordinates for face regions

### Face Recognition (LBPH)
- **LBPH (Local Binary Pattern Histogram)** is a classical computer vision algorithm
- Works by:
  1. Dividing the face image into a grid
  2. Computing Local Binary Patterns for each cell
  3. Creating histograms of these patterns
  4. Comparing histograms to recognize faces
- No deep learning required - pure computer vision approach
- Fast and efficient for small datasets

### Pipeline Flow
```
Video Frame → MediaPipe Detection → Face Extraction → 
LBPH Recognition → Display Result
```

## Model Files

After training, the `models/` directory will contain:

- **lbph_model.yml**: The trained LBPH face recognizer model
- **label_map.json**: JSON file mapping numeric labels to person names
  ```json
  {
    "0": "Alice",
    "1": "Bob"
  }
  ```

## Tips for Best Results

1. **Good Lighting**: Ensure adequate lighting when capturing images
2. **Multiple Angles**: Capture images with slight variations in head position
3. **Consistent Distance**: Maintain similar distance from camera during capture
4. **Clear Face**: Remove glasses, hats, or obstructions if possible
5. **Sufficient Images**: Capture at least 30-50 images per person for better accuracy

## Troubleshooting

### Webcam Not Opening
- Check if another application is using the webcam
- Try changing the camera index in the code (change `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)`)

### Import Errors
- Ensure all packages are installed: `pip install -r requirements.txt`
- For `opencv-contrib-python`, you may need to uninstall `opencv-python` first:
  ```bash
  pip uninstall opencv-python
  pip install opencv-contrib-python
  ```

### Low Recognition Accuracy
- Capture more training images (50+ per person)
- Ensure good lighting conditions
- Make sure faces are clearly visible and not blurred
- Try adjusting the confidence threshold in `predict.py`

### Model Not Found
- Make sure you've run `train.py` before running `predict.py`
- Check that `models/lbph_model.yml` and `models/label_map.json` exist

## Assignment Requirements

This project fulfills the Week 13 Assignment 1 requirements:

✅ **Face Detection**: Uses MediaPipe for real-time face detection  
✅ **Face Recognition**: Uses LBPH (classical AI-Without-ML approach)  
✅ **Multiple Persons**: Supports recognition of at least 2 different people  
✅ **Complete Pipeline**: Capture → Train → Predict workflow  
✅ **Model Files**: Generates `lbph_model.yml` and `label_map.json`  
✅ **Documentation**: Clear README with usage instructions  

## Video Demonstration

For the assignment submission, create a 20-40 second video demonstrating:
1. The system detecting faces in real-time
2. Correctly recognizing at least two different people
3. Showing the confidence scores

## License

This project is created for educational purposes as part of the AI Without ML course assignment.

## Author

Created for Week 13 - Assignment 1: AI Without ML - Face Recognition using MediaPipe & LBPH

