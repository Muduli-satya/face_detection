# Real-Time Emotion Detection

A real-time facial emotion recognition system built with **OpenCV** and a **TensorFlow/Keras** convolutional neural network. The application captures live webcam input, detects faces using a Haar Cascade classifier, and classifies the emotional expression of each detected face in real time.

## Overview

On launch, the application accesses the webcam feed, identifies faces frame-by-frame, and overlays a bounding box with the predicted emotion label directly on the video stream.

## Features

- Live webcam face detection using OpenCV's Haar Cascade classifier
- Emotion classification via a pre-trained CNN (`Emotion_detection_model_new.h5`)
- Real-time bounding boxes and emotion labels overlaid on video feed
- Supports 5 emotion classes: **Angry, Happy, Neutral, Sad, Surprised**

## Tech Stack

- Python 3.12
- TensorFlow / Keras
- OpenCV (`opencv-python`)
- NumPy

## Project Structure

```
.
├── Detection.ipynb                       # Main script: loads model, runs webcam detection loop
├── Emotion_Zip.ipynb                     # Notebook used for training/preparing the emotion model
├── Emotion_detection_model_new.h5        # Trained CNN model weights
├── haarcascade_frontalface_default.xml   # OpenCV pre-trained face detector
└── README.md
```

## Installation

### Prerequisites

- Python 3.10+
- A working webcam
- pip

### 1. Set up the environment

```bash
python -m venv venv
venv\Scripts\activate       # Windows
source venv/bin/activate    # macOS/Linux
```

### 2. Install dependencies

```bash
pip install tensorflow opencv-python numpy
```

> **Note:** On native Windows, TensorFlow ≥ 2.11 does not support GPU acceleration. For GPU support, use WSL2 or the TensorFlow-DirectML plugin.

### 3. Update file paths

Open `Detection.ipynb` and update the model and cascade file paths to match your local setup:

```python
model = load_model(r"path\to\Emotion_detection_model_new.h5")
face_cascade = cv2.CascadeClassifier(r"path\to\haarcascade_frontalface_default.xml")
```

### 4. Run

Open `Detection.ipynb` in Jupyter Notebook / VS Code and run all cells. A window will open showing your webcam feed with live emotion predictions.

Press **`q`** to quit.

## How It Works

1. Captures video frames from the webcam using `cv2.VideoCapture(0)`
2. Converts each frame to grayscale and detects faces with the Haar Cascade classifier
3. Crops and resizes each detected face to `48x48`, normalizes pixel values
4. Feeds the processed face into the CNN model to predict an emotion
5. Draws a rectangle and emotion label on the original frame
6. Displays the result in a live OpenCV window

## Emotion Labels

| Index | Emotion   |
|-------|-----------|
| 0     | Angry     |
| 1     | Happy     |
| 2     | Neutral   |
| 3     | Sad       |
| 4     | Surprised |

## Roadmap

| Priority | Item |
|----------|------|
| High | Expand emotion classes to include Fear and Disgust |
| High | Train on a larger, more diverse dataset to improve generalization |
| Medium | Add confidence scores alongside predicted labels |
| Medium | Deploy as a web application using Streamlit or Flask |
| Low | Package as a standalone desktop application |

## Author

**Satya Muduli**
BCA Student, DRIEMS University
