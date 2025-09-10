# Face Detection and Tracking System

A deep learning-based face detection and tracking system built with TensorFlow and OpenCV. This project implements a complete pipeline from data collection to real-time face detection using a custom CNN architecture based on VGG16.

## Features

- **Custom Data Collection**: Automated image capture using OpenCV
- **Data Annotation**: Integration with LabelMe for bounding box annotation
- **Data Augmentation**: Comprehensive augmentation pipeline using Albumentations
- **Deep Learning Model**: Custom CNN architecture with VGG16 backbone
- **Real-time Detection**: Live face tracking through webcam
- **Dual Output**: Simultaneous face classification and bounding box regression

## Project Structure

```
face_detection/
├── data/
│   ├── images/           # Original captured images
│   ├── labels/           # LabelMe annotation files
│   ├── train/            # Training data split
│   ├── test/             # Test data split
│   └── val/              # Validation data split
├── aug_data/
│   ├── train/            # Augmented training data
│   ├── test/             # Augmented test data
│   └── val/              # Augmented validation data
├── log/                  # TensorBoard logs (first version)
├── logs/                 # TensorBoard logs (second version)
├── face_detection.ipynb  # Main implementation notebook
├── FaceDetection.ipynb   # Alternative implementation
├── facetracker.h5        # Trained model weights
└── README.md
```

## Installation and Setup

### Dependencies

The project requires the following packages:

```bash
# Core ML libraries
tensorflow
opencv-python
numpy
matplotlib

# Data augmentation
albumentations

# Image annotation
labelme

# For Jupyter notebooks
jupyter
```

### Installation

1. Clone this repository
2. Install the required packages:
   ```bash
   pip install tensorflow opencv-python numpy matplotlib albumentations labelme jupyter
   ```

## Usage

### 1. Data Collection

The system includes automated data collection using your webcam:

```python
# Collect 30 images from webcam
cap = cv2.VideoCapture(1)  # Use camera index 1 (or 0 for default)
for imgnum in range(30):
    ret, frame = cap.read()
    cv2.imwrite(f'data/images/{uuid.uuid1()}.jpg', frame)
```

### 2. Data Annotation

Use LabelMe to annotate face bounding boxes:

```bash
labelme
```

- Open the `data/images` folder in LabelMe
- Draw bounding boxes around faces
- Save annotations as JSON files

### 3. Data Preprocessing

The pipeline includes:

- **Data Splitting**: 70% train, 15% test, 15% validation
- **Augmentation**: 60 variations per original image using:
  - Random cropping (450x450)
  - Horizontal/vertical flips
  - Brightness/contrast adjustment
  - Gamma correction
  - RGB shifting

### 4. Model Training

The model architecture consists of:

- **Backbone**: VGG16 (pre-trained, without top layers)
- **Classification Branch**: Dense(2048) → Dense(1, sigmoid)
- **Regression Branch**: Dense(2048) → Dense(4, sigmoid)

Key training parameters:
- **Input Size**: 120x120x3
- **Batch Size**: 8
- **Learning Rate**: 0.0001 with decay
- **Epochs**: 30
- **Loss Functions**:
  - Binary crossentropy for classification
  - Custom localization loss for bounding box regression

### 5. Real-time Detection

Run the trained model on live webcam feed:

```python
# Load trained model
facetracker = load_model('facetracker.h5')

# Start webcam detection
cap = cv2.VideoCapture(1)
while cap.isOpened():
    _, frame = cap.read()
    # Process frame and detect faces
    # Draw bounding boxes for detected faces
```

## Model Architecture

The system uses a dual-output architecture:

1. **Feature Extraction**: VGG16 backbone extracts deep features
2. **Classification Head**: Determines if a face is present (binary)
3. **Regression Head**: Predicts bounding box coordinates (4 values)

### Loss Functions

- **Classification Loss**: Binary crossentropy
- **Localization Loss**: Custom loss combining coordinate and size differences:
  ```python
  delta_coord = tf.reduce_sum(tf.square(y_true[:,:2] - yhat[:,:2]))
  delta_size = tf.reduce_sum(tf.square(w_true - w_pred) + tf.square(h_true - h_pred))
  total_loss = delta_coord + delta_size
  ```

## Training Results

The model achieved excellent performance with:

- **Final Training Loss**: ~0.006
- **Final Validation Loss**: ~0.027
- **Classification Accuracy**: High precision in face detection
- **Bounding Box Precision**: Accurate localization of faces

Training curves show steady convergence with minimal overfitting.

## Dataset Statistics

- **Original Images**: 90 (30 per person/session)
- **Augmented Images**: 5,400 total
  - Training: 3,840 images
  - Test: 780 images  
  - Validation: 780 images
- **Image Resolution**: 1280x720 → 120x120 (resized for training)

## Key Components

### Data Pipeline
- Automated image loading with TensorFlow Dataset API
- Efficient batch processing and prefetching
- Normalized pixel values (0-1 range)

### Custom Training Loop
- Combined classification and regression training
- Gradient computation with automatic differentiation
- Real-time loss monitoring

### Real-time Inference
- Frame preprocessing and resizing
- Model prediction with confidence thresholding
- Bounding box visualization with OpenCV

## Hardware Requirements

- **CPU**: Modern multi-core processor
- **Memory**: 8GB+ RAM recommended
- **Storage**: 2GB for dataset and model
- **Camera**: Webcam for data collection and testing
- **GPU**: Optional but recommended for faster training

## Performance Notes

- Training time: ~5 hours on CPU (30 epochs)
- Inference speed: Real-time on modern hardware
- Model size: 64.19 MB
- Memory usage: Optimized for efficient inference

## Troubleshooting

### Common Issues

1. **Camera Access**: Ensure correct camera index (0 or 1)
2. **Memory Issues**: Reduce batch size if encountering OOM errors
3. **macOS GPU**: TensorFlow uses CPU on macOS (no CUDA support)
4. **Image Loading**: Verify file paths and image formats

### Tips

- Use sufficient lighting for better face detection
- Ensure faces are clearly visible during data collection
- Adjust confidence threshold (0.5) based on requirements
- Monitor training losses to detect overfitting

## Future Improvements

- Multi-face detection support
- Face recognition capabilities  
- Model optimization for mobile deployment
- Support for different image resolutions
- Integration with face landmark detection

## License

This project is for educational purposes. Please respect privacy when collecting face data.