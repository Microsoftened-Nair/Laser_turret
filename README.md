# Human Detection System - YOLOv8s

Real-time human detection and tracking system using YOLOv8s model.

## Features

- Real-time human detection from webcam or video files
- Object tracking with unique IDs for each person
- Visual feedback with bounding boxes and crosshairs
- FPS counter and detection statistics
- Save output video option
- Command-line interface with customizable parameters

## Installation

### 1. Install Python 3.10.3 using pyenv

If you don't have `pyenv` installed, follow the [official installation guide](https://github.com/pyenv/pyenv#installation). Then run:

```bash
pyenv install 3.10.3
pyenv local 3.10.3
```

### 2. Set up Virtual Environment

```bash
python -m venv virt
source virt/bin/activate
```

### 3. Install Required Dependencies

```bash
pip install -r requirements.txt
```

## Usage

### Basic Usage (Webcam)

```bash
python main.py
```

### From Video File

```bash
python main.py --source path/to/video.mp4
```

### Custom Confidence Threshold

```bash
python main.py --conf 0.6
```

### Save Output Video

```bash
python main.py --save output.mp4
```

### All Options

```bash
python main.py --help
```

## Command-Line Arguments

- `--source`: Video source (0 for webcam, or path to video file) [default: 0]
- `--model`: Path to YOLOv8 model file [default: yolov8s.pt]
- `--conf`: Confidence threshold (0-1) [default: 0.5]
- `--iou`: IOU threshold for NMS (0-1) [default: 0.45]
- `--no-display`: Disable display window
- `--save`: Path to save output video

## Controls

- Press `q` to quit the application
- Press `Ctrl+C` to interrupt

## Output Information

The display shows:

- **Bounding boxes**: Colored rectangles around detected humans
- **Track IDs**: Unique identifier for each person (Person #1, #2, etc.)
- **Crosshairs**: Green crosshairs at the center of each detection
- **FPS**: Current frames per second
- **Human count**: Number of humans currently detected

## Model Information

- **Model**: YOLOv8s (Small variant)
- **Input**: RGB images
- **Detection**: Person class (COCO class ID: 0)
- **Tracking**: SORT (Simple Online and Realtime Tracking)

## Notes

- The YOLOv8s model (`yolov8s.pt`) must be present in the project directory
- Lower confidence threshold = more detections but potentially more false positives
- Higher confidence threshold = fewer but more accurate detections
- The tracker assigns unique IDs to maintain identity across frames
