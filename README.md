# 🎯 iNeuron Blind Navigation System

A comprehensive blind navigation assistance system using computer vision, with real-time object detection, face distance measurement, and audio feedback.

## ⚡ Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the App
```bash
python3 single_app.py
```

### 3. Open Browser
Visit: **http://127.0.0.1:5001**

## 📁 Project Structure
```
.
├── single_app.py                    # Main Flask app (426 lines)
├── templates/
│   └── index.html                   # UI dashboard (148 lines)
├── object classification/
│   ├── yolov3.weights              # YOLO model
│   ├── yolov3.cfg                  # YOLO config
│   └── yolov3.txt                  # Class names
├── person distance/
│   ├── ref.jpg                     # Reference image for calibration
│   └── haarcascade_frontalface_default.xml
├── requirements.txt
├── README.md
└── yolov3.weights                  # Model weights (237MB)
```

## 🎮 User Interface

**4 Main Buttons:**
- **🎯 YOLO Detection** - Stream live object detection with bounding boxes + text-to-speech
- **📏 Distance Detection** - Measure face distance (RED <50cm, GREEN ≥50cm) + beep alert + speech
- **🔍 Single Detection** - One-time YOLO detection analysis
- **⚠️ Alert** - Manual beep alert + safety warning speech

## 🔌 API Routes

### Streaming Routes (continuous live video)
- `/camera_stream` - Plain camera feed (no processing)
- `/video_feed_yolo` - YOLO detection with boxes + sequential TTS
- `/video_feed_dist` - Distance with boxes + color coding + beep + sequential TTS

### Single Detection Routes (one-time analysis)
- `/detect_yolo` - YOLO object detection (returns JSON)
- `/detect_distance` - Face distance measurement (returns JSON)

### Utility Routes
- `/alert` - Trigger beep + alert speech
- `/` - Main dashboard

## 🔊 Features

### Object Detection (YOLO)
- Real-time detection with 80+ object classes
- Bounding boxes drawn on stream
- Confidence scores displayed
- Text-to-speech: "Detected: person at 95%, car at 87%"

### Face Distance Measurement
- Detects faces using Haar Cascade classifier
- Calculates distance in centimeters
- **🟢 GREEN**: ≥50cm (safe)
- **🔴 RED**: <50cm (danger)
- Automatic beep alert when too close
- Text-to-speech warnings

### Sequential Text-to-Speech
- Voices play **one at a time** (no overlapping)
- Queue-based processing
- macOS/Windows/Linux compatible
- gTTS-powered audio generation

## ⚙️ Technical Details

### Python Dependencies
```
Flask
opencv-python
numpy
gTTS
```

### Core Technologies
- **Framework**: Flask web server
- **Vision**: OpenCV (cv2) with DNN module
- **Detection**: YOLOv3 (Darknet) + Haar Cascade
- **Audio**: gTTS + system audio playback
- **Threading**: Concurrent camera + speech processing

### Key Functions
- `generate_yolo_frames()` - YOLO streaming with boxes
- `generate_distance_frames()` - Distance streaming with beep
- `speech_worker()` - Sequential TTS queue processor
- `play_beep()` - Cross-platform beep sound

## 🚀 Usage Examples

### Run and Access
```bash
python3 single_app.py
# Open http://127.0.0.1:5001 in browser
```

### View YOLO Stream (in browser)
1. Click **🎯 YOLO Detection** button
2. See live objects with boxes
3. Hear: "Detected: person, car, dog"

### Check Face Distance (in browser)
1. Click **📏 Distance Detection** button
2. Face rectangle changes: RED if close, GREEN if safe
3. Hear: "Warning! Distance is 40 centimeters"
4. Automatic beep plays

### Get Single Analysis
1. Click **🔍 Single Detection** button
2. System analyzes one frame
3. Result displayed and spoken

## 🔧 Configuration

### Adjust Detection Sensitivity
Edit `single_app.py`:
- Line ~150: Change `if confidence > 0.4` (lower = more detections)
- Line ~170: Change `if frame_count % 30 == 0` (lower = more frequent speech)

### Change Distance Threshold
Edit `single_app.py`:
- Line ~285: Change `if distance and distance < 50:` (50cm threshold)
- Line ~290: Change `if frame_count % 20 == 0` (alert frequency)

## 📱 System Requirements
- Camera (webcam)
- Python 3.8+
- macOS/Linux/Windows
- 237MB for YOLO weights
- Audio output capability

## 🐛 Troubleshooting

### "YOLO files missing"
Download `yolov3.weights` from https://pjreddie.com/darknet/yolo/ and place in `object classification/`

### "Camera not available"
- Check camera is connected
- Close other camera apps
- Restart browser tab

### No audio output
- Check system volume
- Verify audio device is working
- Try `/alert` route to test beep

## 📄 License & Credits
Based on PW-Hacks Jan-2023 project for blind navigation assistance.

