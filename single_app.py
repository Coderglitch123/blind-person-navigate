"""
iNeuron Blind Navigation - Flask App with Streaming + Sequential TTS + OCR
Routes:
- / : Main dashboard
- /camera_stream : Plain camera feed
- /video_feed_yolo : YOLO detection with boxes + sequential TTS
- /video_feed_dist : Distance detection with boxes + beep + sequential TTS
- /video_feed_ocr : OCR text reading from camera (streaming with overlay)
- /detect_yolo : Single YOLO detection (non-streaming)
- /detect_distance : Single distance detection (non-streaming)
- /read_text : Single OCR text reading (non-streaming)
"""

import os
import cv2
import numpy as np
from flask import Flask, render_template, Response, request, jsonify
from gtts import gTTS
import io
import threading
import sys
import time
from queue import Queue

# OCR imports
try:
    import pytesseract
    # If tesseract is not in PATH, uncomment and set the path:
    # pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'  # Windows
    # pytesseract.pytesseract.tesseract_cmd = r'/usr/local/bin/tesseract'  # Mac/Linux
    OCR_AVAILABLE = True
except ImportError:
    OCR_AVAILABLE = False
    print("⚠️ pytesseract not installed. OCR features will be disabled.")
    print("Install with: pip install pytesseract")
    print("Also install Tesseract-OCR: https://github.com/tesseract-ocr/tesseract")

app = Flask(__name__, template_folder='templates')
camera_lock = threading.Lock()
camera = None
speech_queue = Queue()
is_speaking = False
camera_active_streams = 0  # Track active streams
stop_speaking = threading.Event()  # Flag to stop current speech
current_mode = None  # Track current detection mode

# Background thread for sequential speech
def speech_worker():
    """Process speech queue sequentially - one at a time."""
    global is_speaking
    audio_cache = {}  # Cache generated audio for common phrases
    
    while True:
        try:
            text = speech_queue.get()
            
            # Check if we should stop before starting
            if stop_speaking.is_set():
                stop_speaking.clear()
                continue
            
            is_speaking = True
            print(f"🔊 Speaking: {text}")
            
            # Check cache first for faster playback
            cache_key = text[:50]  # Use first 50 chars as cache key
            
            if cache_key in audio_cache:
                audio_file = audio_cache[cache_key]
            else:
                # Generate new audio
                tts = gTTS(text=text, lang='en', slow=False)
                bio = io.BytesIO()
                tts.write_to_fp(bio)
                bio.seek(0)
                
                audio_file = f'/tmp/speech_{hash(cache_key)}.mp3'
                with open(audio_file, 'wb') as f:
                    f.write(bio.getvalue())
                
                # Cache for reuse (limit cache size)
                if len(audio_cache) < 20:
                    audio_cache[cache_key] = audio_file
            
            # Check again before playing
            if stop_speaking.is_set():
                stop_speaking.clear()
                is_speaking = False
                continue
            
            # Play audio - FIXED: Wait for completion
            if sys.platform == 'darwin':
                os.system(f'afplay {audio_file}')  # Removed & to wait for completion
            elif sys.platform == 'win32':
                import pygame
                try:
                    pygame.mixer.init()
                    pygame.mixer.music.load(audio_file)
                    pygame.mixer.music.play()
                    while pygame.mixer.music.get_busy():
                        time.sleep(0.1)
                except:
                    os.system(f'start /wait {audio_file}')
            else:
                os.system(f'mpg123 {audio_file} || play {audio_file}')
            
            time.sleep(0.2)  # Small pause between speeches
            is_speaking = False
        except Exception as e:
            print(f"Speech error: {e}")
            is_speaking = False

speech_thread = threading.Thread(target=speech_worker, daemon=True)
speech_thread.start()

def queue_speech(text):
    """Add text to speech queue."""
    speech_queue.put(text)

def clear_speech_queue():
    """Clear all pending speech and stop current speech."""
    global stop_speaking
    stop_speaking.set()
    # Clear the queue
    while not speech_queue.empty():
        try:
            speech_queue.get_nowait()
        except:
            break
    # Kill any playing audio on Mac
    if sys.platform == 'darwin':
        os.system('killall afplay 2>/dev/null')
    elif sys.platform == 'win32':
        try:
            import pygame
            pygame.mixer.music.stop()
        except:
            pass
    print("🔇 Speech queue cleared")

def play_beep():
    """Play system beep sound."""
    try:
        if sys.platform == 'darwin':
            os.system('afplay /System/Library/Sounds/Beep.aiff 2>/dev/null &')
        elif sys.platform == 'win32':
            import winsound
            winsound.Beep(1000, 500)
        else:
            os.system('paplay /usr/share/sounds/freedesktop/stereo/complete.oga 2>/dev/null &')
    except:
        pass

def init_camera():
    global camera
    with camera_lock:
        if camera is None or not camera.isOpened():
            camera = cv2.VideoCapture(0)
            camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Reduce buffer size
        return camera

def release_camera():
    """Safely release camera resources."""
    global camera, camera_active_streams
    with camera_lock:
        camera_active_streams = max(0, camera_active_streams - 1)
        if camera_active_streams == 0 and camera is not None:
            try:
                camera.release()
                camera = None
                print("📷 Camera released successfully")
            except Exception as e:
                print(f"Error releasing camera: {e}")

def preprocess_image_for_ocr(image):
    """Enhanced preprocessing for better OCR results."""
    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Resize image for better OCR (larger is better)
    scale_factor = 2.0
    width = int(gray.shape[1] * scale_factor)
    height = int(gray.shape[0] * scale_factor)
    gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_CUBIC)
    
    # Apply bilateral filter to reduce noise while keeping edges sharp
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    
    # Apply adaptive thresholding for better text detection
    gray = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY, 11, 2)
    
    # Optional: Morphological operations to remove noise
    kernel = np.ones((1, 1), np.uint8)
    gray = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    
    return gray

# ===================== ROUTES =====================

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/camera_stream')
def camera_stream():
    """Plain camera feed (no processing)."""
    global current_mode
    clear_speech_queue()
    current_mode = 'camera'
    queue_speech("Switched to plain camera feed")
    return Response(generate_camera_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def generate_camera_frames():
    """Generate plain camera frames."""
    global camera_active_streams
    camera_active_streams += 1
    cap = init_camera()
    try:
        while True:
            try:
                with camera_lock:
                    ret, frame = cap.read()
                if not ret:
                    break
                ret, buf = cv2.imencode('.jpg', frame)
                yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            except GeneratorExit:
                break
            except:
                break
    finally:
        release_camera()

# ===================== YOLO DETECTION =====================

@app.route('/video_feed_yolo')
def video_feed_yolo():
    """Streaming YOLO detection with boxes and sequential TTS."""
    global current_mode
    clear_speech_queue()
    current_mode = 'yolo'
    queue_speech("YOLO object detection activated")
    return Response(generate_yolo_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def generate_yolo_frames():
    """Generate YOLO detection frames with boxes."""
    global camera_active_streams
    camera_active_streams += 1
    cap = init_camera()
    classes_path = os.path.join('.', 'object classification', 'yolov3.txt')
    weights_path = os.path.join('.', 'object classification', 'yolov3.weights')
    cfg_path = os.path.join('.', 'object classification', 'yolov3.cfg')
    
    if not all(os.path.exists(p) for p in [classes_path, weights_path, cfg_path]):
        img = 255 * np.ones((480, 640, 3), dtype=np.uint8)
        cv2.putText(img, 'YOLO files missing', (50, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        ret, buf = cv2.imencode('.jpg', img)
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        release_camera()
        return

    try:
        with open(classes_path, 'r') as f:
            classes = [l.strip() for l in f.readlines()]
        
        COLORS = np.random.uniform(0, 255, size=(len(classes), 3))
        net = cv2.dnn.readNet(weights_path, cfg_path)
        frame_count = 0
        
        while True:
            try:
                with camera_lock:
                    ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                Height, Width = frame.shape[:2]
                blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
                net.setInput(blob)
                
                def get_output_layers(net):
                    names = net.getLayerNames()
                    try:
                        return [names[i-1] for i in net.getUnconnectedOutLayers()]
                    except:
                        return [names[i[0]-1] for i in net.getUnconnectedOutLayers()]
                
                outs = net.forward(get_output_layers(net))
                class_ids, confidences, boxes = [], [], []
                frame_detections = {}
                
                for out in outs:
                    for detection in out:
                        scores = detection[5:]
                        class_id = int(np.argmax(scores))
                        confidence = float(scores[class_id])
                        
                        if confidence > 0.4:
                            cx = int(detection[0] * Width)
                            cy = int(detection[1] * Height)
                            w = int(detection[2] * Width)
                            h = int(detection[3] * Height)
                            x = cx - w // 2
                            y = cy - h // 2
                            class_ids.append(class_id)
                            confidences.append(confidence)
                            boxes.append([x, y, w, h])
                            
                            class_name = classes[class_id]
                            if class_name not in frame_detections:
                                frame_detections[class_name] = confidence
                            else:
                                frame_detections[class_name] = max(frame_detections[class_name], confidence)
                
                # Draw boxes
                if len(boxes) > 0:
                    idxs = cv2.dnn.NMSBoxes(boxes, confidences, 0.4, 0.4)
                    if len(idxs) > 0:
                        for i in idxs.flatten():
                            x, y, w, h = boxes[i]
                            cid = class_ids[i]
                            color = tuple(map(int, COLORS[cid]))
                            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                            label = f"{classes[cid]}: {confidences[i]:.2f}"
                            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                
                # Speak every 30 frames
                if frame_count % 30 == 0 and frame_detections:
                    speech_text = "Detected: " + ", ".join([f"{obj}" for obj in frame_detections.keys()])
                    queue_speech(speech_text)
                
                ret, buf = cv2.imencode('.jpg', frame)
                yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            except GeneratorExit:
                break
    except Exception as e:
        print(f"YOLO Error: {e}")
    finally:
        release_camera()

# ===================== DISTANCE DETECTION - FIXED =====================

@app.route('/video_feed_dist')
def video_feed_dist():
    """Streaming distance detection with boxes, color coding, and beep."""
    global current_mode
    clear_speech_queue()
    current_mode = 'distance'
    queue_speech("Distance detection activated")
    return Response(generate_distance_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def generate_distance_frames():
    """Generate distance detection frames with boxes and color coding - FIXED SPEECH."""
    global camera_active_streams
    camera_active_streams += 1
    cap = init_camera()
    face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    KNOWN_DISTANCE = 76.2
    KNOWN_WIDTH = 14.3
    focal_length = None
    frame_count = 0
    last_announced_status = None  # Track what was last announced
    frames_in_current_status = 0  # Count consecutive frames in same status
    last_distance_announced = None
    
    ref_path = os.path.join('.', 'person distance', 'ref.jpg')
    if os.path.exists(ref_path):
        try:
            ref = cv2.imread(ref_path)
            if ref is not None:
                gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                if len(faces) > 0:
                    x, y, w, h = faces[0]
                    focal_length = (w * KNOWN_DISTANCE) / KNOWN_WIDTH
        except:
            pass

    try:
        while True:
            try:
                with camera_lock:
                    ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                
                current_status = "no_face"
                min_distance = float('inf')
                
                if len(faces) > 0:
                    for (x, y, w, h) in faces:
                        distance = None
                        if focal_length:
                            distance = (KNOWN_WIDTH * focal_length) / w
                            if distance < min_distance:
                                min_distance = distance
                        
                        # Color: RED < 50cm, GREEN >= 50cm
                        if distance and distance < 50:
                            color = (0, 0, 255)  # RED
                            current_status = "danger"
                        else:
                            color = (0, 255, 0)  # GREEN
                            current_status = "safe"
                        
                        cv2.rectangle(frame, (x, y), (x+w, y+h), color, 3)
                        
                        if distance:
                            text = f"Distance: {int(distance)} cm"
                            cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                            
                            if distance < 50:
                                cv2.putText(frame, "ALERT!", (x, y+h+25), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
                
                # FIXED: Simplified status tracking and immediate speech
                if current_status == last_announced_status:
                    frames_in_current_status += 1
                else:
                    frames_in_current_status = 1
                
                # Announce immediately when status changes after just 2 stable frames
                if frames_in_current_status == 2:
                    if current_status == "danger":
                        speech_text = f"Warning! Person at {int(min_distance)} centimeters. Too close!"
                        queue_speech(speech_text)
                        play_beep()
                        last_announced_status = "danger"
                        last_distance_announced = int(min_distance)
                        print(f"⚠️ DANGER announcement: {speech_text}")
                    
                    elif current_status == "safe" and last_announced_status != "safe":
                        speech_text = f"Safe distance. Person at {int(min_distance)} centimeters."
                        queue_speech(speech_text)
                        last_announced_status = "safe"
                        last_distance_announced = int(min_distance)
                        print(f"✅ SAFE announcement: {speech_text}")
                    
                    elif current_status == "no_face" and last_announced_status is not None and last_announced_status != "no_face":
                        queue_speech("No person detected")
                        last_announced_status = "no_face"
                        last_distance_announced = None
                        print(f"❌ NO FACE announcement")
                
                # Repeat danger warning every 1.5 seconds (45 frames at 30fps)
                if current_status == "danger" and frames_in_current_status > 2 and frames_in_current_status % 45 == 0:
                    # Check if distance changed significantly (more than 10cm)
                    if last_distance_announced is None or abs(int(min_distance) - last_distance_announced) > 10:
                        speech_text = f"Still too close! {int(min_distance)} centimeters!"
                        queue_speech(speech_text)
                        play_beep()
                        last_distance_announced = int(min_distance)
                        print(f"🔁 REPEAT DANGER: {speech_text}")
                
                ret, buf = cv2.imencode('.jpg', frame)
                yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            except GeneratorExit:
                break
    except Exception as e:
        print(f"Distance Error: {e}")
    finally:
        release_camera()

# ===================== OCR TEXT READING - FIXED =====================

@app.route('/video_feed_ocr')
def video_feed_ocr():
    """Streaming OCR text reading with overlay."""
    global current_mode
    clear_speech_queue()
    current_mode = 'ocr'
    if not OCR_AVAILABLE:
        queue_speech("OCR is not available. Please install pytesseract and Tesseract OCR.")
        return Response(generate_ocr_error_frame(), mimetype='multipart/x-mixed-replace; boundary=frame')
    queue_speech("Text reading mode activated. Hold text steady in front of camera.")
    return Response(generate_ocr_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def generate_ocr_error_frame():
    """Generate error frame when OCR is not available."""
    img = 255 * np.ones((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, 'OCR not available', (150, 220), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.putText(img, 'Install pytesseract', (150, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    ret, buf = cv2.imencode('.jpg', img)
    while True:
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
        time.sleep(1)

def generate_ocr_frames():
    """Generate frames with OCR text detection and overlay - FIXED FOR BOOKS."""
    global camera_active_streams
    camera_active_streams += 1
    cap = init_camera()
    frame_count = 0
    last_text = ""
    text_buffer = []  # Buffer to collect stable text readings
    buffer_size = 3  # Number of readings to compare
    
    try:
        while True:
            try:
                with camera_lock:
                    ret, frame = cap.read()
                if not ret:
                    break
                
                frame_count += 1
                
                # Process OCR every 20 frames (faster for books) - increased frequency
                if frame_count % 20 == 0:
                    # Enhanced preprocessing for books
                    processed = preprocess_image_for_ocr(frame)
                    
                    # Extract text with optimized config for books
                    # PSM 6 = uniform block of text (good for books)
                    # PSM 4 = single column of text (alternative for books)
                    text = pytesseract.image_to_string(processed, lang='eng', 
                                                       config='--psm 6 --oem 3')
                    text = text.strip()
                    
                    # Clean up text
                    if text:
                        # Remove excessive whitespace and newlines
                        lines = [line.strip() for line in text.split('\n') if line.strip()]
                        text = ' '.join(lines)
                    
                    # Add to buffer for stability check
                    text_buffer.append(text)
                    if len(text_buffer) > buffer_size:
                        text_buffer.pop(0)
                    
                    # Check if we have consistent readings (at least 2 out of 3 similar)
                    if len(text_buffer) >= 2:
                        # Find most common non-empty text in buffer
                        non_empty = [t for t in text_buffer if len(t) > 10]
                        
                        if non_empty and len(non_empty[-1]) > 10:  # Latest reading has substance
                            current_text = non_empty[-1]
                            
                            # Check if text is significantly different (more than 30% different)
                            if not last_text or self_text_similarity(last_text, current_text) < 0.7:
                                last_text = current_text
                                
                                # Clear queue before new reading
                                clear_speech_queue()
                                
                                # Speak the text (limit to 400 characters for books)
                                speech_text = current_text[:400]
                                if len(current_text) > 400:
                                    speech_text += "... continuing on page"
                                
                                queue_speech(speech_text)
                                print(f"📖 Reading book text ({len(current_text)} chars): {current_text[:100]}...")
                        
                        elif len(non_empty) == 0 and last_text:
                            # No text detected for multiple frames
                            if text_buffer.count("") >= 2:
                                last_text = ""
                                clear_speech_queue()
                                queue_speech("No readable text. Please adjust position or lighting.")
                                text_buffer = []  # Reset buffer
                
                # Draw enhanced overlay for books
                overlay = frame.copy()
                cv2.rectangle(overlay, (10, 10), (frame.shape[1]-10, 120), (0, 0, 0), -1)
                cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
                
                # Add text status
                status_text = "📖 Book Reader Active"
                cv2.putText(frame, status_text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                
                if last_text:
                    # Show snippet of detected text (up to 3 lines)
                    snippet = last_text[:90] + "..." if len(last_text) > 90 else last_text
                    words = snippet.split()
                    
                    # Distribute across 3 lines
                    line1 = ' '.join(words[:6]) if len(words) > 6 else snippet
                    line2 = ' '.join(words[6:12]) if len(words) > 12 else ' '.join(words[6:]) if len(words) > 6 else ""
                    line3 = ' '.join(words[12:18]) if len(words) > 18 else ' '.join(words[12:]) if len(words) > 12 else ""
                    
                    cv2.putText(frame, line1, (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    if line2:
                        cv2.putText(frame, line2, (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    if line3:
                        cv2.putText(frame, line3, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                    
                    # Show character count
                    count_text = f"Reading: {len(last_text)} characters"
                    cv2.putText(frame, count_text, (frame.shape[1]-250, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                else:
                    cv2.putText(frame, "Position book in view...", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)
                    cv2.putText(frame, "Ensure good lighting", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
                
                ret, buf = cv2.imencode('.jpg', frame)
                yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
            except GeneratorExit:
                break
    except Exception as e:
        print(f"OCR Error: {e}")
    finally:
        release_camera()

def text_similarity(text1, text2):
    """Calculate similarity between two texts (simple word-based)."""
    if not text1 or not text2:
        return 0.0
    
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    
    if not words1 or not words2:
        return 0.0
    
    intersection = words1.intersection(words2)
    union = words1.union(words2)
    
    return len(intersection) / len(union) if union else 0.0

# Add this helper function for OCR
def text_similarity(text1, text2):
    """Calculate similarity ratio between two texts."""
    if not text1 or not text2:
        return 0.0
    words1 = set(text1.lower().split())
    words2 = set(text2.lower().split())
    if not words1 or not words2:
        return 0.0
    intersection = len(words1.intersection(words2))
    union = len(words1.union(words2))
    return intersection / union if union > 0 else 0.0

# Fix the typo in generate_ocr_frames
def self_text_similarity(text1, text2):
    """Calculate similarity ratio between two texts."""
    return text_similarity(text1, text2)

@app.route('/read_text')
def read_text():
    """Single OCR text reading - returns JSON - ENHANCED."""
    if not OCR_AVAILABLE:
        queue_speech("OCR is not available. Please install pytesseract.")
        return jsonify({'error': 'OCR not available', 'message': 'Please install pytesseract and Tesseract OCR'}), 400
    
    try:
        cap = init_camera()
        
        with camera_lock:
            ret, frame = cap.read()
        
        if not ret:
            queue_speech("Camera not available")
            return jsonify({'error': 'Camera not available'}), 400
        
        # Enhanced preprocessing
        processed = preprocess_image_for_ocr(frame)
        
        # Extract text with book-optimized config
        text = pytesseract.image_to_string(processed, lang='eng', config='--psm 6 --oem 3')
        text = text.strip()
        
        # Clean up
        if text:
            lines = [line.strip() for line in text.split('\n') if line.strip()]
            text = ' '.join(lines)
        
        if text and len(text) > 3:
            # Speak the text (limit to 500 characters)
            clear_speech_queue()
            speech_text = text[:500] + ("..." if len(text) > 500 else "")
            queue_speech(speech_text)
            
            return jsonify({
                'text': text,
                'message': f'Successfully read {len(text)} characters',
                'success': True
            })
        else:
            queue_speech("No readable text found. Please ensure text is clear, well-lit, and camera is focused.")
            return jsonify({
                'text': '',
                'message': 'No text detected. Try adjusting lighting and focus.',
                'success': False
            })
    
    except Exception as e:
        error_msg = f"Error reading text: {str(e)}"
        queue_speech(error_msg)
        return jsonify({'error': str(e), 'success': False}), 500

# ===================== SINGLE DETECTION (Non-Streaming) =====================

@app.route('/detect_yolo')
def detect_yolo():
    """Single YOLO detection - returns JSON."""
    try:
        cap = init_camera()
        classes_path = os.path.join('.', 'object classification', 'yolov3.txt')
        weights_path = os.path.join('.', 'object classification', 'yolov3.weights')
        cfg_path = os.path.join('.', 'object classification', 'yolov3.cfg')
        
        if not all(os.path.exists(p) for p in [classes_path, weights_path, cfg_path]):
            queue_speech("YOLO files are missing.")
            return jsonify({'error': 'YOLO files missing'}), 400
        
        with camera_lock:
            ret, frame = cap.read()
        
        if not ret:
            queue_speech("Camera not available")
            return jsonify({'error': 'Camera not available'}), 400
        
        with open(classes_path, 'r') as f:
            classes = [l.strip() for l in f.readlines()]
        
        net = cv2.dnn.readNet(weights_path, cfg_path)
        Height, Width = frame.shape[:2]
        
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        net.setInput(blob)
        
        def get_output_layers(net):
            names = net.getLayerNames()
            try:
                return [names[i-1] for i in net.getUnconnectedOutLayers()]
            except:
                return [names[i[0]-1] for i in net.getUnconnectedOutLayers()]
        
        outs = net.forward(get_output_layers(net))
        detections = {}
        
        for out in outs:
            for detection in out:
                scores = detection[5:]
                class_id = int(np.argmax(scores))
                confidence = float(scores[class_id])
                if confidence > 0.4:
                    class_name = classes[class_id]
                    if class_name not in detections:
                        detections[class_name] = confidence
                    else:
                        detections[class_name] = max(detections[class_name], confidence)
        
        if detections:
            speech_text = "Detected: " + ", ".join([f"{obj} at {int(conf*100)} percent" 
                                                    for obj, conf in sorted(detections.items(), 
                                                    key=lambda x: x[1], reverse=True)[:5]])
        else:
            speech_text = "No objects detected"
        
        queue_speech(speech_text)
        return jsonify({'message': speech_text, 'detections': detections})
    
    except Exception as e:
        queue_speech(f"Error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/detect_distance')
def detect_distance():
    """Single distance detection - returns JSON."""
    try:
        cap = init_camera()
        face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        with camera_lock:
            ret, frame = cap.read()
        
        if not ret:
            queue_speech("Camera not available")
            return jsonify({'error': 'Camera not available'}), 400
        
        KNOWN_DISTANCE = 76.2
        KNOWN_WIDTH = 14.3
        focal_length = None
        ref_path = os.path.join('.', 'person distance', 'ref.jpg')
        
        if os.path.exists(ref_path):
            try:
                ref = cv2.imread(ref_path)
                if ref is not None:
                    gray = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY)
                    faces = face_cascade.detectMultiScale(gray, 1.3, 5)
                    if len(faces) > 0:
                        x, y, w, h = faces[0]
                        focal_length = (w * KNOWN_DISTANCE) / KNOWN_WIDTH
            except:
                pass
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) == 0:
            queue_speech("No faces detected")
            return jsonify({'distance': 'No faces detected'})
        
        distances = []
        for (x, y, w, h) in faces:
            if focal_length:
                distance = (KNOWN_WIDTH * focal_length) / w
                distances.append(int(distance))
        
        if distances:
            if len(distances) == 1:
                speech_text = f"Face detected at {distances[0]} centimeters"
                if distances[0] < 50:
                    speech_text += ". WARNING! Too close!"
                    play_beep()
            else:
                avg_dist = int(np.mean(distances))
                speech_text = f"Found {len(distances)} faces at average distance {avg_dist} centimeters"
                if avg_dist < 50:
                    speech_text += ". WARNING! Too close!"
                    play_beep()
        else:
            speech_text = "Could not calculate distance"
        
        queue_speech(speech_text)
        return jsonify({'distance': speech_text, 'distances': distances})
    
    except Exception as e:
        queue_speech(f"Error: {str(e)}")
        return jsonify({'error': str(e)}), 500

@app.route('/alert')
def alert():
    """Manual alert."""
    play_beep()
    queue_speech("Alert! Please be careful!")
    return jsonify({'status': 'alert triggered'})

if __name__ == '__main__':
    print("🚀 Starting iNeuron Blind Navigation")
    print("🌐 Open http://127.0.0.1:5001")
    print("📷 /camera_stream - Plain feed")
    print("🎯 /video_feed_yolo - YOLO streaming with boxes + TTS")
    print("📏 /video_feed_dist - Distance streaming with boxes + beep + TTS")
    print("📖 /video_feed_ocr - OCR text reading with streaming + TTS")
    print("🔍 /detect_yolo - Single detection")
    print("📐 /detect_distance - Single distance")
    print("📝 /read_text - Single text reading")
    print("\n⚠️  Press Ctrl+C to stop the server safely")
    
    if not OCR_AVAILABLE:
        print("\n⚠️  OCR NOT AVAILABLE")
        print("Install: pip install pytesseract")
        print("Install Tesseract: https://github.com/tesseract-ocr/tesseract")
    
    try:
        app.run(debug=False, host='0.0.0.0', port=5001, threaded=True)
    except KeyboardInterrupt:
        print("\n🛑 Shutting down server...")
    finally:
        # Clean up camera resources
        with camera_lock:
            if camera is not None:
                try:
                    camera.release()
                    cv2.destroyAllWindows()
                    print("📷 Camera released successfully")
                except:
                    pass
        print("✅ Server stopped")
