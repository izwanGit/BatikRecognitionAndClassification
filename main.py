import cv2
import time
import threading
import queue
import numpy as np
from PIL import Image
from inference_sdk import InferenceHTTPClient
from collections import deque

# Roboflow client setup
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="N7DF4Zn5n76AJSTwriyT"
)
MODEL_ID = "batik-recognition-and-classification-wqioe/5"

# Initialize webcam
cap = cv2.VideoCapture(0)

# Configuration parameters
CONFIDENCE_THRESHOLD = 0.7  # Minimum confidence to show prediction
MIN_CONSECUTIVE_PREDICTIONS = 3  # Number of consistent predictions needed
INFER_INTERVAL = 0.5  # seconds between inferences
SCANNING_DURATION = 2.0  # seconds to show scanning animation

# Threading setup
frame_queue = queue.Queue(maxsize=1)
result_queue = queue.Queue(maxsize=1)
stop_event = threading.Event()

# Prediction history for stability
prediction_history = deque(maxlen=MIN_CONSECUTIVE_PREDICTIONS)


# State management
class AppState:
    def __init__(self):
        self.is_scanning = False
        self.scanning_start_time = 0
        self.current_label = "No Batik Detected"
        self.current_confidence = 0.0
        self.stable_prediction = None
        self.last_high_confidence_time = 0


app_state = AppState()


def calculate_image_quality(frame):
    """Calculate image quality metrics to determine if image is suitable for classification"""
    # Convert to grayscale for analysis
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Calculate sharpness using Laplacian variance
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()

    # Calculate brightness
    brightness = np.mean(gray)

    # Calculate contrast
    contrast = gray.std()

    return {
        'sharpness': laplacian_var,
        'brightness': brightness,
        'contrast': contrast
    }


def is_image_suitable_for_classification(frame):
    """Determine if the image quality is good enough for classification"""
    quality = calculate_image_quality(frame)

    # Define thresholds (you may need to adjust these based on your setup)
    MIN_SHARPNESS = 50  # Minimum sharpness (focus)
    MIN_BRIGHTNESS = 30  # Too dark
    MAX_BRIGHTNESS = 225  # Too bright
    MIN_CONTRAST = 20  # Too flat/uniform

    is_sharp = quality['sharpness'] > MIN_SHARPNESS
    is_bright_enough = MIN_BRIGHTNESS < quality['brightness'] < MAX_BRIGHTNESS
    has_contrast = quality['contrast'] > MIN_CONTRAST

    return is_sharp and is_bright_enough and has_contrast


def draw_scanning_animation(frame, progress):
    """Draw scanning animation overlay"""
    height, width = frame.shape[:2]

    # Draw scanning box
    box_size = min(width, height) // 3
    box_x = (width - box_size) // 2
    box_y = (height - box_size) // 2

    # Animate scanning line
    scan_line_y = int(box_y + (progress * box_size))

    # Draw main box
    cv2.rectangle(frame, (box_x, box_y), (box_x + box_size, box_y + box_size), (0, 255, 255), 2)

    # Draw scanning line
    cv2.line(frame, (box_x, scan_line_y), (box_x + box_size, scan_line_y), (0, 255, 0), 3)

    # Draw corner markers
    corner_length = 20
    thickness = 3
    # Top-left
    cv2.line(frame, (box_x, box_y), (box_x + corner_length, box_y), (0, 255, 255), thickness)
    cv2.line(frame, (box_x, box_y), (box_x, box_y + corner_length), (0, 255, 255), thickness)
    # Top-right
    cv2.line(frame, (box_x + box_size, box_y), (box_x + box_size - corner_length, box_y), (0, 255, 255), thickness)
    cv2.line(frame, (box_x + box_size, box_y), (box_x + box_size, box_y + corner_length), (0, 255, 255), thickness)
    # Bottom-left
    cv2.line(frame, (box_x, box_y + box_size), (box_x + corner_length, box_y + box_size), (0, 255, 255), thickness)
    cv2.line(frame, (box_x, box_y + box_size), (box_x, box_y + box_size - corner_length), (0, 255, 255), thickness)
    # Bottom-right
    cv2.line(frame, (box_x + box_size, box_y + box_size), (box_x + box_size - corner_length, box_y + box_size),
             (0, 255, 255), thickness)
    cv2.line(frame, (box_x + box_size, box_y + box_size), (box_x + box_size, box_y + box_size - corner_length),
             (0, 255, 255), thickness)


def update_prediction_stability(label, confidence):
    """Update prediction history and determine stable prediction"""
    global app_state

    if confidence >= CONFIDENCE_THRESHOLD:
        prediction_history.append(label)
        app_state.last_high_confidence_time = time.time()

        # Check if we have enough consecutive predictions
        if len(prediction_history) >= MIN_CONSECUTIVE_PREDICTIONS:
            # Check if all recent predictions are the same
            if all(pred == prediction_history[-1] for pred in prediction_history):
                app_state.stable_prediction = prediction_history[-1]
                return True

    return False


def get_user_guidance_message(frame):
    """Determine what guidance message to show user"""
    quality = calculate_image_quality(frame)

    if quality['sharpness'] < 50:
        return "Please focus the camera"
    elif quality['brightness'] < 30:
        return "Too dark - add more light"
    elif quality['brightness'] > 225:
        return "Too bright - reduce lighting"
    elif quality['contrast'] < 20:
        return "Move closer to batik pattern"
    else:
        return "Position batik pattern in center"


def inference_worker():
    """Worker function for inference processing"""
    while not stop_event.is_set():
        try:
            frame = frame_queue.get(timeout=0.1)

            # Check if image is suitable for classification
            if not is_image_suitable_for_classification(frame):
                result_queue.put(("LOW_QUALITY", 0.0))
                continue

            # Preprocess frame
            resized_frame = cv2.resize(frame, (640, 640))
            rgb_frame = cv2.cvtColor(resized_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb_frame)

            # Run inference
            result = CLIENT.infer(pil_img, model_id=MODEL_ID)

            # Process results
            if result["predictions"]:
                label = result["predictions"][0]["class"]
                confidence = result["predictions"][0]["confidence"]
                result_queue.put((label, confidence))
            else:
                result_queue.put(("NO_PREDICTION", 0.0))

        except queue.Empty:
            continue
        except Exception as e:
            print(f"Inference error: {e}")
            result_queue.put(("ERROR", 0.0))


# Start worker thread
worker_thread = threading.Thread(target=inference_worker, daemon=True)
worker_thread.start()

# Main loop variables
last_infer_time = 0
frame_count = 0
start_time = time.time()

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        current_time = time.time()

        # Update inference queue periodically
        if current_time - last_infer_time >= INFER_INTERVAL:
            try:
                if frame_queue.empty():
                    frame_queue.put_nowait(frame.copy())
                    last_infer_time = current_time

                    # Start scanning animation
                    app_state.is_scanning = True
                    app_state.scanning_start_time = current_time

            except queue.Full:
                pass

        # Get latest results
        try:
            label, confidence = result_queue.get_nowait()

            # Stop scanning animation
            app_state.is_scanning = False

            # Update prediction stability
            if label not in ["LOW_QUALITY", "NO_PREDICTION", "ERROR"]:
                is_stable = update_prediction_stability(label, confidence)

                if is_stable:
                    app_state.current_label = app_state.stable_prediction
                    app_state.current_confidence = confidence
                elif confidence >= CONFIDENCE_THRESHOLD:
                    app_state.current_label = f"Detecting... ({label})"
                    app_state.current_confidence = confidence
                else:
                    app_state.current_label = "Low confidence detection"
                    app_state.current_confidence = confidence
            else:
                app_state.current_label = "No Batik Detected"
                app_state.current_confidence = 0.0

        except queue.Empty:
            pass

        # Clear old predictions if no recent high-confidence detections
        if current_time - app_state.last_high_confidence_time > 3.0:
            app_state.stable_prediction = None
            app_state.current_label = "No Batik Detected"
            app_state.current_confidence = 0.0
            prediction_history.clear()

        # Draw scanning animation if active
        if app_state.is_scanning:
            scanning_progress = min(1.0, (current_time - app_state.scanning_start_time) / SCANNING_DURATION)
            draw_scanning_animation(frame, scanning_progress)

            # Show scanning text
            cv2.putText(frame, "Scanning...", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2, cv2.LINE_AA)

        # Display results or guidance
        if app_state.current_label == "No Batik Detected":
            guidance_msg = get_user_guidance_message(frame)
            cv2.putText(frame, guidance_msg, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        else:
            # Show classification result
            if app_state.stable_prediction:
                color = (0, 255, 0)  # Green for stable prediction
                display_text = f"{app_state.current_label} ({app_state.current_confidence:.2f})"
            else:
                color = (0, 255, 255)  # Yellow for unstable prediction
                display_text = app_state.current_label

            cv2.putText(frame, display_text, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)

        # Show confidence threshold info
        cv2.putText(frame, f"Min Confidence: {CONFIDENCE_THRESHOLD}", (10, frame.shape[0] - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        # Show prediction stability info
        stability_text = f"Stability: {len(prediction_history)}/{MIN_CONSECUTIVE_PREDICTIONS}"
        cv2.putText(frame, stability_text, (10, frame.shape[0] - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

        # Calculate and display FPS
        frame_count += 1
        elapsed = current_time - start_time
        if elapsed > 1:
            fps = frame_count / elapsed
            frame_count = 0
            start_time = current_time

        fps_text = f"FPS: {fps:.1f}" if 'fps' in locals() else "FPS: ..."
        cv2.putText(frame, fps_text, (frame.shape[1] - 120, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

        cv2.imshow("Enhanced Batik Classification", frame)

        # Exit on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

finally:
    # Cleanup resources
    stop_event.set()
    worker_thread.join(timeout=1.0)
    cap.release()
    cv2.destroyAllWindows()