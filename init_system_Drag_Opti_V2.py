import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pickle
import time
from tensorflow.keras.models import load_model
from collections import deque, Counter
import threading
import queue
import platform
import subprocess

# ==================== GESTURE MAP ====================
# G0 - Left click (fires immediately, repeats every CLICK_REPEAT_INTERVAL while held)
# G1 - Right click
# G2 - Open On-Screen Keyboard
# G3 - Neutral / idle (no action)
# G4 - Cursor movement
# G5 - Hold left-click + cursor movement (drag)

LEFT_CLICK_ID      = 0
RIGHT_CLICK_ID     = 1
OSK_ID             = 2
NEUTRAL_GESTURE_ID = 3
CURSOR_GESTURE_ID  = 4
DRAG_GESTURE_ID    = 5

# ==================== RASPBERRY PI 5 DETECTION ====================
IS_RPI = False
try:
    with open('/proc/device-tree/model', 'r') as f:
        if 'Raspberry Pi' in f.read():
            IS_RPI = True
            print("🍓 Raspberry Pi 5 Detected - Enabling 30 FPS Optimizations")
except:
    pass

# ==================== SETTINGS ====================
if IS_RPI:
    CAMERA_WIDTH              = 416
    CAMERA_HEIGHT             = 320
    CAMERA_FPS                = 30
    CAMERA_BUFFER             = 1

    MP_DETECTION_CONF         = 0.5
    MP_TRACKING_CONF          = 0.5

    SKIP_HAND_DRAWING         = True
    SKIP_VISUAL_FEEDBACK      = True
    USE_THREADING             = True

    PREDICTION_EVERY_N_FRAMES = 2
    PREDICTION_BATCH_SIZE     = 1

    PREDICTION_SMOOTHING      = 4
    MIN_CONFIDENCE_SAMPLES    = 2
    LANDMARK_SMOOTHING        = 2

    GESTURE_CONFIRM_FRAMES    = 10

    CONFIDENCE_THRESHOLD      = 0.60

    DISPLAY_ENABLED           = True
    DISPLAY_SCALE             = 0.8
    SHOW_FPS                  = True

    STATIC_MAX_SPEED          = 25
    STATIC_SPEED_SCALE        = 1500

else:
    CAMERA_WIDTH              = 480
    CAMERA_HEIGHT             = 320
    CAMERA_FPS                = 30
    CAMERA_BUFFER             = 2

    MP_DETECTION_CONF         = 0.7
    MP_TRACKING_CONF          = 0.7

    SKIP_HAND_DRAWING         = False
    SKIP_VISUAL_FEEDBACK      = False
    USE_THREADING             = True

    PREDICTION_EVERY_N_FRAMES = 1
    PREDICTION_BATCH_SIZE     = 2

    PREDICTION_SMOOTHING      = 7
    MIN_CONFIDENCE_SAMPLES    = 3
    LANDMARK_SMOOTHING        = 3

    GESTURE_CONFIRM_FRAMES    = 10

    CONFIDENCE_THRESHOLD      = 0.70

    DISPLAY_ENABLED           = True
    DISPLAY_SCALE             = 1.0
    SHOW_FPS                  = True

    STATIC_MAX_SPEED          = 10
    STATIC_SPEED_SCALE        = 1200

SEQUENCE_LENGTH        = 10
STATIC_DEAD_ZONE       = 0.04
STATIC_REST_TIME       = 1.5
STATIC_ADAPT_RATE      = 0

# How long (seconds) G0 must be held to fire a double-click.
# If released before this threshold, fires a single click instead.
CLICK_REPEAT_INTERVAL  = 0.20  # seconds between repeated clicks while G0 is held

# Frames G0 must be absent before the gesture counts as released
GESTURE_RELEASE_FRAMES = 3

# Minimum frames to confirm a mode transition (prevents flicker)
MODE_TRANSITION_THRESHOLD = 2

# OSK cooldown to prevent repeated triggers
OSK_COOLDOWN           = 2.0

# Minimum prediction consistency to move cursor during G5 drag.
# Drops immediately when fingers start separating — freezes cursor
# before the mode switch catches up, preventing upward drift on release.
DRAG_CONSISTENCY_THRESHOLD = 0.70

SELECTED_LANDMARKS     = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]

# ==================== MOUSE CONTROL ====================
if platform.system() == 'Linux':
    try:
        from pynput.mouse import Controller, Button
        mouse_ctrl = Controller()

        def fast_move_cursor(x, y):
            mouse_ctrl.position = (int(x), int(y))
        def get_cursor_pos():
            return mouse_ctrl.position
        def mouse_down(btn='left'):
            mouse_ctrl.press(Button.left if btn == 'left' else Button.right)
        def mouse_up(btn='left'):
            mouse_ctrl.release(Button.left if btn == 'left' else Button.right)
        def mouse_click(btn='left'):
            mouse_ctrl.click(Button.left if btn == 'left' else Button.right)
        def mouse_dbl_click(btn='left'):
            mouse_ctrl.click(Button.left if btn == 'left' else Button.right, 2)

        print("✅ pynput mouse control enabled")
    except ImportError:
        print("⚠️  pynput not found - install with: pip3 install pynput")
        import pyautogui
        pyautogui.FAILSAFE = False
        def fast_move_cursor(x, y):     pyautogui.moveTo(x, y, duration=0)
        def get_cursor_pos():            return pyautogui.position()
        def mouse_down(btn='left'):      pyautogui.mouseDown()
        def mouse_up(btn='left'):        pyautogui.mouseUp()
        def mouse_click(btn='left'):     pyautogui.click()
        def mouse_dbl_click(btn='left'): pyautogui.doubleClick()
else:
    import ctypes
    import pyautogui
    pyautogui.FAILSAFE = False

    def fast_move_cursor(x, y):
        ctypes.windll.user32.SetCursorPos(int(x), int(y))
    def get_cursor_pos():
        return pyautogui.position()
    def mouse_down(btn='left'):
        ctypes.windll.user32.mouse_event(0x0002 if btn == 'left' else 0x0008, 0, 0, 0, 0)
    def mouse_up(btn='left'):
        ctypes.windll.user32.mouse_event(0x0004 if btn == 'left' else 0x0010, 0, 0, 0, 0)
    def mouse_click(btn='left'):
        mouse_down(btn); time.sleep(0.01); mouse_up(btn)
    def mouse_dbl_click(btn='left'):
        mouse_click(btn); time.sleep(0.05); mouse_click(btn)

def open_osk():
    try:
        if platform.system() == 'Windows':
            subprocess.Popen(['osk.exe'])
        else:
            subprocess.Popen(['onboard'])
        print("⌨️  On-Screen Keyboard opened")
    except Exception as e:
        print(f"⚠️  Could not open OSK: {e}")

try:
    import pyautogui
    SCREEN_W, SCREEN_H = pyautogui.size()
    pyautogui.FAILSAFE = False
except:
    SCREEN_W, SCREEN_H = 1920, 1080

# ==================== STATE VARIABLES ====================
static_neutral_x, static_neutral_y = None, None
static_rest_timer   = 0

prev_time           = time.time()
prediction_history  = deque(maxlen=PREDICTION_SMOOTHING)
landmark_buffer     = deque(maxlen=LANDMARK_SMOOTHING)

# --- G0 click state ---
# IDLE     : G0 not active
# CLICKING : G0 confirmed and held; fires click on first confirm then repeats
click_state       = "IDLE"
last_click_fired  = 0.0   # wall-clock time of the last click fired

# Shared confirm / release buffers
confirm_buffer  = []
release_buffer  = []

# --- Drag (G5) state ---
drag_active     = False

# --- OSK cooldown ---
last_osk_time   = 0

# --- Prediction pipeline ---
prediction_queue          = queue.Queue(maxsize=PREDICTION_BATCH_SIZE)
result_queue              = queue.Queue()
latest_prediction         = None
latest_prediction_time    = 0
prediction_thread_running = False

current_mode           = "WAITING"
mode_transition_frames = 0
prev_smoothed_pred     = None

frame_count = 0
sequence    = []

# ==================== NORMALIZATION ====================
def normalize_landmarks(landmarks):
    lm_array   = np.array(landmarks, dtype=np.float32).reshape(-1, 2)
    reference  = lm_array[0]
    normalized = lm_array - reference
    max_dist   = np.max(np.linalg.norm(normalized, axis=1))
    if max_dist > 0:
        normalized /= max_dist
    return normalized.flatten()

# ==================== LOAD MODEL ====================
print("📂 Loading gesture model...")
try:
    model = load_model("6_MODI_gesture_labels_lstm_V2_Normalized.keras", compile=False)
    model.compile()

    with open("6_MODI_gesture_labels_lstm_V2_Normalized.pkl", "rb") as f:
        label_encoder = pickle.load(f)

    dummy_input = np.zeros((1, SEQUENCE_LENGTH, len(SELECTED_LANDMARKS) * 2), dtype=np.float32)
    _ = model.predict(dummy_input, verbose=0)

    print("✅ Model loaded and warmed up")
    print(f"   Classes: {list(label_encoder.classes_)}")

except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit(1)

# ==================== ASYNC PREDICTION THREAD ====================
def prediction_worker():
    global prediction_thread_running
    prediction_thread_running = True
    print("🔄 Prediction thread started")

    while prediction_thread_running:
        try:
            item = prediction_queue.get(timeout=0.1)
            if item is None:
                break
            seq, ts = item
            preds = model.predict(np.expand_dims(seq, 0).astype(np.float32), verbose=0)[0]
            result_queue.put({
                'pred_class': int(np.argmax(preds)),
                'confidence': float(np.max(preds)),
                'timestamp':  ts
            })
            prediction_queue.task_done()
        except queue.Empty:
            continue
        except Exception as e:
            print(f"⚠️ Prediction error: {e}")

    print("🛑 Prediction thread stopped")

if USE_THREADING:
    pred_thread = threading.Thread(target=prediction_worker, daemon=True)
    pred_thread.start()

# ==================== MEDIAPIPE SETUP ====================
print("📂 Loading MediaPipe Hand Landmarker...")
MODEL_PATH   = 'hand_landmarker.task'
base_options = python.BaseOptions(model_asset_path=MODEL_PATH)
options      = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=MP_DETECTION_CONF,
    min_hand_presence_confidence=MP_DETECTION_CONF,
    min_tracking_confidence=MP_TRACKING_CONF
)
try:
    detector = vision.HandLandmarker.create_from_options(options)
    print("✅ MediaPipe Hand Landmarker loaded")
except Exception as e:
    print(f"❌ Error loading hand landmarker: {e}")
    print("📥 Download: https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
    exit(1)

if not SKIP_HAND_DRAWING:
    _CONNECTIONS = [
        (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)
    ]
    def draw_hand_landmarks(frame, lms, w, h):
        for s, e in _CONNECTIONS:
            cv2.line(frame,
                     (int(lms[s].x*w), int(lms[s].y*h)),
                     (int(lms[e].x*w), int(lms[e].y*h)),
                     (0, 255, 0), 2)
        for lm in lms:
            cv2.circle(frame, (int(lm.x*w), int(lm.y*h)), 4, (0, 0, 255), -1)

print("✅ MediaPipe ready")

# ==================== CAMERA SETUP ====================
print(f"📹 Initializing camera: {CAMERA_WIDTH}x{CAMERA_HEIGHT} @ {CAMERA_FPS}fps")

if IS_RPI:
    try:
        r = subprocess.run(['libcamera-hello', '--list-cameras'], capture_output=True, timeout=2)
        if r.returncode == 0:
            print("✅ libcamera detected")
    except:
        pass
    cap = cv2.VideoCapture(0, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc('M', 'J', 'P', 'G'))
else:
    cap = cv2.VideoCapture(0)

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAMERA_WIDTH)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
cap.set(cv2.CAP_PROP_FPS,          CAMERA_FPS)
cap.set(cv2.CAP_PROP_BUFFERSIZE,   CAMERA_BUFFER)

actual_w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
actual_h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
actual_fps = int(cap.get(cv2.CAP_PROP_FPS))
print(f"✅ Camera initialized: {actual_w}x{actual_h} @ {actual_fps}fps")

display_w = int(CAMERA_WIDTH  * DISPLAY_SCALE)
display_h = int(CAMERA_HEIGHT * DISPLAY_SCALE)

frame_times = deque(maxlen=30)
debug_mode  = False

print(f"\n{'='*60}")
print(f"🎮 GESTURE CONTROL - {'RASPBERRY PI 5' if IS_RPI else 'DESKTOP'}")
print(f"{'='*60}")
print(f"  G0 → Left click (repeats every {CLICK_REPEAT_INTERVAL}s while held)")
print(f"  G1 → Right click")
print(f"  G2 → On-Screen Keyboard")
print(f"  G3 → Neutral (idle)")
print(f"  G4 → Cursor movement")
print(f"  G5 → Hold-drag (left held + cursor)")
print(f"\n  ESC: Quit  |  R: Reset cursor anchor  |  D: Debug")
print(f"{'='*60}\n")

# ==================== ALWAYS-VISIBLE MODE TAB ====================
TAB_HEIGHT     = 28
TAB_FONT_SCALE = 0.55 if IS_RPI else 0.65
TAB_THICKNESS  = 1    if IS_RPI else 2

MODE_COLORS = {
    "WAITING":  (80,  80,  80),
    "CURSOR":   (255, 220,   0),
    "DRAG":     (220,  60, 220),
    "NEUTRAL":  (140, 140, 140),
    "COMMAND":  (0,   220,  80),
    "CLICKING": (0,   220,  80),   # G0 active and repeating
    "NO HAND":  (0,     0, 200),
}

def draw_mode_tab(frame, mode_text, extra=""):
    fh, fw = frame.shape[:2]
    color  = MODE_COLORS.get(mode_text, (180, 180, 180))
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, fh - TAB_HEIGHT), (fw, fh), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
    label = f"  {mode_text}" + (f"  |  {extra}" if extra else "")
    cv2.putText(frame, label, (4, fh - 8),
                cv2.FONT_HERSHEY_SIMPLEX, TAB_FONT_SCALE, color, TAB_THICKNESS, cv2.LINE_AA)

# ==================== CURSOR MOVEMENT (shared by G4 and G5) ====================
# landmark_id: 8 = index fingertip (G4), 4 = thumb tip (G5)
def run_cursor(hand_landmarks, dt, landmark_id=8):
    global static_neutral_x, static_neutral_y, static_rest_timer

    tip    = hand_landmarks[landmark_id]
    fx, fy = tip.x, tip.y

    if static_neutral_x is None:
        static_neutral_x, static_neutral_y = fx, fy

    dx = fx - static_neutral_x
    dy = fy - static_neutral_y

    if abs(dx) < STATIC_DEAD_ZONE: dx = 0
    if abs(dy) < STATIC_DEAD_ZONE: dy = 0

    if dx == 0 and dy == 0:
        static_rest_timer += dt
        if static_rest_timer >= STATIC_REST_TIME:
            static_neutral_x = (1 - STATIC_ADAPT_RATE) * static_neutral_x + STATIC_ADAPT_RATE * fx
            static_neutral_y = (1 - STATIC_ADAPT_RATE) * static_neutral_y + STATIC_ADAPT_RATE * fy
    else:
        static_rest_timer = 0

    vx = np.clip(dx * STATIC_SPEED_SCALE, -STATIC_MAX_SPEED, STATIC_MAX_SPEED)
    vy = np.clip(dy * STATIC_SPEED_SCALE, -STATIC_MAX_SPEED, STATIC_MAX_SPEED)

    cx, cy = get_cursor_pos()
    fast_move_cursor(
        max(0, min(SCREEN_W - 1, cx + vx)),
        max(0, min(SCREEN_H - 1, cy + vy))
    )
    return fx, fy

# ==================== HELPERS ====================
def reset_click_state():
    global click_state, last_click_fired, confirm_buffer, release_buffer
    click_state      = "IDLE"
    last_click_fired = 0.0
    confirm_buffer.clear()
    release_buffer.clear()

def release_drag_if_active(reason=""):
    global drag_active
    if drag_active:
        mouse_up('left')
        drag_active = False
        if reason:
            print(f"🔓 Drag released — {reason}")

def reset_cursor_anchor():
    global static_neutral_x, static_neutral_y, static_rest_timer
    static_neutral_x = None
    static_neutral_y = None
    static_rest_timer = 0

# ==================== MAIN LOOP ====================
global_timestamp = 0
tab_text  = "WAITING"
tab_extra = ""

try:
    while True:
        loop_start = time.time()

        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.flip(frame, 1)
        fh, fw = frame.shape[:2]

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        frame_count      += 1
        global_timestamp += 1

        detection_result = detector.detect_for_video(mp_image, global_timestamp)

        current_time = time.time()
        dt           = current_time - prev_time
        prev_time    = current_time

        # Drain prediction results from async thread
        while not result_queue.empty():
            try:
                res = result_queue.get_nowait()
                latest_prediction      = res
                latest_prediction_time = res['timestamp']
                prediction_history.append((res['pred_class'], res['confidence']))
            except queue.Empty:
                break

        # ================================================================
        #  HAND DETECTED
        # ================================================================
        if detection_result.hand_landmarks and len(detection_result.hand_landmarks) > 0:
            hand_landmarks = detection_result.hand_landmarks[0]

            raw_landmarks = []
            for idx in SELECTED_LANDMARKS:
                lm = hand_landmarks[idx]
                raw_landmarks.extend([lm.x, lm.y])

            processed_landmarks = normalize_landmarks(raw_landmarks)

            landmark_buffer.append(processed_landmarks)
            smoothed_lm = (np.mean(landmark_buffer, axis=0)
                           if len(landmark_buffer) >= LANDMARK_SMOOTHING
                           else processed_landmarks)

            sequence.append(smoothed_lm)
            if len(sequence) > SEQUENCE_LENGTH:
                sequence.pop(0)

            if not SKIP_HAND_DRAWING:
                draw_hand_landmarks(frame, hand_landmarks, fw, fh)

            if (len(sequence) == SEQUENCE_LENGTH and USE_THREADING and
                    frame_count % PREDICTION_EVERY_N_FRAMES == 0):
                try:
                    prediction_queue.put_nowait(
                        (np.array(sequence, dtype=np.float32), current_time))
                except queue.Full:
                    pass

            text  = "INIT"
            color = (200, 200, 200)

            if latest_prediction is not None:
                pred_class = latest_prediction['pred_class']
                max_conf   = latest_prediction['confidence']

                if len(prediction_history) >= MIN_CONFIDENCE_SAMPLES:
                    recent_preds = [p[0] for p in prediction_history]
                    recent_confs = [p[1] for p in prediction_history]
                    pred_counts  = Counter(recent_preds)
                    smoothed_pred, cnt = pred_counts.most_common(1)[0]
                    avg_conf    = float(np.mean(recent_confs))
                    consistency = cnt / len(recent_preds)
                else:
                    smoothed_pred = pred_class
                    avg_conf      = max_conf
                    consistency   = 0.0

                if debug_mode:
                    cv2.putText(frame, f"P:{smoothed_pred} C:{avg_conf:.2f} CS:{click_state}",
                                (5, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
                    cv2.putText(frame, f"M:{current_mode} DR:{drag_active}",
                                (5, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)

                # ---- Low confidence → WAITING ----
                if avg_conf < CONFIDENCE_THRESHOLD or consistency < 0.4:
                    release_drag_if_active("low confidence")
                    reset_click_state()
                    current_mode = "WAITING"
                    text  = "LOW CONF"
                    color = (128, 128, 128)
                    tab_text, tab_extra = "WAITING", f"conf:{avg_conf:.2f}"

                # ================================================================
                #  G4 — CURSOR MODE
                # ================================================================
                elif smoothed_pred == CURSOR_GESTURE_ID:
                    release_drag_if_active("switched to G4")
                    reset_click_state()

                    if current_mode != "CURSOR":
                        mode_transition_frames += 1
                        if mode_transition_frames >= MODE_TRANSITION_THRESHOLD:
                            current_mode = "CURSOR"
                            reset_cursor_anchor()
                    else:
                        mode_transition_frames = 0

                    text  = "CURSOR"
                    color = (0, 255, 255)
                    tab_text, tab_extra = "CURSOR", "G4"

                    fx, fy = run_cursor(hand_landmarks, dt, landmark_id=8)
                    if not SKIP_VISUAL_FEEDBACK:
                        # Fingertip dot
                        cv2.circle(frame, (int(fx * fw), int(fy * fh)), 6, (0, 255, 0), -1)
                        # Dead zone bounding box (only when anchor is set)
                        if static_neutral_x is not None:
                            nx = int(static_neutral_x * fw)
                            ny = int(static_neutral_y * fh)
                            dz_px_x = int(STATIC_DEAD_ZONE * fw)
                            dz_px_y = int(STATIC_DEAD_ZONE * fh)
                            cv2.rectangle(frame,
                                          (nx - dz_px_x, ny - dz_px_y),
                                          (nx + dz_px_x, ny + dz_px_y),
                                          (0, 255, 255), 1)
                            # Crosshair at anchor centre
                            cv2.line(frame, (nx - 5, ny), (nx + 5, ny), (0, 255, 255), 1)
                            cv2.line(frame, (nx, ny - 5), (nx, ny + 5), (0, 255, 255), 1)

                # ================================================================
                #  G5 — HOLD-DRAG MODE
                # ================================================================
                elif smoothed_pred == DRAG_GESTURE_ID:
                    reset_click_state()

                    if current_mode != "DRAG":
                        mode_transition_frames += 1
                        if mode_transition_frames >= MODE_TRANSITION_THRESHOLD:
                            current_mode = "DRAG"
                            reset_cursor_anchor()
                            if not drag_active:
                                mouse_down('left')
                                drag_active = True
                                print("🔒 Drag started (G5)")
                    else:
                        mode_transition_frames = 0

                    text  = "DRAG"
                    color = (220, 60, 220)

                    if consistency >= DRAG_CONSISTENCY_THRESHOLD:
                        fx, fy = run_cursor(hand_landmarks, dt, landmark_id=4)
                        tab_text, tab_extra = "DRAG", "G5 L-held"
                        if not SKIP_VISUAL_FEEDBACK:
                            # Thumb tip dot
                            cv2.circle(frame, (int(fx * fw), int(fy * fh)), 8, (220, 60, 220), -1)
                            # Dead zone bounding box (same as G4)
                            if static_neutral_x is not None:
                                nx = int(static_neutral_x * fw)
                                ny = int(static_neutral_y * fh)
                                dz_px_x = int(STATIC_DEAD_ZONE * fw)
                                dz_px_y = int(STATIC_DEAD_ZONE * fh)
                                cv2.rectangle(frame,
                                              (nx - dz_px_x, ny - dz_px_y),
                                              (nx + dz_px_x, ny + dz_px_y),
                                              (220, 60, 220), 1)
                                cv2.line(frame, (nx - 5, ny), (nx + 5, ny), (220, 60, 220), 1)
                                cv2.line(frame, (nx, ny - 5), (nx, ny + 5), (220, 60, 220), 1)
                    else:
                        reset_cursor_anchor()
                        tab_text, tab_extra = "DRAG", "freezing..."
                        if not SKIP_VISUAL_FEEDBACK:
                            tip = hand_landmarks[4]  # thumb tip
                            cv2.circle(frame, (int(tip.x * fw), int(tip.y * fh)), 8, (100, 100, 100), -1)

                # ================================================================
                #  G3 — NEUTRAL (idle)
                # ================================================================
                elif smoothed_pred == NEUTRAL_GESTURE_ID:
                    release_drag_if_active("neutral G3")
                    reset_click_state()

                    if current_mode != "NEUTRAL":
                        mode_transition_frames += 1
                        if mode_transition_frames >= MODE_TRANSITION_THRESHOLD:
                            current_mode = "NEUTRAL"
                    else:
                        mode_transition_frames = 0

                    text  = "NEUTRAL"
                    color = (180, 180, 180)
                    tab_text, tab_extra = "NEUTRAL", "G3"

                # ================================================================
                #  G0, G1, G2 — COMMAND GESTURES
                # ================================================================
                else:
                    release_drag_if_active("command gesture")

                    if current_mode != "COMMAND":
                        mode_transition_frames += 1
                        if mode_transition_frames >= MODE_TRANSITION_THRESHOLD:
                            current_mode = "COMMAND"
                    else:
                        mode_transition_frames = 0

                    # ================================================================
                    #  G0 — Left click (fires immediately, repeats while held)
                    #
                    #  1. confirm_buffer fills → enter CLICKING, fire first click,
                    #     clear buffer so same fill can't re-trigger next frame.
                    #  2. Every CLICK_REPEAT_INTERVAL seconds while G0 stays active,
                    #     fire another click.
                    #  3. G0 absent for GESTURE_RELEASE_FRAMES → reset to IDLE.
                    # ================================================================
                    if smoothed_pred == LEFT_CLICK_ID:

                        # Accumulate confirm frames; G0 active so clear release buffer
                        confirm_buffer.append(LEFT_CLICK_ID)
                        if len(confirm_buffer) > GESTURE_CONFIRM_FRAMES:
                            confirm_buffer.pop(0)
                        release_buffer.clear()

                        confirmed = (
                            len(confirm_buffer) >= GESTURE_CONFIRM_FRAMES and
                            confirm_buffer.count(LEFT_CLICK_ID) >= GESTURE_CONFIRM_FRAMES
                        )

                        if confirmed and click_state == "IDLE":
                            # First confirmation — fire immediately, enter CLICKING.
                            # Clear buffer so same fill can't re-fire next frame.
                            mouse_click('left')
                            print("✅ Left click")
                            click_state      = "CLICKING"
                            last_click_fired = current_time
                            confirm_buffer.clear()

                        elif click_state == "CLICKING":
                            # G0 still held — fire repeat clicks on interval
                            if current_time - last_click_fired >= CLICK_REPEAT_INTERVAL:
                                mouse_click('left')
                                print("🔁 Repeat left click")
                                last_click_fired = current_time

                        text  = "L CLICK"
                        color = (0, 220, 80)
                        tab_text, tab_extra = "CLICKING", "G0"

                    # ---- G1: Right click ----
                    elif smoothed_pred == RIGHT_CLICK_ID:
                        reset_click_state()

                        confirm_buffer.append(RIGHT_CLICK_ID)
                        if len(confirm_buffer) > GESTURE_CONFIRM_FRAMES:
                            confirm_buffer.pop(0)

                        if (len(confirm_buffer) >= GESTURE_CONFIRM_FRAMES and
                                confirm_buffer.count(RIGHT_CLICK_ID) >= GESTURE_CONFIRM_FRAMES and
                                prev_smoothed_pred != RIGHT_CLICK_ID):
                            mouse_click('right')
                            print("✅ Right click")
                            confirm_buffer.clear()

                        text  = "R CLICK"
                        color = (0, 165, 255)
                        tab_text, tab_extra = "COMMAND", "G1"

                    # ---- G2: On-Screen Keyboard ----
                    elif smoothed_pred == OSK_ID:
                        reset_click_state()

                        confirm_buffer.append(OSK_ID)
                        if len(confirm_buffer) > GESTURE_CONFIRM_FRAMES:
                            confirm_buffer.pop(0)

                        if (len(confirm_buffer) >= GESTURE_CONFIRM_FRAMES and
                                confirm_buffer.count(OSK_ID) >= GESTURE_CONFIRM_FRAMES and
                                prev_smoothed_pred != OSK_ID and
                                (current_time - last_osk_time) > OSK_COOLDOWN):
                            open_osk()
                            last_osk_time = current_time
                            confirm_buffer.clear()

                        text  = "OSK"
                        color = (255, 200, 0)
                        tab_text, tab_extra = "COMMAND", "G2"

                    else:
                        text  = f"G{smoothed_pred}"
                        color = (200, 200, 200)
                        tab_text, tab_extra = "COMMAND", text

                # Track previous prediction for leading-edge detection
                prev_smoothed_pred = smoothed_pred

                # ================================================================
                #  G0 RELEASE DETECTION
                #  G0 gone while CLICKING → accumulate release frames,
                #  then reset so a fresh G0 starts a new click sequence.
                # ================================================================
                if click_state == "CLICKING" and smoothed_pred != LEFT_CLICK_ID:
                    release_buffer.append(1)
                    if len(release_buffer) >= GESTURE_RELEASE_FRAMES:
                        print("🖱️ G0 released")
                        reset_click_state()

                fs = 0.5 if IS_RPI else 0.8
                cv2.putText(frame, text, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, fs, color, 2)

        # ================================================================
        #  NO HAND DETECTED
        # ================================================================
        else:
            release_drag_if_active("hand lost")
            reset_click_state()

            sequence.clear()
            prediction_history.clear()
            landmark_buffer.clear()
            reset_cursor_anchor()
            prev_smoothed_pred = None
            current_mode       = "WAITING"
            tab_text, tab_extra = "NO HAND", ""

            fs = 0.5 if IS_RPI else 0.8
            cv2.putText(frame, "NO HAND", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 255), 2)

        # ================================================================
        #  FPS COUNTER
        # ================================================================
        frame_time = time.time() - loop_start
        frame_times.append(frame_time)
        fps = 1 / np.mean(frame_times) if frame_times else 0

        fps_color = (0, 255, 0) if fps >= 28 else (0, 255, 255) if fps >= 20 else (0, 0, 255)
        if SHOW_FPS:
            cv2.putText(frame, f"FPS:{fps:.1f}", (fw - 100, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_color, 2)

        draw_mode_tab(frame, tab_text, tab_extra)

        if DISPLAY_ENABLED:
            disp = cv2.resize(frame, (display_w, display_h)) if DISPLAY_SCALE != 1.0 else frame
            cv2.imshow("Gesture Control", disp)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break
        elif key == ord('r'):
            reset_cursor_anchor()
            print("🔄 Cursor anchor reset")
        elif key == ord('d'):
            debug_mode = not debug_mode
            print(f"🐛 Debug mode: {'ON' if debug_mode else 'OFF'}")

except KeyboardInterrupt:
    print("\n⚠️ Interrupted")

finally:
    print("\n🛑 Shutting down...")
    release_drag_if_active("shutdown")
    prediction_thread_running = False
    if USE_THREADING:
        prediction_queue.put(None)
        pred_thread.join(timeout=1)
    detector.close()
    cap.release()
    cv2.destroyAllWindows()
    if frame_times:
        print(f"📊 Avg FPS: {1/np.mean(frame_times):.1f}")
    print("✅ Done")