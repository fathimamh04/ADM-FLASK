import os 
import cv2 
import time
import numpy as np
import threading
import sqlite3 
import datetime 
import random
from flask import Flask, Response, render_template, jsonify, send_from_directory, url_for, redirect, request, flash, session, has_request_context
from flask_login import LoginManager, UserMixin, login_user as auth_login_user, login_required, logout_user, current_user 
from werkzeug.security import generate_password_hash, check_password_hash
from ultralytics import YOLO
from flask_mail import Mail, Message
import re
from dotenv import load_dotenv
import torch
import torchvision.transforms as transforms
from PIL import Image
import stable_hopenetlite
import torch.nn.functional as F
import onnxruntime as ort

load_dotenv()
# Configuration
CAMERA_INDEX = 0
MODEL_RELATIVE_PATH = r'models\best_4_72.onnx' 
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_RELATIVE_PATH)

DIAGNOSTIC_MODE = False 
DEFAULT_CONFIDENCE_THRESHOLD = 0.55 
IOU_THRESHOLD = 0.45 
CLASS_SPECIFIC_CONFIDENCE = {'mobile_phone': 0.75, 'smoking': 0.70, 'drowsy': 0.40, 'no_seatbelt': 0.20}
INCIDENTS_DB = 'incidents.db'
CAPTURE_DIR = 'captured_incidents'
os.makedirs(CAPTURE_DIR, exist_ok=True)
DROWSY_DURATION_THRESHOLD = 5.0 
CRITICAL_DROWSY_THRESHOLD = 10.0  # Alert admin after 10 seconds of drowsiness

CAPTURE_COOLDOWN_SECONDS = 60.0
LAST_CAPTURE_TIME = {cls: 0.0 for cls in ['drowsy', 'no_seatbelt', 'smoking', 'mobile_phone']}

BACKENDS_TO_TRY = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_VFW, 0]
CRITICAL_CLASSES = ['drowsy', 'no_seatbelt', 'smoking', 'mobile_phone']

# Violation fine mapping
VIOLATION_FINE_MAP = {
    "no_seatbelt": 500,
    "mobile_phone": 1000,
    "smoking": 750,
    "drowsy": 0,  # no fine for drowsiness
    "head_turn_distraction": 100
}

# Global state for alert status tracking (per user)
# {user_id: {'drowsy': bool, 'warning': bool, 'head_turn': bool}}
user_alert_status = {}
user_alert_lock = threading.Lock()

# Global state for user locations
current_user_locations = {}  # Store GPS location per user: {user_id: {latitude, longitude, accuracy, timestamp}}


app = Flask(__name__)
app.config['SECRET_KEY'] = 'your_super_secret_key_98765'  # keep as is

# Flask-Mail configuration
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USE_SSL'] = False
app.config['MAIL_USERNAME'] = os.getenv("MAIL_USERNAME")
app.config['MAIL_PASSWORD'] = os.getenv("MAIL_PASSWORD")
app.config['MAIL_DEFAULT_SENDER'] = os.getenv("MAIL_USERNAME")

mail = Mail(app)


login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login_common'

# Model Load
try:
    print(f"Loading optimized YOLO ONNX model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    MODEL_LOADED = True
except Exception:
    model = None
    MODEL_LOADED = False

# Face detection model (YOLOv8n-Face, ONNX)
FACE_MODEL_PATH = os.path.join("models", "yolov8n-face.onnx")

try:
    face_detector = ort.InferenceSession(FACE_MODEL_PATH, providers=["CPUExecutionProvider"])
    print("YOLO face detector ready")
except Exception as e:
    print(f"Failed to load face model: {e}")
    face_detector = None

# Head turn distraction model (ShuffleNet)
HEAD_MODEL_PATH = os.path.join("models", "shuff_epoch_120.pkl")
head_turn_model_loaded = False
head_pose_model = None

try:
    head_pose_model = stable_hopenetlite.shufflenet_v2_x1_0()
    state = torch.load(HEAD_MODEL_PATH, map_location="cpu")
    head_pose_model.load_state_dict(state, strict=False)
    head_pose_model.eval()
    head_turn_model_loaded = True
    print("Head turn distraction model ready")
except Exception as e:
    print("Head turn distraction model failed:", e)

pose_transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

idx_tensor = torch.arange(66, dtype=torch.float32)

def get_yaw(frame):
    try:
        # Validate input
        if frame is None or frame.size == 0:
            print("get_yaw(): Empty frame detected")
            return None

        # Convert to RGB safely
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # PIL conversion must be valid
        pil_img = Image.fromarray(img)
        tensor = pose_transform(pil_img).unsqueeze(0)

        # Forward pass
        with torch.no_grad():
            y, p, r = head_pose_model(tensor)

        # Convert logits to yaw angle in degrees
        yaw_prob = F.softmax(y, dim=1)
        yaw = torch.sum(yaw_prob * idx_tensor) * 3 - 99  # 66 bins × 3° each

        # Reject unrealistic outliers (model noise)
        yaw = float(yaw)
        if yaw < -120 or yaw > 120:
            print(f"Yaw out-of-range discarded: {yaw}")
            return None

        print(f"Yaw: {yaw:.2f}")
        return yaw

    except Exception as e:
        print(f"get_yaw() failed: {e}")
        return None

# =======================================================
#             2. USER/DB UTILITIES (Multi-Table)
# =======================================================

class User(UserMixin):
    """Unified User class for Flask-Login."""
    def __init__(self, id, username, role):
        self.id = id # This will be 'user_1' or 'admin_1'
        self.username = username
        self.role = role

import sqlite3
from werkzeug.security import generate_password_hash

INCIDENTS_DB = "incidents.db"

def init_db():
    conn = sqlite3.connect(INCIDENTS_DB, timeout=10, check_same_thread=False)
    cursor = conn.cursor()

    # Enable WAL (Write-Ahead Logging) for concurrency
    cursor.execute("PRAGMA journal_mode=WAL;")

    # USERS TABLE
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            name TEXT,
            email TEXT UNIQUE,
            created_by_admin INTEGER DEFAULT 1,
            FOREIGN KEY(created_by_admin) REFERENCES admin(id)
        )
    ''')

    # ADMIN TABLE
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS admin (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            name TEXT,
            email TEXT UNIQUE
        )
    ''')

    # --- INCIDENTS TABLE VALIDATION ---
    cursor.execute("PRAGMA table_info(incidents)")
    existing_columns = [col[1] for col in cursor.fetchall()]

    required_columns = {"id", "timestamp", "class_name", "confidence", "image_path", "user_id",
                        "email_status", "fine_status", "fine_amount", "incident_type", "location"}

    # If incidents table exists but is outdated, drop and recreate it
    if existing_columns and not required_columns.issubset(set(existing_columns)):
        print("Old incidents table missing columns. Recreating with updated schema...")
        cursor.execute("DROP TABLE IF EXISTS incidents")

    # Create incidents table (always ensures latest structure)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS incidents (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            class_name TEXT NOT NULL,
            confidence REAL NOT NULL,
            image_path TEXT NOT NULL,
            user_id INTEGER,
            email_status TEXT DEFAULT 'Pending',
            fine_status TEXT DEFAULT 'Unpaid',
            fine_amount INTEGER DEFAULT 0,
            incident_type TEXT,
            location TEXT,
            FOREIGN KEY(user_id) REFERENCES users(id)
        )
    ''')
    print("Incidents table verified or recreated successfully.")

    # Ensure admin account exists
    cursor.execute("SELECT id FROM admin WHERE username='admin'")
    if not cursor.fetchone():
        hashed_password = generate_password_hash("adminpass")
        cursor.execute("""
            INSERT INTO admin (username, password_hash, name, email)
            VALUES (?, ?, ?, ?)
        """, ('admin', hashed_password, 'System Administrator', app.config['MAIL_USERNAME']))
        print("Default admin account created.")

    conn.commit()
    conn.close()
    print("Database initialized successfully with WAL mode.")

@login_manager.user_loader
def load_user(user_id):
    """Loads a user from the session, checking both tables."""
    conn = sqlite3.connect(INCIDENTS_DB)
    cursor = conn.cursor()
    
    if user_id.startswith('admin_'):
        admin_id = user_id.split('_')[1]
        cursor.execute("SELECT id, username FROM admin WHERE id=?", (admin_id,))
        user_data = cursor.fetchone()
        conn.close()
        if user_data:
            return User(f"admin_{user_data[0]}", user_data[1], 'admin')
            
    elif user_id.startswith('user_'):
        driver_id = user_id.split('_')[1]
        cursor.execute("SELECT id, username FROM users WHERE id=?", (driver_id,))
        user_data = cursor.fetchone()
        conn.close()
        if user_data:
            return User(f"user_{user_data[0]}", user_data[1], 'user')
            
    conn.close()
    return None

def add_user(username, password, name, email, created_by_admin=1):
    """Admin-only function for adding new users."""
    conn = None
    try:
        conn = sqlite3.connect(INCIDENTS_DB, timeout=10, check_same_thread=False)
        cursor = conn.cursor()
        cursor.execute("PRAGMA journal_mode=WAL;")

        hashed_password = generate_password_hash(password)
        cursor.execute("""
            INSERT INTO users (username, password_hash, name, email, created_by_admin)
            VALUES (?, ?, ?, ?, ?)
        """, (username, hashed_password, name, email, created_by_admin))

        conn.commit()
        print(f"User '{username}' added successfully.")
        return True
    except sqlite3.IntegrityError:
        print("Username or email already exists.")
        return False
    except Exception as e:
        print(f"Error adding user: {e}")
        return False
    finally:
        if conn:
            conn.close()

def find_user_by_email(email):
    """Checks both tables for an email and returns the table name and ID."""
    conn = sqlite3.connect(INCIDENTS_DB)
    cursor = conn.cursor()
    
    # Check users table first
    cursor.execute("SELECT id FROM users WHERE email=?", (email,))
    user = cursor.fetchone()
    if user:
        conn.close()
        return 'users', user[0]
        
    # If not found, check admin table
    cursor.execute("SELECT id FROM admin WHERE email=?", (email,))
    admin = cursor.fetchone()
    if admin:
        conn.close()
        return 'admin', admin[0]
        
    conn.close()
    return None, None

def update_password_in_db(table_name, user_id, new_password_hash):
    """Updates the password in the correct table."""
    # Security check to prevent SQL injection on table name
    if table_name not in ['users', 'admin']:
        return False
        
    try:
        conn = sqlite3.connect(INCIDENTS_DB)
        cursor = conn.cursor()
        # Use an f-string safely; table_name is internally controlled ('users' or 'admin')
        cursor.execute(f"UPDATE {table_name} SET password_hash = ? WHERE id = ?", 
                       (new_password_hash, user_id))
        conn.commit()
        conn.close()
        return True
    except Exception as e:
        print(f"Error updating password: {e}")
        return False

def log_incident(frame, class_name, confidence, user_id=None):
    """Logs the incident, saves image, and sends fine email automatically."""
    global LAST_CAPTURE_TIME
    current_time = time.time()

    # --- SKIP HEAD TURN DISTRACTION (not a violation) ---
    if class_name == 'head_turn':
        print(f"Head turn distraction detected but not logged (monitoring only)")
        return

    # --- COOLDOWN CHECK (skip for drowsy) ---
    if class_name != 'drowsy' and current_time - LAST_CAPTURE_TIME[class_name] < CAPTURE_COOLDOWN_SECONDS:
        print(f"Cooldown active for {class_name}, skipping capture")
        return

    timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    file_name = f"{class_name}_{timestamp_str}.jpg"
    file_path = os.path.join(CAPTURE_DIR, file_name)

    try:
        # Save image for all violations (including non-drowsy)
        if frame is not None and frame.size > 0:
            success = cv2.imwrite(file_path, frame)
            if success:
                print(f"Image saved: {file_name}")
            else:
                print(f"Failed to save image: {file_name}")
                return  # Don't log incident if image save fails
        else:
            print(f"Invalid frame for {class_name}, skipping")
            return

        # Update cooldown timer
        LAST_CAPTURE_TIME[class_name] = current_time

        # Insert into database with all required fields
        conn = sqlite3.connect(INCIDENTS_DB, timeout=10)
        cursor = conn.cursor()
        fine_amount = VIOLATION_FINE_MAP.get(class_name, 0)
        
        cursor.execute("""
            INSERT INTO incidents (timestamp, class_name, confidence, image_path, user_id, email_status, fine_status, fine_amount)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (timestamp_str, class_name, confidence, file_name, user_id, "Pending", "Unpaid", fine_amount))

        conn.commit()
        incident_id = cursor.lastrowid
        conn.close()

        print(f"Incident logged: {file_name} (user_id={user_id or 'None'}, fine=₹{fine_amount})")

        # Send email for violations with fines (skip drowsy)
        if class_name != "drowsy" and user_id and fine_amount > 0:
            print(f"Queuing email for {class_name} violation to user {user_id}")
            threading.Thread(
                target=send_violation_email,
                args=(user_id, class_name, file_name, incident_id),
                daemon=True
            ).start()
        else:
            if class_name == "drowsy":
                print(f"Drowsy detection logged (no email sent)")
            elif not user_id:
                print(f"No user_id - email not sent")
            elif fine_amount == 0:
                print(f"No fine for {class_name} - email not sent")

    except Exception as e:
        print(f"Error logging incident: {e}")
        import traceback
        traceback.print_exc()

def send_violation_email(user_id, class_name, image_filename, incident_id):
    """
    Sends violation fine email to user and updates DB email_status.
    Runs in background thread with proper Flask app context.
    """
    try:
        # Create app context for background thread
        with app.app_context():
            # Fetch user info from database
            conn = sqlite3.connect(INCIDENTS_DB, timeout=10)
            cursor = conn.cursor()
            cursor.execute("SELECT name, email FROM users WHERE id=?", (user_id,))
            user_data = cursor.fetchone()
            conn.close()

            # Validate user exists
            if not user_data:
                print(f" No user found with ID {user_id}. Email not sent.")
                # Update DB to reflect failure
                conn = sqlite3.connect(INCIDENTS_DB, timeout=10)
                cursor = conn.cursor()
                cursor.execute("UPDATE incidents SET email_status=? WHERE id=?", ("Failed - User Not Found", incident_id))
                conn.commit()
                conn.close()
                return

            name, email = user_data
            
            # Validate email address
            if not email or '@' not in email:
                print(f" Invalid email address for user {user_id}: {email}")
                conn = sqlite3.connect(INCIDENTS_DB, timeout=10)
                cursor = conn.cursor()
                cursor.execute("UPDATE incidents SET email_status=? WHERE id=?", ("Failed - Invalid Email", incident_id))
                conn.commit()
                conn.close()
                return

            # Get fine amount and format violation name
            fine_amount = VIOLATION_FINE_MAP.get(class_name, 0)
            violation_name = class_name.replace("_", " ").title()

            # Compose the email message
            msg = Message(
                subject=f"Traffic Violation Notice - {violation_name}",
                sender=app.config['MAIL_USERNAME'],
                recipients=[email]
            )

            # Email body with violation details
            msg.body = f"""Dear {name},

A traffic violation has been detected by the ADMS system associated with your account.

Violation Type: {violation_name}
Fine Amount: ₹{fine_amount}
Date & Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Please pay the fine within 7 days to avoid additional penalties.

Thank you for your cooperation.

Regards,
ADMS Enforcement System
"""

            # Attach violation image if it exists
            image_path = os.path.join(CAPTURE_DIR, image_filename)
            if os.path.exists(image_path):
                try:
                    with open(image_path, 'rb') as img:
                        msg.attach(image_filename, "image/jpeg", img.read())
                    print(f"✅ Image attached: {image_filename}")
                except Exception as img_error:
                    print(f"❌ Failed to attach image: {img_error}")
                    import traceback
                    traceback.print_exc()
                    # Continue sending email without image
            else:
                print(f"⚠️ Image not found: {image_path}")

            # Send the email
            mail.send(msg)
            print(f"Email sent successfully to {email} for {violation_name} (₹{fine_amount})")

            # Update database with success status
            conn = sqlite3.connect(INCIDENTS_DB, timeout=10)
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE incidents 
                SET email_status=?, fine_amount=?, fine_status=? 
                WHERE id=?
            """, ("Sent", fine_amount, "Unpaid", incident_id))
            conn.commit()
            conn.close()

    except Exception as e:
        # Handle any errors during email sending
        error_msg = str(e)
        print(f"Email send failed for user {user_id}: {error_msg}")
        
        try:
            # Update database with failure status
            conn = sqlite3.connect(INCIDENTS_DB, timeout=10)
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE incidents SET email_status=? WHERE id=?", 
                (f"Failed - {error_msg[:50]}", incident_id)
            )
            conn.commit()
            conn.close()
        except Exception as db_error:
            print(f"Failed to update DB after email error: {db_error}")

def send_critical_drowsy_alert(user_id, elapsed_time, image_filename=None):
    """
    Sends critical drowsy alert to admin when user is drowsy > 10 seconds.
    Includes location and image evidence.
    Runs in background thread with proper Flask app context.
    """
    try:
        with app.app_context():
            # Validate email configuration
            if not app.config.get('MAIL_USERNAME') or not app.config.get('MAIL_PASSWORD'):
                print("Email credentials not configured. Check .env file.")
                return
            
            # Fetch user and admin info from database
            conn = sqlite3.connect(INCIDENTS_DB, timeout=10)
            cursor = conn.cursor()
            cursor.execute("SELECT name, email FROM users WHERE id=?", (user_id,))
            user_data = cursor.fetchone()
            cursor.execute("SELECT email FROM admin LIMIT 1")
            admin_data = cursor.fetchone()
            conn.close()

            if not user_data:
                print(f" No user found with ID {user_id}. Alert not sent.")
                return

            if not admin_data:
                print(f" No admin email found. Alert not sent.")
                return

            user_name, user_email = user_data
            admin_email = admin_data[0]
            
            # Validate admin email
            if not admin_email or '@' not in admin_email:
                print(f"Invalid admin email: {admin_email}")
                return
            
            current_time = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            # Get current user location (from user-specific dictionary or use "Not available")
            location_str = "Location: Not available"
            maps_link = ""
            location_json = None
            
            print(f"🔍 Checking location for user_id: {user_id} (type: {type(user_id)})")
            print(f"🔍 Current location keys: {list(current_user_locations.keys())}")
            
            user_location = current_user_locations.get(user_id)
            if user_location:
                lat = user_location.get('latitude', 'N/A')
                lng = user_location.get('longitude', 'N/A')
                location_str = f"Location: Latitude {lat}, Longitude {lng}"
                maps_link = f"https://maps.google.com/?q={lat},{lng}"
                import json
                location_json = json.dumps(user_location)
                print(f"✅ Location captured for alert (user {user_id}): {location_str}")
            else:
                print(f"⚠️ No location available for user {user_id} - will use fallback")

            # Compose the alert email to admin
            msg = Message(
                subject="🚨 CRITICAL ALERT: Driver Drowsiness Detected (>10 seconds)",
                sender=app.config['MAIL_USERNAME'],
                recipients=[admin_email]
            )

            msg.body = f"""
CRITICAL DROWSY ALERT
=====================

Driver Name: {user_name}
Driver Email: {user_email}
Drowsiness Duration: {elapsed_time:.1f} seconds
Alert Time: {current_time}
{location_str}
"""
            
            # Add Google Maps link if location is available
            if maps_link:
                msg.body += f"""
VIEW LOCATION ON GOOGLE MAPS:
{maps_link}
"""
            
            msg.body += f"""
This driver has been drowsy for more than 10 seconds!

Recommended Action:
- Check the system for live driver video feed
- Contact the driver if necessary
- Monitor for further violations

ADMS Alert System
Generated: {current_time}
"""

            # Attach drowsy image evidence if available
            if image_filename:
                image_path = os.path.join(CAPTURE_DIR, image_filename)
                if os.path.exists(image_path):
                    try:
                        with open(image_path, 'rb') as img:
                            msg.attach(image_filename, "image/jpeg", img.read())
                        print(f"✅ Image attached to critical alert: {image_filename}")
                    except Exception as img_error:
                        print(f"❌ Failed to attach image to critical alert: {img_error}")
                        import traceback
                        traceback.print_exc()
                else:
                    print(f"⚠️ Critical alert image not found: {image_path}")

            # Send the alert email
            print(f"Attempting to send alert to {admin_email}...")
            mail.send(msg)
            print(f"CRITICAL ALERT: Drowsy alert sent to admin for {user_name} ({elapsed_time:.1f}s)")

            # Log the critical alert to database with location and image
            conn = sqlite3.connect(INCIDENTS_DB, timeout=10)
            cursor = conn.cursor()
            
            # Use actual image filename or placeholder
            db_image_path = image_filename if image_filename else 'critical_drowsy_alert.jpg'
            
            cursor.execute("""
                INSERT INTO incidents 
                (user_id, class_name, confidence, image_path, incident_type, timestamp, email_status, location) 
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (user_id, 'drowsy', 1.0, db_image_path, 'Critical Drowsiness', datetime.datetime.now().isoformat(), 'Admin Notified', location_json))
            conn.commit()
            conn.close()
            print(f"✅ Critical alert logged to database with location and image")

    except Exception as e:
        error_msg = str(e)
        print(f"Critical alert failed for user {user_id}: {error_msg}")
        import traceback
        traceback.print_exc()


# --- Optimized Camera Stream Class ---
class CameraStream:
    def __init__(self, index):
        self.index = index
        self.frame = None
        self.running = False
        self.read_lock = threading.Lock()
        self.thread = threading.Thread(target=self._update_frames, daemon=True)
        self.camera = None

    def start(self):
        """Start camera capture thread if not already running."""
        if not self.running:
            self.running = True
            self.thread.start()

    def _update_frames(self):
        """Continuously read frames from the camera."""
        opened = False
        for backend in BACKENDS_TO_TRY:
            self.camera = cv2.VideoCapture(self.index + backend)
            self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            if self.camera.isOpened():
                opened = True
                print(f"Camera opened with backend {backend}")
                break
            else:
                self.camera.release()

        if not opened:
            print(" Failed to open camera.")
            self.running = False
            return

        # Read frames continuously
        while self.running:
            success, frame = self.camera.read()
            if not success:
                print(" Frame read failed, retrying...")
                time.sleep(0.05)
                continue

            # Store the latest frame (drop older ones)
            with self.read_lock:
                self.frame = frame

            # Fast polling (reduces latency)
            time.sleep(0.01)

        if self.camera and self.camera.isOpened():
            self.camera.release()
        print("📷 Camera stopped.")

    def read_frame(self):
        """Return the most recent frame."""
        with self.read_lock:
            return None if self.frame is None else self.frame.copy()

    def is_running(self):
        return self.running


camera_stream = CameraStream(CAMERA_INDEX)


# =======================================================
#              LOW-LATENCY FRAME GENERATION
# =======================================================

def generate_frames(active_user_id):
    """
    Optimized for Intel i5 CPU:
    - Starts video immediately
    - YOLO runs asynchronously (every 0.3s)
    - Logs violations with correct active_user_id
    - Drowsy alert auto resets
    - Smooth FPS (~12-15)
    """
    global current_user_locations
    
    # --- Per-session/Local state flags ---
    # These move out of global scope to prevent multi-user interference
    drowsy_start_time = None
    drowsy_alarm_active = False
    warning_active = False
    critical_drowsy_alert_sent = False
    head_turn_alert_active = False
    head_turn_start_time = None
    head_turn_alert_time = None
    
    # Initialize status for this user
    if active_user_id:
        with user_alert_lock:
            user_alert_status[active_user_id] = {
                'warning_active': False,
                'drowsy_alarm_active': False,
                'head_turn_alert_active': False
            }

    # --- Start camera immediately ---
    # Start camera IMMEDIATELY on first video request
    if not camera_stream.is_running():
        threading.Thread(target=camera_stream.start, daemon=True).start()
    # --- Show instant blank frame to eliminate delay ---
        instant = np.zeros((480, 640, 3), dtype=np.uint8)
        _, instant_buf = cv2.imencode('.jpg', instant)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
            instant_buf.tobytes() + b'\r\n')


# Do NOT sleep here (this is what caused lag)


    # --- YOLO warm-up in background ---
    def warmup_yolo():
        try:
            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            _ = model.predict(dummy, conf=0.25, iou=0.45, verbose=False)
            print("YOLO warm-up done (CPU)")
        except Exception as e:
            print(f" YOLO warm-up failed: {e}")

    threading.Thread(target=warmup_yolo, daemon=True).start()

    # --- Detection control ---
    last_result = None
    last_detection_time = 0
    detection_interval = 0.2  # Run YOLO every 0.2s (faster detection)
    print("🎥 Live stream started (optimized for i5 CPU)")

    while True:
        frame = camera_stream.read_frame()
        if frame is None:
            placeholder = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(placeholder, "Starting camera...", (150, 250),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
            _, buffer = cv2.imencode('.jpg', placeholder)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
                   buffer.tobytes() + b'\r\n')
            time.sleep(0.05)
            continue

        annotated_frame = frame.copy()
        now = time.time()

        # --- Run YOLO asynchronously every 0.3s ---
        if MODEL_LOADED and now - last_detection_time >= detection_interval:
            last_detection_time = now

            def run_detection():
                nonlocal last_result
                try:
                    results = model.predict(annotated_frame, conf=DEFAULT_CONFIDENCE_THRESHOLD,
                                            iou=IOU_THRESHOLD, verbose=False)
                    last_result = results
                except Exception as e:
                    print(f" Detection error: {e}")
                    last_result = None

            threading.Thread(target=run_detection, daemon=True).start()

        # ============================================
        # REPLACE THE DETECTION SECTION IN generate_frames()
        # ============================================

        # --- Apply YOLO detections ---
        active_classes = set()
        if last_result:
            try:
                for r in last_result:
                    annotated_frame = r.plot()
                    if r.boxes.cls.numel() == 0:
                        continue

                    for i in range(len(r.boxes.cls)):
                        cls_name = model.names[int(r.boxes.cls[i])]
                        conf_score = r.boxes.conf[i].item()
                        active_classes.add(cls_name)
                        
                        # Debug: print all detections
                        print(f"🔍 Detected: {cls_name} ({conf_score:.2f})")

                        if cls_name in CRITICAL_CLASSES:
                            threshold = CLASS_SPECIFIC_CONFIDENCE.get(cls_name, DEFAULT_CONFIDENCE_THRESHOLD)

                            if conf_score >= threshold:
                                print(f"{cls_name} PASSED threshold ({conf_score:.2f} >= {threshold:.2f})")
                                print(f"👁 active_user_id at detection: {active_user_id}")

                                # FIXED: Check cooldown via time, not flag
                                current_time = time.time()
                                time_since_last = current_time - LAST_CAPTURE_TIME[cls_name]
                                
                                if cls_name != 'drowsy':
                                    if time_since_last >= CAPTURE_COOLDOWN_SECONDS:
                                        print(f" Cooldown passed ({time_since_last:.1f}s >= {CAPTURE_COOLDOWN_SECONDS}s)")
                                        if active_user_id:
                                            print(f"📸 Calling log_incident for {cls_name}")
                                            log_incident(frame.copy(), cls_name, conf_score, user_id=active_user_id)
                                        else:
                                            print(" No active user context — skipping capture.")
                                    else:
                                        print(f"⏳ Cooldown active ({time_since_last:.1f}s / {CAPTURE_COOLDOWN_SECONDS}s)")

                                # --- Drowsiness handling ---
                                if cls_name == 'drowsy':
                                    if drowsy_start_time is None:
                                        drowsy_start_time = now
                                    else:
                                        elapsed = now - drowsy_start_time
                                        # Trigger alarm at 5 seconds
                                        if elapsed >= DROWSY_DURATION_THRESHOLD:
                                            drowsy_alarm_active = True
                                            warning_active = True
                                        
                                        # Send critical alert to admin at 10+ seconds
                                        if elapsed >= CRITICAL_DROWSY_THRESHOLD and not critical_drowsy_alert_sent:
                                            print(f"🚨 CRITICAL: Drowsy for {elapsed:.1f}s! Sending admin alert...")
                                            if active_user_id:
                                                # Capture image evidence for critical alert
                                                timestamp_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                                                image_filename = f"critical_drowsy_{timestamp_str}.jpg"
                                                image_path = os.path.join(CAPTURE_DIR, image_filename)
                                                cv2.imwrite(image_path, frame.copy())
                                                print(f"📸 Critical drowsy image saved: {image_filename}")
                                                
                                                threading.Thread(
                                                    target=send_critical_drowsy_alert,
                                                    args=(active_user_id, elapsed, image_filename),
                                                    daemon=True
                                                ).start()
                                                # Set flag to prevent repeated alerts
                                                critical_drowsy_alert_sent = True
                                else:
                                    # Trigger warning sound for mobile_phone, no_seatbelt, and smoking
                                    if cls_name in ['mobile_phone', 'no_seatbelt', 'smoking']:
                                        warning_active = True
                            else:
                                print(f" {cls_name} BELOW threshold ({conf_score:.2f} < {threshold:.2f})")

            except Exception as e:
                print(f" Error applying YOLO boxes: {e}")
                import traceback
                traceback.print_exc()

        # --- Reset drowsy state if driver recovers ---
        if 'drowsy' not in active_classes:
            drowsy_start_time = None
            drowsy_alarm_active = False
            critical_drowsy_alert_sent = False  # Reset critical alert flag

        # --- Reset LAST_CAPTURED_FLAG logic (now local if needed, but keeping simple) ---
        
        # --- Update global status dict for this user ---
        if active_user_id:
            with user_alert_lock:
                user_alert_status[active_user_id] = {
                    'warning_active': warning_active,
                    'drowsy_alarm_active': drowsy_alarm_active,
                    'head_turn_alert_active': head_turn_alert_active
                }

        # Head turn distraction detection
        if head_turn_model_loaded and face_detector is not None:
            try:
                # Prepare input for face detector
                img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                img_resized = cv2.resize(img_rgb, (640, 640))
                input_blob = img_resized.transpose(2, 0, 1).reshape(1, 3, 640, 640).astype("float32") / 255.0

                # Run face detection
                output = face_detector.run(None, {face_detector.get_inputs()[0].name: input_blob})[0]
                
                # Transpose output to (num_detections, 16) format
                detections = output[0].T
                
                # Find the best face detection (highest confidence above threshold)
                best_face = None
                best_conf = 0.55  # minimum confidence threshold
                
                for det in detections:
                    cx, cy, box_w, box_h = det[:4]
                    conf = det[4]
                    
                    if conf > best_conf:
                        # Convert from center format to corner format
                        x1 = cx - box_w / 2
                        y1 = cy - box_h / 2
                        x2 = cx + box_w / 2
                        y2 = cy + box_h / 2
                        
                        best_conf = conf
                        best_face = (x1, y1, x2, y2)
                
                if best_face:
                    x1, y1, x2, y2 = best_face
                    
                    # Scale coordinates to original frame size
                    h, w = frame.shape[:2]
                    scale_x = w / 640.0
                    scale_y = h / 640.0
                    
                    x1 = int(x1 * scale_x)
                    y1 = int(y1 * scale_y)
                    x2 = int(x2 * scale_x)
                    y2 = int(y2 * scale_y)
                    
                    # Ensure coordinates are within frame bounds
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = min(w, x2)
                    y2 = min(h, y2)
                    
                    # Calculate original face dimensions
                    face_w = x2 - x1
                    face_h = y2 - y1
                    
                    # Expand face box for better head pose estimation
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    
                    expand_factor = 1.6 if face_w >= 30 and face_h >= 30 else 1.2
                    new_w = int(face_w * expand_factor)
                    new_h = int(face_h * expand_factor)
                    
                    # Calculate enlarged box with boundary checks
                    nx1 = max(0, cx - new_w // 2)
                    ny1 = max(0, cy - new_h // 2)
                    nx2 = min(w, cx + new_w // 2)
                    ny2 = min(h, cy + new_h // 2)
                    
                    # Extract face crop from original frame (even if small)
                    face_crop = frame[ny1:ny2, nx1:nx2]
                    
                    if face_crop is not None and face_crop.size > 0:
                        try:
                            # Resize to model input size
                            face_crop_resized = cv2.resize(face_crop, (224, 224))
                            
                            # Get yaw prediction
                            yaw = get_yaw(face_crop_resized)
                            
                            if yaw is not None:
                                # Draw visualization on annotated frame (original box)
                                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
                                
                                # Display yaw value on video for debugging
                                yaw_text = f"Yaw: {yaw:.1f}"
                                cv2.putText(annotated_frame, yaw_text, (x1, y1 - 10), 
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                                # Head turn distraction alert (threshold: 55 degrees)
                                if abs(yaw) > 55:
                                    if not head_turn_alert_active:  # First detection
                                        head_turn_alert_active = True
                                        head_turn_alert_time = now
                                        print(f"HEAD TURN DISTRACTION ALERT: Yaw {yaw:.1f} degrees")
                                else:
                                    # Clear alert after 3 seconds of normal position
                                    if head_turn_alert_active and head_turn_alert_time:
                                        elapsed_since_alert = now - head_turn_alert_time
                                        if elapsed_since_alert >= 3:
                                            head_turn_alert_active = False
                                            print("Head turn distraction alert cleared")
                        
                        except Exception as e:
                            print(f"Error in head pose estimation: {e}")
                    else:
                        print(f"Face crop extraction failed: {face_w}x{face_h}")
        
            except Exception as e:
                print(f"Face detection error: {e}")




        # --- Reset warning_active based on current detections ---
        # Check if mobile_phone, no_seatbelt, or smoking are currently detected
        should_trigger_warning = any(cls in active_classes for cls in ['mobile_phone', 'no_seatbelt', 'smoking'])
        
        # Update warning_active (smoking doesn't trigger warning)
        if should_trigger_warning:
            warning_active = True
        elif 'drowsy' not in active_classes:
            # Only reset if drowsy is also not active
            warning_active = False


        # --- Overlay alert text ---
        if drowsy_alarm_active:
            cv2.putText(annotated_frame, "DROWSINESS ALERT!", (50, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        elif warning_active:
            cv2.putText(annotated_frame, "ALERT DETECTED!", (50, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        
        # --- Head turn distraction alert overlay (displayed below main alert) ---
        if head_turn_alert_active:
            cv2.putText(annotated_frame, "HEAD TURN DISTRACTION!", (50, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

        # --- Encode and stream frame ---
        ret, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if ret:
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' +
                   buffer.tobytes() + b'\r\n')

        time.sleep(0.01)  # Maintain ~12 FPS

# =======================================================
#             6. FLASK ROUTES (Login and Role Control)
# =======================================================

@app.route('/admin/dashboard')
@login_required
def admin_dashboard():
    """Main dashboard for admin."""
    if current_user.role != 'admin':
        flash('Access denied.', 'error')
        return redirect(url_for('user_dashboard'))

    # Fetch counts for display (optional)
    conn = sqlite3.connect(INCIDENTS_DB)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM users")
    total_users = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM incidents")
    total_incidents = cursor.fetchone()[0]

    conn.close()

    return render_template(
        'admin_dashboard.html',
        admin_name=current_user.username,
        total_users=total_users,
        total_incidents=total_incidents
    )

@app.route('/admin/add_user', methods=['GET', 'POST'])
@login_required
def add_user_page():
    """Admins can create new Users (only one admin exists)."""
    if getattr(current_user, "role", None) != 'admin':
        flash('Access denied.', 'error')
        return redirect(url_for('admin_dashboard'))

    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        username = request.form.get('username')
        password = request.form.get('password')

        # Strong password pattern
        password_pattern = re.compile(
            r'^(?=.*[A-Z])(?=.*\d)(?=.*[!@#$%^&*(),.?":{}|<>]).{8,}$'
        )

        if not password_pattern.match(password):
            flash('Password must be at least 8 characters long, include one uppercase letter, one digit, and one special character.', 'error')
            return redirect(url_for('add_user_page'))

        try:
            admin_id = int(str(current_user.id).split('_')[1])
        except Exception:
            admin_id = None

        success = add_user(username, password, name, email)

        if success:
           # flash(f'Account "{username}" created successfully.', 'success')
            return redirect(url_for('admin_dashboard'))
        else:
            flash('Error: Username already exists or database issue.', 'error')

    return render_template('add_user.html')


# ==============================================
# LOGIN (COMMON HOMEPAGE)
# ==============================================
@app.route('/', methods=['GET', 'POST'])
def login_common():
    """Landing page & common login for both Admin and Users."""
    global camera_stream   # ⭐ required for camera control

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        role = request.form.get('role', '').strip().lower()

        if not username or not password or not role:
            flash(" Please fill all fields.", "error")
            return render_template('login.html')

        conn = sqlite3.connect(INCIDENTS_DB, timeout=10, check_same_thread=False)
        cursor = conn.cursor()

        try:
            # ================================================================
            # 🔹 ADMIN LOGIN  — NEVER start camera here
            # ================================================================
            if role == 'admin':
                cursor.execute("SELECT id, password_hash FROM admin WHERE username=?", (username,))
                admin_data = cursor.fetchone()

                if admin_data and check_password_hash(admin_data[1], password):

                    admin_user = User(f"admin_{admin_data[0]}", username, 'admin')
                    auth_login_user(admin_user)

                    ACTIVE_USER_ID = None  # Admin does NOT capture incidents

                    #  REMOVE CAMERA START FROM ADMIN LOGIN
                    print(" Camera NOT started for Admin login")

                    conn.close()
                    flash(f" Logged in as Admin: {username}", "success")
                    return redirect(url_for('admin_dashboard'))

            # ================================================================
            # 🔹 USER LOGIN — ONLY here we restart the camera
            # ================================================================
            elif role == 'user':
                cursor.execute("SELECT id, password_hash FROM users WHERE username=?", (username,))
                user_data = cursor.fetchone()

                if user_data and check_password_hash(user_data[1], password):

                    user = User(f"user_{user_data[0]}", username, 'user')
                    auth_login_user(user)

                    # No longer setting global ACTIVE_USER_ID - passed via video_feed stream


                    # ⭐ Restart camera ONLY for user login
                    try:
                        if camera_stream and camera_stream.is_running():
                            camera_stream.running = False  # stop old camera
                            time.sleep(0.3)

                        camera_stream = CameraStream(CAMERA_INDEX)
                        camera_stream.start()

                        print("📷 Camera restarted for USER login")
                    except Exception as e:
                        print(f" Camera restart failed (user): {e}")

                    conn.close()
                    flash(f"Welcome, {username}! You are now logged in.", "success")
                    return redirect(url_for('user_dashboard'))

            # ================================================================
            #  INVALID LOGIN
            # ================================================================
            flash(" Invalid username, password, or role.", "error")

        except Exception as e:
            flash(f" Login error: {str(e)}", "error")

        finally:
            conn.close()

    return render_template('login.html')

@app.route('/admin/edit_user/<int:user_id>', methods=['GET', 'POST'])
@login_required
def edit_user_details(user_id):
    """Allows admin to edit user name, email, and username."""
    if getattr(current_user, "role", None) != 'admin':
        flash('Access denied.', 'error')
        return redirect(url_for('admin_dashboard'))

    conn = sqlite3.connect(INCIDENTS_DB)
    cursor = conn.cursor()

    if request.method == 'POST':
        name = request.form.get('name')
        email = request.form.get('email')
        username = request.form.get('username')

        try:
            cursor.execute("""
                UPDATE users 
                SET name = ?, email = ?, username = ?
                WHERE id = ?
            """, (name, email, username, user_id))
            conn.commit()
            flash(' User details updated successfully.', 'success')
            conn.close()
            # Redirect directly to the admin incidents page
            return redirect(url_for('admin_incidents_menu'))

        except sqlite3.IntegrityError:
            flash('Error: That username or email is already taken.', 'error')
        except Exception as e:
            flash(f'Error updating user: {e}', 'error')
        finally:
            conn.close()

    # For GET — fetch user data
    conn = sqlite3.connect(INCIDENTS_DB)
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, email, username FROM users WHERE id = ?", (user_id,))
    user = cursor.fetchone()
    conn.close()

    if not user:
        flash('User not found.', 'error')
        return redirect(url_for('admin_incidents_menu'))

    return render_template('edit_user.html', user=user)

@app.route('/logout')
@login_required
def logout():
    global ACTIVE_USER_ID, LAST_CAPTURED_FLAG, camera_stream

    # ---- RESET ACTIVE USER ----
    ACTIVE_USER_ID = None

    # ---- RESET CAPTURE FLAGS (avoid auto-capture on next login) ----
    try:
        LAST_CAPTURED_FLAG = {cls: False for cls in LAST_CAPTURED_FLAG}
    except:
        pass

    # ---- STOP CAMERA SAFELY ----
    try:
        if camera_stream and camera_stream.is_running():
            camera_stream.running = False
            if camera_stream.camera and camera_stream.camera.isOpened():
                camera_stream.camera.release()
            print("📷 Camera stopped on logout.")
    except Exception as e:
        print(f" Camera stop error: {e}")

    # ---- LOGOUT USER ----
    try:
        logout_user()
    except Exception as e:
        print(f" Logout error: {e}")

    # ---- REMOVE OLD FLASHES BEFORE ADDING NEW ONE ----
    try:
        session.pop('_flashes', None)
    except:
        pass

    # ---- CLEAN SUCCESS MESSAGE ----
    flash("You have been logged out successfully.", "success")

    return redirect(url_for('login_common'))


@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password_common():
    """Handles password reset for both Admin and User roles."""
    if request.method == 'POST':
        stage = request.form.get('stage')
        role = request.form.get('role')  # 'admin' or 'user'
        email = request.form.get('email')

        # Choose table name dynamically
        table_name = 'admin' if role == 'admin' else 'users'

        # --- Stage 1: Request OTP ---
        if stage in ['request_email', 'request_otp']:
            conn = sqlite3.connect(INCIDENTS_DB)
            cursor = conn.cursor()
            cursor.execute(f"SELECT id FROM {table_name} WHERE email=?", (email,))
            user_data = cursor.fetchone()
            conn.close()

            if not user_data:
                flash(f"Email '{email}' not found in {role.title()} records.", 'error')
                return render_template('forgot_password_common.html', stage='request_email')

            user_id = user_data[0]
            otp = str(random.randint(100000, 999999))

            session.update({
                'otp_code': otp,
                'otp_email': email,
                'otp_role': role,
                'otp_table': table_name,
                'otp_user_id': user_id
            })

            try:
                msg = Message("ADMS Password Reset Code",
                              sender=app.config['MAIL_USERNAME'],
                              recipients=[email])
                msg.body = f"Your OTP for password reset is: {otp}"
                mail.send(msg)

                flash(f'An OTP has been sent to {email}.', 'success')
                print(f"Sent OTP {otp} to {email} ({role})")
                return render_template('forgot_password_common.html', email_entered=email,
                                       role=role, stage='verify_otp')
            except Exception as e:
                print(f" Email error: {e}")
                flash('Could not send OTP email. Check mail configuration.', 'error')
                return render_template('forgot_password_common.html', stage='request_email')

        # --- Stage 2: Reset Password ---
        elif stage == 'reset_password':
            otp = request.form.get('otp')
            new_password = request.form.get('new_password')
            confirm_password = request.form.get('confirm_password')

            # Session expired
            if email != session.get('otp_email'):
                flash("Your OTP session has expired. Please request a new OTP.", "error")
                return render_template('forgot_password_common.html',
                                    email_entered=email, role=role, stage='request_email')

            # Invalid OTP
            if otp != session.get('otp_code'):
                flash("Invalid OTP entered. Please try again.", "error")
                return render_template('forgot_password_common.html',
                                    email_entered=email, role=role, stage='verify_otp')

            # Validate password rules
            if not re.match(r'^(?=.*[A-Z])(?=.*\d)(?=.*[!@#$%^&*(),.?":{}|<>]).{8,}$', new_password):
                flash('Password must have 8+ chars, 1 uppercase, 1 digit, 1 special character.', 'error')
                return render_template('forgot_password_common.html', email_entered=email, role=role, stage='verify_otp')

            if new_password != confirm_password:
                flash('Passwords do not match.', 'error')
                return render_template('forgot_password_common.html', email_entered=email, role=role, stage='verify_otp')

            hashed_pw = generate_password_hash(new_password)
            success = update_password_in_db(table_name, session['otp_user_id'], hashed_pw)

            session.clear()

            if success:
                flash('Password successfully reset! You can now log in.', 'success')
                return redirect(url_for('login_common'))
            else:
                flash('Database update failed.', 'error')

    # Default: Stage 1
    return render_template('forgot_password_common.html', stage='request_email')


@app.route('/user/webcam')
@login_required
def user_dashboard():
    model_status = "Active (ONNX Optimized)" if MODEL_LOADED else "CRITICAL ERROR: Model Not Loaded"
    model_color = "bg-green-500" if MODEL_LOADED else "bg-red-500"
    
    return render_template('webcam.html', camera_index=CAMERA_INDEX, model_status=model_status, model_color=model_color, model_loaded=MODEL_LOADED)


@app.route('/incidents/display')
@login_required
def incidents_display():
    return render_template('incidents_display.html')

@app.route('/admin/incidents')
@login_required
def admin_incidents_menu():
    """Renders the menu page for admin to select a user's incidents."""
    if current_user.role != 'admin':
        flash('Access denied.')
        return redirect(url_for('user_dashboard'))
    
    return render_template('admin_incidents_menu.html')

@app.route('/admin/incidents/<int:user_id>')
@login_required
def admin_incidents_detail(user_id):
    """Admin: view all incidents for a specific user."""
    if getattr(current_user, "role", None) != 'admin':
        flash('Access denied.')
        return redirect(url_for('user_dashboard'))

    conn = sqlite3.connect(INCIDENTS_DB)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Get username and handle missing user safely
    cursor.execute("SELECT username FROM users WHERE id=?", (user_id,))
    user_row = cursor.fetchone()
    user_name = user_row['username'] if user_row else "Unknown User"

    # Fetch incidents linked to that user_id
    cursor.execute("""
    SELECT id, class_name, confidence, timestamp, image_path, email_status
    FROM incidents
    WHERE user_id = ?
    ORDER BY id DESC
""", (user_id,))

    records = cursor.fetchall()
    conn.close()

    # Process data for rendering
    incidents = []
    for row in records:
        inc = dict(row)
        try:
            ts_base = "_".join(inc['timestamp'].split('_')[0:2])
            ts = datetime.datetime.strptime(ts_base, "%Y%m%d_%H%M%S")
            inc['display_timestamp'] = ts.strftime("%b %d, %Y %H:%M:%S")
        except Exception:
            inc['display_timestamp'] = inc['timestamp']

        inc['confidence_str'] = f"{float(inc['confidence']) * 100:.1f}%"
        inc['filename'] = os.path.basename(inc['image_path'])
        incidents.append(inc)

    # Flash info if no incidents found
    if not incidents:
        flash(f"No incidents found for {user_name}.", "info")

    return render_template(
        'admin_incidents_detail.html',
        user_id=user_id,
        user_name=user_name,
        incidents=incidents
    )

@app.route('/admin/drowsy_alerts')
@login_required
def admin_drowsy_alerts():
    """Admin: view all critical drowsy alerts."""
    if getattr(current_user, "role", None) != 'admin':
        flash('Access denied.')
        return redirect(url_for('user_dashboard'))

    conn = sqlite3.connect(INCIDENTS_DB)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    # Fetch all critical drowsy incidents
    cursor.execute("""
        SELECT 
            i.id, 
            i.user_id, 
            u.username, 
            u.name, 
            i.timestamp, 
            i.incident_type,
            i.email_status,
            i.location
        FROM incidents i
        LEFT JOIN users u ON i.user_id = u.id
        WHERE i.incident_type = 'Critical Drowsiness'
        ORDER BY i.id DESC
        LIMIT 50
    """)

    records = cursor.fetchall()
    conn.close()

    # Process data for rendering
    import json
    alerts = []
    for row in records:
        alert = dict(row)
        try:
            ts = datetime.datetime.fromisoformat(alert['timestamp']) if 'T' in alert['timestamp'] else datetime.datetime.strptime(alert['timestamp'][:19], "%Y-%m-%d %H:%M:%S")
            alert['display_timestamp'] = ts.strftime("%b %d, %Y %H:%M:%S")
        except Exception:
            alert['display_timestamp'] = alert['timestamp']
        
        # Parse location JSON
        try:
            if alert['location']:
                location_data = json.loads(alert['location'])
                alert['lat'] = location_data.get('latitude', 'N/A')
                alert['lng'] = location_data.get('longitude', 'N/A')
                alert['location_str'] = f"{alert['lat']}, {alert['lng']}"
            else:
                alert['lat'] = 'N/A'
                alert['lng'] = 'N/A'
                alert['location_str'] = 'Not available'
        except Exception:
            alert['lat'] = 'N/A'
            alert['lng'] = 'N/A'
            alert['location_str'] = 'Error parsing'
        
        alerts.append(alert)

    return render_template(
        'admin_drowsy_alerts.html',
        alerts=alerts,
        total_alerts=len(alerts)
    )

# --- API Endpoints (Data) ---
@app.route('/api/users')
@login_required
def api_users():
    """Return JSON list of users created by the logged-in admin."""
    if getattr(current_user, "role", None) != 'admin':
        return jsonify(error="Access denied."), 403

    admin_id = int(str(current_user.id).split('_')[1])

    conn = sqlite3.connect(INCIDENTS_DB)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
        SELECT id, username, name, email
        FROM users
        WHERE created_by_admin = ?
        ORDER BY username ASC
    """, (admin_id,))
    
    users = [dict(row) for row in cursor.fetchall()]
    conn.close()

    return jsonify(users=users)

@app.route('/video_feed')
@login_required
def video_feed():
    if getattr(current_user, "role", None) == "admin":
        return "Camera disabled for admin", 403
    
    # Extract numeric ID from 'user_123' format
    user_id = None
    if hasattr(current_user, 'id') and current_user.id.startswith('user_'):
        try:
            user_id = int(current_user.id.split('_')[1])
        except (ValueError, IndexError):
            print(f"⚠️ Failed to extract numeric ID from {current_user.id}")

    return Response(generate_frames(user_id),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
@login_required
def status():
    # Extract numeric ID from current_user.id
    user_id = None
    if hasattr(current_user, 'id') and current_user.id.startswith('user_'):
        try:
            user_id = int(current_user.id.split('_')[1])
        except (ValueError, IndexError):
            pass

    status_data = {
        'warning_active': False,
        'drowsy_alarm_active': False,
        'head_turn_alert_active': False
    }

    if user_id is not None:
        with user_alert_lock:
            status_data = user_alert_status.get(user_id, status_data)

    return jsonify(**status_data)

@app.route('/debug_locations')
def debug_locations():
    """Diagnostic endpoint to check location state."""
    return jsonify(
        current_locations=current_user_locations,
        user_alert_status=user_alert_status,
        active_sessions=list(current_user_locations.keys())
    )

@app.route('/test_critical_alert')
@login_required
def test_critical_alert():
    """Manually trigger a critical alert for testing."""
    user_id = None
    if hasattr(current_user, 'id') and current_user.id.startswith('user_'):
        try:
            user_id = int(current_user.id.split('_')[1])
        except (ValueError, IndexError):
            return "Failed to extract user ID", 400
    
    if user_id is None:
        return "Must be logged in as a normal user to test", 400
        
    # Trigger the alert in a background thread
    threading.Thread(
        target=send_critical_drowsy_alert,
        args=(user_id, 15.0, None), # 15s, no image
        daemon=True
    ).start()
    
    return f"Critical alert triggered for user {user_id}. Check admin email."

@app.route('/update_location', methods=['POST'])
@login_required
def update_location():
    """Receive GPS location from frontend and store per user."""
    global current_user_locations
    try:
        data = request.get_json()
        if data and 'latitude' in data and 'longitude' in data:
            # Extract user ID from current_user (format: 'user_123' or 'admin_1')
            user_id = None
            raw_id = getattr(current_user, 'id', 'Unknown')
            print(f"📡 update_location called by: {raw_id}")
            
            if raw_id and raw_id != 'Unknown':
                # Extract numeric ID from 'user_123' format
                if raw_id.startswith('user_'):
                    user_id = int(raw_id.split('_')[1])
                elif raw_id.startswith('admin_'):
                    # Admins don't need location tracking, but handle gracefully
                    print(f"⚠️ Admin location update ignored (admins don't need tracking)")
                    return jsonify(status='success', message='Admin location not tracked'), 200
            
            if user_id is None:
                print(f"⚠️ Location update failed: Could not extract user ID from {current_user.id}")
                return jsonify(error='User ID not found'), 400
            
            # Store location for this specific user
            current_user_locations[user_id] = {
                'latitude': data['latitude'],
                'longitude': data['longitude'],
                'accuracy': data.get('accuracy'),
                'timestamp': datetime.datetime.now().isoformat()
            }
            print(f"📍 Location stored for user {user_id} (type: {type(user_id)}). Current keys: {list(current_user_locations.keys())}")
            return jsonify(status='success', location=current_user_locations[user_id]), 200
        else:
            return jsonify(error='Missing latitude or longitude'), 400
    except Exception as e:
        print(f"❌ Location update error: {e}")
        import traceback
        traceback.print_exc()
        return jsonify(error=str(e)), 500

@app.route('/incidents')
@login_required
def incidents_api():
    """API endpoint that returns incidents filtered by user_id (for both admin and user)."""
    conn = sqlite3.connect(INCIDENTS_DB)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    target_user_id = request.args.get('user_id', None)

    # --- Admin logic ---
    if getattr(current_user, "role", None) == 'admin':
        if target_user_id:
            # View incidents for a specific user
            cursor.execute("""
                SELECT 
                    id, class_name, confidence, timestamp, image_path, user_id,
                    email_status, fine_status, fine_amount
                FROM incidents
                WHERE user_id = ?
                ORDER BY id DESC
            """, (target_user_id,))
        else:
            # View all incidents across all users
            cursor.execute("""
                SELECT 
                    id, class_name, confidence, timestamp, image_path, user_id,
                    email_status, fine_status, fine_amount
                FROM incidents
                ORDER BY id DESC
            """)

    # --- User logic ---
    elif getattr(current_user, "role", None) == 'user':
        try:
            user_id = int(str(current_user.id).split("_")[1])
        except Exception:
            user_id = None

        cursor.execute("""
            SELECT 
                id, class_name, confidence, timestamp, image_path, user_id,
                email_status, fine_status, fine_amount
            FROM incidents
            WHERE user_id = ?
            ORDER BY id DESC
        """, (user_id,))

    else:
        conn.close()
        return jsonify(error="Access denied."), 403

    # --- Process results ---
    records = [dict(row) for row in cursor.fetchall()]
    conn.close()

    for inc in records:
        # Format timestamp for readability
        try:
            ts_base = "_".join(inc['timestamp'].split('_')[0:2])
            ts = datetime.datetime.strptime(ts_base, "%Y%m%d_%H%M%S")
            inc['display_timestamp'] = ts.strftime("%b %d, %Y %H:%M:%S")
        except Exception:
            inc['display_timestamp'] = inc['timestamp']

        # Confidence string
        inc['confidence_str'] = f"{float(inc['confidence']) * 100:.1f}%"

        # Extract file name for direct image URL
        inc['filename'] = os.path.basename(inc['image_path'])

        # Ensure all new fields exist (for older rows)
        inc.setdefault('email_status', 'Pending')
        inc.setdefault('fine_status', 'Unpaid')
        inc.setdefault('fine_amount', 0)

    return jsonify(incidents=records)

@app.route('/incidents/image/<filename>')
def incidents_image(filename):
    return send_from_directory(os.path.join(os.getcwd(), CAPTURE_DIR), filename)

def send_violation_email(user_id, class_name, image_filename, incident_id):
    """Sends violation fine email to user and updates DB email_status."""
    try:
        with app.app_context():
            # Fetch user info
            conn = sqlite3.connect(INCIDENTS_DB)
            cursor = conn.cursor()
            cursor.execute("SELECT name, email FROM users WHERE id=?", (user_id,))
            user_data = cursor.fetchone()
            conn.close()

            if not user_data:
                print(f" No user found with ID {user_id}. Email not sent.")
                return

            name, email = user_data
            fine_amount = VIOLATION_FINE_MAP.get(class_name, 0)
            violation_name = class_name.replace("_", " ").title()

            # Compose the email
            msg = Message(
                subject=f"Traffic Violation Notice - {violation_name}",
                sender=app.config['MAIL_USERNAME'],
                recipients=[email],
            )

            msg.body = f"""
Dear {name},

A traffic violation has been detected by the ADMS system associated with your account.

Violation Type: {violation_name}
Fine Amount: ₹{fine_amount}
Date & Time: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

Please pay the fine within 7 days to avoid additional penalties.

Regards,
ADMS Enforcement System
"""

            # Attach image if available
            image_path = os.path.join(CAPTURE_DIR, image_filename)
            if os.path.exists(image_path):
                with app.open_resource(image_path) as img:
                    msg.attach(image_filename, "image/jpeg", img.read())

            # Send email
            mail.send(msg)

            # Update email status in DB
            conn = sqlite3.connect(INCIDENTS_DB)
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE incidents SET email_status=?, fine_amount=?, fine_status=? WHERE id=?",
                ("Sent", fine_amount, "Unpaid", incident_id),
            )
            conn.commit()
            conn.close()

            print(f"Email sent successfully to {email} for {violation_name} (₹{fine_amount})")

    except Exception as e:
        print(f" Email send failed for user {user_id}: {e}")
        conn = sqlite3.connect(INCIDENTS_DB)
        cursor = conn.cursor()
        cursor.execute("UPDATE incidents SET email_status=? WHERE id=?", ("Failed", incident_id))
        conn.commit()
        conn.close()

        conn.close()

@app.route('/admin/mark_fine_paid/<int:incident_id>', methods=['POST'])
@login_required
def mark_fine_paid(incident_id):
    """Allows admin to mark fine as paid."""
    if current_user.role != 'admin':
        return jsonify({"error": "Unauthorized"}), 403

    conn = sqlite3.connect(INCIDENTS_DB)
    cursor = conn.cursor()
    cursor.execute("UPDATE incidents SET fine_status = ? WHERE id = ?", ("Paid", incident_id))
    conn.commit()
    conn.close()

    flash("Fine marked as paid successfully.", "success")
    return redirect(request.referrer or url_for('admin_dashboard'))


# ============================================
# ADD THIS TEST FUNCTION TO DEBUG EMAIL
# ============================================

def test_email_config():
    """Test email configuration at startup"""
    print("\n" + "="*50)
    print(" EMAIL CONFIGURATION CHECK")
    print("="*50)
    print(f"MAIL_SERVER: {app.config.get('MAIL_SERVER')}")
    print(f"MAIL_PORT: {app.config.get('MAIL_PORT')}")
    print(f"MAIL_USE_TLS: {app.config.get('MAIL_USE_TLS')}")
    print(f"MAIL_USERNAME: {app.config.get('MAIL_USERNAME')}")
    print(f"MAIL_PASSWORD: {'*' * len(app.config.get('MAIL_PASSWORD', '')) if app.config.get('MAIL_PASSWORD') else 'NOT SET'}")
    print(f"MAIL_DEFAULT_SENDER: {app.config.get('MAIL_DEFAULT_SENDER')}")
    
    # Check if credentials are loaded
    if not app.config.get('MAIL_USERNAME') or not app.config.get('MAIL_PASSWORD'):
        print(" WARNING: Email credentials not loaded from .env!")
        print("   Make sure .env file exists with:")
        print("   MAIL_USERNAME=your_email@gmail.com")
        print("   MAIL_PASSWORD=your_app_password")
    else:
        print("Email credentials loaded successfully")
    print("="*50 + "\n")

# ============================================
# CALL THIS IN if __name__ == '__main__':
# ============================================
if __name__ == '__main__':
    print("Starting ADMS Detection Flask server...")
    init_db()
    
    # Test email configuration
    test_email_config()
    
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True, use_reloader=False)