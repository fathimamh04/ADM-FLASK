# ADMS - Advanced Driver Monitoring System

A real-time driver monitoring system built with Flask that uses computer vision and deep learning to detect dangerous driving behaviors and alert administrators.

## Features

### Driver Behavior Detection
- **Drowsiness Detection** - Alerts when driver shows signs of drowsiness for extended periods
- **Mobile Phone Usage** - Detects when driver is using a mobile phone while driving
- **Smoking Detection** - Identifies smoking behavior
- **Seatbelt Detection** - Checks if driver is wearing seatbelt
- **Head Turn Distraction Detection** - Monitors head pose to detect distracted driving

### Alert System
- Real-time visual alerts on the webcam feed
- Audio alarms for critical drowsiness (via Tone.js)
- Email notifications to admin for critical alerts (10+ seconds drowsiness)
- GPS location tracking for incident reporting

### User Management
- Role-based access (Admin/User)
- User authentication with Flask-Login
- Password reset via OTP email verification
- Admin dashboard for user management

### Incident Logging
- Automatic incident capture with screenshots
- SQLite database for storing all incidents
- Fine calculation based on violation type
- Incident history with filtering options

## Tech Stack

| Component | Technology |
|-----------|------------|
| Backend | Flask (Python) |
| ML Framework | PyTorch, ONNX Runtime |
| Object Detection | YOLOv8 (Ultralytics) |
| Face Detection | YOLOv8n-Face (ONNX) |
| Head Pose Estimation | ShuffleNet (HopeNet Lite) |
| Database | SQLite |
| Frontend | HTML, Tailwind CSS, JavaScript |
| Email | Flask-Mail (SMTP) |
| Audio | Tone.js |

## Project Structure

```
ADMS_Flask/
├── app.py                    # Main Flask application
├── stable_hopenetlite.py     # ShuffleNet model for head pose estimation
├── requirements.txt          # Python dependencies
├── incidents.db              # SQLite database
├── .env                      # Environment variables (mail credentials)
│
├── models/
│   ├── best_4_72.onnx        # YOLO model for driver behavior detection
│   ├── best_4_72.pt          # PyTorch weights (backup)
│   ├── yolov8n-face.onnx     # Face detection model
│   └── shuff_epoch_120.pkl   # Head pose estimation model
│
├── templates/
│   ├── base.html             # Base template
│   ├── login.html            # Common login page
│   ├── webcam.html           # Live detection view
│   ├── admin_dashboard.html  # Admin main dashboard
│   ├── admin_incidents_*.html # Incident management pages
│   ├── add_user.html         # User creation form
│   └── ...                   # Other templates
│
├── static/                   # Static assets (CSS, JS, images)
├── captured_incidents/       # Stored incident screenshots
├── Datasets/                 # Training datasets
└── Training/                 # Model training notebooks
```

## Installation

### Prerequisites
- Python 3.8+
- Webcam
- CUDA (optional, for GPU acceleration)

### Setup

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd ADMS_Flask
   ```

2. **Create virtual environment**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   # or
   source .venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   
   Create a `.env` file with:
   ```
   MAIL_USERNAME=your_email@gmail.com
   MAIL_PASSWORD=your_app_password
   ```

5. **Run the application**
   ```bash
   python app.py
   ```

6. **Access the application**
   
   Open browser at `http://127.0.0.1:5000`

## Configuration

Key configuration options in `app.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `CAMERA_INDEX` | 0 | Webcam index |
| `DEFAULT_CONFIDENCE_THRESHOLD` | 0.55 | Detection confidence |
| `DROWSY_DURATION_THRESHOLD` | 5.0s | Time before drowsy alarm |
| `CRITICAL_DROWSY_THRESHOLD` | 10.0s | Time before admin email alert |
| `CAPTURE_COOLDOWN_SECONDS` | 60.0s | Cooldown between incident captures |

### Fine Structure
| Violation | Fine Amount |
|-----------|-------------|
| No Seatbelt | ₹500 |
| Mobile Phone | ₹1000 |
| Smoking | ₹750 |
| Drowsiness | ₹0 (warning only) |

## Models

### Driver Behavior Detection (YOLOv8)
- Custom trained on driver behavior dataset
- Detects: drowsy, mobile_phone, smoking, no_seatbelt
- ONNX optimized for CPU inference

### Face Detection (YOLOv8n-Face)
- Lightweight face detector
- Used for head pose estimation preprocessing

### Head Pose Estimation (ShuffleNet)
- Based on HopeNet architecture
- Outputs yaw, pitch, roll angles
- Head turn distraction alert threshold: 55°

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET/POST | Login page |
| `/logout` | GET | Logout |
| `/user/webcam` | GET | Live detection view |
| `/video_feed` | GET | MJPEG video stream |
| `/status` | GET | Current alert status (JSON) |
| `/update_location` | POST | Update GPS coordinates |
| `/admin/dashboard` | GET | Admin dashboard |
| `/admin/incidents` | GET | View all incidents |
| `/admin/add_user` | GET/POST | Create new user |

## Usage

### For Users
1. Login with user credentials
2. Allow camera and location permissions
3. Click "Enable Audio" for alarm sounds
4. System monitors driving behavior in real-time

### For Admins
1. Login with admin credentials
2. View all users and incidents on dashboard
3. Receive email alerts for critical drowsiness
4. Manage user accounts

## Database Schema

### Users Table
- id, username, password_hash, name, email

### Admin Table
- id, username, password_hash, email

### Incidents Table
- id, user_id, class_name, confidence, image_path
- incident_type, timestamp, email_status, location

## License

This project is for educational purposes.

## Author

ADMS Development Team
