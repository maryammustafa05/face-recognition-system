# 🎯 Smart Face Recognition System

A real-time face recognition system that converts a normal webcam or IP camera into a smart monitoring camera. Built with Python, DeepFace (ArcFace), OpenCV, and Streamlit.

---

## 📋 Table of Contents

1. [What This System Does](#what-this-system-does)
2. [Technology Used](#technology-used)
3. [How Face Recognition Works](#how-face-recognition-works)
4. [Project Structure](#project-structure)
5. [Installation](#installation)
6. [Running the App](#running-the-app)
7. [Admin Login](#admin-login)
8. [How to Change Admin Password](#how-to-change-admin-password)
9. [Connecting a Camera](#connecting-a-camera)
10. [How to Use the Dashboard](#how-to-use-the-dashboard)
11. [Database Structure](#database-structure)
12. [Configuration Settings](#configuration-settings)
13. [Troubleshooting](#troubleshooting)
14. [Future Enhancements](#future-enhancements)

---

## What This System Does

This system turns any webcam or IP camera into a smart face recognition camera. It:

- Detects human faces in real time from a live camera feed
- Recognizes registered persons and displays their name on screen
- Flags unknown persons and saves their snapshot automatically
- Sends unknown faces to admin for review and registration
- Logs every recognition event with date, time, and camera location
- Allows admin to export logs to CSV or Excel for reporting

---

## Technology Used

| Technology | Version | Purpose |
|---|---|---|
| Python | 3.12 | Core programming language |
| DeepFace | 0.0.93 | Face recognition library |
| ArcFace | Built into DeepFace | Face embedding model (512 numbers per face) |
| OpenCV | 4.9 | Camera feed and video processing |
| SQLite | Built into Python | Database for storing all data |
| Streamlit | 1.35 | Web based admin dashboard |
| bcrypt | Latest | Secure password hashing |
| Pandas | 2.2 | Log management and export |
| OpenPyXL | 3.1 | Excel file export |

---

## How Face Recognition Works

### Step 1 — Registration
When a person is registered the system takes their photo and passes it through the ArcFace model. ArcFace converts the face into 512 unique numbers called an **embedding**. Think of it as a mathematical fingerprint of that person's face. These 512 numbers are stored in the database — not the actual photo.

### Step 2 — Live Detection
The camera reads video frames continuously. Every frame is scanned for human faces using OpenCV face detector.

### Step 3 — Recognition
When a face is detected it is also converted to 512 numbers. These numbers are then compared against all stored embeddings in the database using **cosine similarity** — a mathematical formula that measures how similar two sets of numbers are.

- Score of **1.0** = identical face
- Score **above 0.68** = same person — recognized as Known
- Score **below 0.68** = different person — marked as Unknown

### Step 4 — Result
- **Known person** → green box with name and confidence percentage shown on screen
- **Unknown person** → red box shown, snapshot saved, added to Pending Approvals

### Step 5 — Logging
Every recognition event is saved to the database with full details.

---

## Project Structure

```
face_recognition_system/
│
├── app.py              ← Admin dashboard — run this to start
├── camera.py           ← Live camera and recognition engine
├── database.py         ← All database operations
├── face_utils.py       ← Face encoding and comparison logic
├── config.py           ← All settings in one place
├── requirements.txt    ← Python libraries list
├── SETUP.md            ← Installation guide
├── USER_MANUAL.md      ← How to use the system
│
├── data/
│   ├── faces.db            ← SQLite database (auto created on first run)
│   └── face_images/        ← Saved registration photos and snapshots
│       └── snapshots/      ← Unknown person snapshots
│
└── logs/
    └── exports/            ← CSV and Excel exports saved here
```

Each file has one responsibility:
- `config.py` — settings only
- `database.py` — data operations only
- `face_utils.py` — face processing only
- `camera.py` — camera operations only
- `app.py` — dashboard UI only

---

## Installation

### Requirements
- Python 3.8 to 3.12
- Webcam or IP camera
- 8GB RAM recommended
- Windows 10+ / Ubuntu 20.04+ / macOS 12+

### Step 1 — Download the project
```bash
git clone https://github.com/maryammustafa05/face-recognition-system.git
cd face-recognition-system
```

### Step 2 — Install libraries
```bash
pip install -r requirements.txt
```

This installs everything automatically. No C++ compiler or Visual Studio needed.

### Step 3 — First run setup
On first run the system will:
- Automatically create the database file at `data/faces.db`
- Create all required tables
- Create the default admin account
- Download ArcFace model weights (~500MB, one time only)

---

## Running the App

```bash
streamlit run app.py
```

The browser will open automatically at:
```
http://localhost:8501
```

If it does not open automatically paste this in your browser manually.

---

## Admin Login

Default credentials:

```
Username: admin
Password: admin123
```

⚠️ **Change these before deploying to any real environment.**

---

## How to Change Admin Password

### Method 1 — Change in .env (Recommended)

Passwords and keys are kept in a local `.env` file that is **not committed to git**.
If you don't have one yet, copy the template:

```bash
copy .env.example .env      # Windows
cp .env.example .env        # macOS / Linux
```

Then edit `.env`:

```
ADMIN_USERNAME=your_username
ADMIN_PASSWORD=your_strong_password
```

Then **delete `data/faces.db`** so the system recreates it with the new hashed password on next run.

Restart the app:
```bash
streamlit run app.py
```

### Method 2 — Directly in database

Run this in terminal:

```bash
python -c "
import bcrypt, sqlite3
new_password = 'your_new_password'
hashed = bcrypt.hashpw(new_password.encode(), bcrypt.gensalt())
conn = sqlite3.connect('data/faces.db')
conn.execute('UPDATE admins SET password=? WHERE username=\"admin\"', (hashed,))
conn.commit()
conn.close()
print('Password updated successfully')
"
```

### How password security works

Passwords are never stored as plain text. When you set a password it goes through **bcrypt hashing** which converts it to an unreadable string like:

```
$2b$12$eImiTXuWVxfM37uY4JANjQeeHjFgzkI3xEAIRSGPNYlMpxBMsT7qO
```

Even if someone accesses the database directly they cannot read or reverse the password. This is the industry standard used by banks and large applications.

---

## Connecting a Camera

### Webcam (Default)
No setup needed. System uses webcam index 0 by default.

In dashboard go to **Live Camera** → select **Webcam (0)** → click **Start Camera**

### USB Camera
In dashboard go to **Live Camera** → select **USB Camera (1)** → click **Start Camera**

If index 1 does not work try changing in `config.py`:
```python
CAMERA_SOURCE = 2  # try 0, 1, 2
```

### IP Camera / CCTV (Hikvision)

**Step 1 — Find your camera IP**

Open Hik-Connect or iVMS-4200 app → Device Settings → Network → note the IP address

**Step 2 — Build your RTSP URL**

```
rtsp://admin:YOUR_PASSWORD@YOUR_CAMERA_IP:554/Streaming/Channels/101
```

Example:
```
rtsp://admin:admin123@192.168.1.64:554/Streaming/Channels/101
```

**Step 3 — Test URL in VLC first**

Download VLC → Media → Open Network Stream → paste URL → Play

If you see camera feed in VLC it will work in our system.

**Step 4 — Connect in dashboard**

Go to **Live Camera** → select **IP Camera (RTSP)** → paste URL → click **Start Camera**

**Step 5 — Set as default (optional)**

Open `config.py` and change:
```python
CAMERA_SOURCE = 0
```
to:
```python
CAMERA_SOURCE = "rtsp://admin:YOUR_PASSWORD@192.168.1.64:554/Streaming/Channels/101"
```

Now it will always connect to IP camera automatically.

### Multiple IP Cameras

The system supports multiple cameras simultaneously. Each camera runs in its own background thread:

```python
from camera import FaceRecognitionCamera

cam1 = FaceRecognitionCamera(source="rtsp://admin:pass@192.168.1.101:554/Streaming/Channels/101", camera_name="Entrance")
cam2 = FaceRecognitionCamera(source="rtsp://admin:pass@192.168.1.102:554/Streaming/Channels/101", camera_name="Exit")
cam3 = FaceRecognitionCamera(source="rtsp://admin:pass@192.168.1.103:554/Streaming/Channels/101", camera_name="Lobby")

cam1.start()
cam2.start()
cam3.start()
```

Each recognition log records which camera detected which person.

---

## How to Use the Dashboard

### Dashboard Page
Shows summary statistics — total persons, total recognitions, known count, unknown count, and recent activity.

### Live Camera Page
- Select camera source
- Click Start Camera
- Green box = recognized person with name and confidence
- Red box = unknown person
- Click Reload Face Data after registering new persons

### Register Person Page
Two options:

**Upload Photo:**
1. Enter Person ID, Name, Department
2. Upload a clear front facing photo
3. Click Register Person

**Capture from Camera:**
1. Start camera first from Live Camera page
2. Come to Register Person → Capture from Camera tab
3. Enter details
4. Click Capture and Register

Tips for good registration:
- Front facing, eyes open
- Good lighting, no shadows
- Only one person in frame
- Same camera that will be used for recognition

### Multi Angle Registration
After registering go to **Manage Persons** → click person name → Add New Angle section:
- Select angle (left, right, with glasses, different lighting)
- Upload photo or capture from camera for that angle
- Click Add Angle
- Repeat for all angles
- Click Reload Face Data on Live Camera page

More angles = better recognition accuracy.

### Pending Approvals Page
Unknown faces detected by camera appear here automatically.
- Review the face snapshot
- Enter Person ID, Name, Department
- Click Approve and Register — person is immediately added
- Or click Reject to dismiss

### Recognition Logs Page
- Filter by date or status (Known/Unknown)
- Export to CSV or Excel

### Manage Persons Page
- View all registered persons
- Edit name and department
- Delete person (soft delete — logs are kept)
- Add more face angles

---

## Database Structure

The system uses SQLite database stored at `data/faces.db` with 4 tables:

### persons
Stores registered person details
```
id, person_id, name, department, image_path, face_encoding, registered_at, is_active
```

### face_angles
Stores multiple face embeddings per person
```
id, person_id, face_encoding, angle_label, image_path, added_at
```

### recognition_logs
Stores all recognition events
```
id, person_id, person_name, department, recognized_at, camera_name, status, confidence, snapshot_path
```

### admins
Stores admin credentials
```
id, username, password (bcrypt hashed)
```

### pending_approvals
Stores unknown faces waiting for admin review
```
id, snapshot_path, face_encoding, detected_at, camera_name, status
```

---

## Configuration Settings

All settings are in `config.py`. Change any value and restart the app:

```python
# Camera
CAMERA_SOURCE = 0          # 0=webcam, 1=USB, "rtsp://..." = IP camera
CAMERA_NAME = "Main Camera"
FRAME_SKIP = 5             # Process every 5th frame (higher = faster)

# Recognition
RECOGNITION_TOLERANCE = 0.68   # 0.65=lenient, 0.68=balanced, 0.72=strict
MIN_FACE_SIZE = 60             # Ignore faces smaller than 60 pixels

# Logging
DUPLICATE_LOG_INTERVAL_SECONDS = 60   # Don't log same person twice in 60 seconds

```

Secrets (database password, admin login, API secret key) are **not** in `config.py`.
They are read from `.env` — see `.env.example`.

---

## Troubleshooting

| Problem | Solution |
|---|---|
| Camera not opening | Close Zoom, Teams, or any app using camera |
| Camera feed black | Change `CAMERA_SOURCE` to 1 or 2 in config.py |
| Face not recognized | Re-register using live camera not photo upload |
| Too many unknowns | Lower `RECOGNITION_TOLERANCE` to 0.65 in config.py |
| Wrong person recognized | Raise `RECOGNITION_TOLERANCE` to 0.72 in config.py |
| App hanging | Increase `FRAME_SKIP` to 5 or 6 in config.py |
| Login not working | Delete faces.db and restart app |
| Angles not working | Click Reload Face Data on Live Camera page |
| IP camera not connecting | Test RTSP URL in VLC first |

---

## Future Enhancements

- [ ] FAISS integration for 1000+ faces performance
- [ ] Multiple camera dashboard view
- [ ] Email and WhatsApp alerts for unknown persons
- [ ] PostgreSQL database for enterprise scale
- [ ] Anti spoofing and liveness detection
- [ ] Door lock and access control integration
- [ ] Mobile app via FastAPI
- [ ] HRMS and ERP system integration
- [ ] Attendance reports and analytics

---

## Security Notes

- Passwords stored as bcrypt hash — cannot be reversed
- Face data stored as 512 number embeddings — cannot be converted back to photos
- All database queries use parameterized statements — SQL injection protected
- Admin login required for all operations
- Recognition logs are read only

---

*Built with Python 3.12 · DeepFace ArcFace · OpenCV · SQLite · Streamlit · bcrypt*