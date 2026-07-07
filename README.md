# Real-Time Face Recognition Attendance & Management Web System

A complete, production-ready Real-Time Face Recognition Attendance and Management System. The application utilizes a Flask web-based admin dashboard and an OpenCV-powered deep learning facial processing engine utilizing OpenCV's native high-performance `YuNet` (for face detection) and `SFace` (for embedding generation and recognition).

---

## 🛠️ Architecture & Tech Stack

- **Backend / Web Server**: Flask 3.1.3 (Python 3.11+)
- **Deep Learning / Computer Vision Engine**: OpenCV 5.x (`cv2.FaceDetectorYN` and `cv2.FaceRecognizerSF`), NumPy 2.x
- **Database**: SQLite (relational database storage with foreign key constraints, parameterized inputs for SQL-injection prevention)
- **Frontend / Styling**: HTML5, Tailwind CSS (via Play CDN), and interactive JavaScript (with dynamic polling for live scan streams)

---

## 📦 Installation & Setup

### 1. Prerequisite Dependencies
Make sure you have **Python 3.11 or later** installed.

Clone or place the files in your project directory and navigate to it:
```bash
cd "d:/Face detectio"
```

Install the required packages:
```bash
pip install -r requirements.txt
```

*Note: Since we use OpenCV's built-in deep learning face detection and recognition modules, we don't need compilation-heavy packages like `dlib` or `face_recognition`. This ensures flawless operation on Windows with modern Python versions.*

### 2. Database Seeding
To initialize the SQLite database (`attendance.db`) and seed it with dummy students, weekly class schedules (including a Saturday timetable slot to match testing), and mock attendance history, run:
```bash
python seed_db.py
```

---

## 🚀 Running the System

You can start the entire application in a single step using the Windows Batch Launcher:

1. Double-click the **`run.bat`** file in your explorer window, or run it in your terminal:
   ```bash
   run.bat
   ```
2. This script automatically checks the database, starts the Flask web server, and opens your default web browser directly to **[http://localhost:5000](http://localhost:5000)** after a 3-second delay.

---

## 📷 Camera Scanning & Roster Controls

- **Detection**: A **blue box** indicates a face is detected.
- **Recognition**: If matched against a registered student (Euclidean distance $< 0.6$), the box turns **green**, showing the student's name and match distance.
- **Auto-marking**: If a class from the **Timetable** is active for the current weekday and time, attendance is marked.
  - Scan within the first 15 minutes of scheduled class start $\rightarrow$ **Present**.
  - Scan after 15 minutes $\rightarrow$ **Late**.
  - Duplicate scans within the same class hour are automatically blocked.
- **Controls**:
  - Press `q` in the webcam frame to exit.
  - Press `r` to reload student biometric profiles from the database manually.

---

## 🔍 Features walkthrough

1. **Live Attendance Stream Dashboard**: Shows statistics on scans, present, late, and absent students. The table auto-updates every 3 seconds pulling new logs. Admins can click **Edit Status** to manually change a log status (Present $\leftrightarrow$ Absent $\leftrightarrow$ Late). Edits update the log source to `Admin_Manual`.
2. **Weekly Timetable Grid**: Displays class timetables for each weekday in a calendar layout.
3. **Student Profile Directory**: List all enrolled student profiles and their biometric status. Use the enrollment panel to add a student, upload their profile picture, automatically run the deep face detector to extract face landmark embeddings, and store them securely.
