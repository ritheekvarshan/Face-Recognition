import cv2
import numpy as np
import os
import urllib.request
import datetime
import time
from database import get_db_connection, get_active_class, log_attendance, check_duplicate_attendance, get_all_students, sync_class_attendance_logs, get_student_attendance_for_class, update_attendance_status

# Configuration
THRESHOLD = 0.6 # Configurable Euclidean distance threshold
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models')
YUNET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
SFACE_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

YUNET_PATH = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
SFACE_PATH = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")

def ensure_models_exist():
    """Download models if they do not exist."""
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
        print(f"Created directory: {MODEL_DIR}")
        
    for name, url, path in [("YuNet (Face Detection)", YUNET_URL, YUNET_PATH), 
                            ("SFace (Face Recognition)", SFACE_URL, SFACE_PATH)]:
        if not os.path.exists(path):
            print(f"Downloading {name} model from {url}...")
            try:
                urllib.request.urlretrieve(url, path)
                print(f"Successfully downloaded {name} to {path}")
            except Exception as e:
                print(f"Failed to download {name} from {url}: {e}")
                raise e

# Core Recognition Class
class FaceRecognizerEngine:
    def __init__(self):
        ensure_models_exist()
        
        # Load YuNet detector
        # We start with a default input size, which we will update dynamically when processing frames
        self.detector = cv2.FaceDetectorYN.create(
            model=YUNET_PATH,
            config="",
            input_size=(320, 240),
            score_threshold=0.9,
            nms_threshold=0.3,
            top_k=5000
        )
        
        # Load SFace recognizer
        self.recognizer = cv2.FaceRecognizerSF.create(
            model=SFACE_PATH,
            config=""
        )
        
        self.known_students = []
        self.load_known_faces()
        
    def load_known_faces(self):
        """Reload known students and their face embeddings from the database."""
        students = get_all_students()
        self.known_students = [s for s in students if s['embedding'] is not None]
        print(f"Loaded {len(self.known_students)} student profiles with face embeddings.")

    def get_embedding_from_image(self, img):
        """Helper to extract a 128-d embedding from a single image (e.g. for registration)."""
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        retval, faces = self.detector.detect(img)
        if retval and faces is not None and len(faces) > 0:
            # Align and crop the first detected face
            aligned_face = self.recognizer.alignCrop(img, faces[0])
            # Extract feature
            embedding = self.recognizer.feature(aligned_face)
            return embedding[0] # Return 1D 128-element array
        return None

    def match_face(self, face_embedding):
        """Match face embedding against database, returning student dict and distance."""
        if not self.known_students:
            return None, None
            
        min_dist = float('inf')
        matched_student = None
        
        for student in self.known_students:
            db_embedding = student['embedding']
            # Calculate Euclidean distance between L2 normalized SFace embeddings
            dist = np.linalg.norm(face_embedding - db_embedding)
            if dist < min_dist:
                min_dist = dist
                matched_student = student
                
        if min_dist < THRESHOLD:
            return matched_student, min_dist
        return None, min_dist

    def start_recognition_loop(self):
        """Main loop that accesses the webcam, runs face recognition, and marks attendance."""
        print("Starting webcam stream ingestion thread...")
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("ERROR: Webcam not detected or cannot be accessed.")
            return False
            
        # Get frame dimensions to initialize detector input size
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.detector.setInputSize((width, height))
        
        print(f"Webcam initialized successfully. Resolution: {width}x{height}")
        print("Press 'q' in the window to quit, or 'r' to reload database profiles.")
        
        last_db_refresh = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame from webcam. Retrying...")
                time.sleep(0.1)
                continue
                
            # Process frame for face detection
            retval, faces = self.detector.detect(frame)
            
            # Current Day and Time info
            now = datetime.datetime.now()
            day_of_week = now.strftime("%A") # e.g. "Saturday"
            current_time_str = now.strftime("%H:%M") # e.g. "15:05"
            date_str = now.strftime("%Y-%m-%d") # e.g. "2026-07-04"
            
            # Check if there is an active class slot scheduled in the timetable
            active_class = get_active_class(day_of_week, current_time_str)
            if active_class:
                sync_class_attendance_logs(active_class['class_id'], date_str)
            
            status_text = ""
            status_color = (0, 255, 255) # Yellow/Cyan default
            
            if active_class:
                status_text = f"Class: {active_class['subject_name']} ({active_class['start_time']}-{active_class['end_time']})"
                status_color = (0, 255, 0) # Green when class is active
            else:
                status_text = "No active timetable class scheduled"
                status_color = (0, 0, 255) # Red when no class is active
                
            # Draw top bar banner with schedule status
            cv2.rectangle(frame, (0, 0), (width, 40), (0, 0, 0), -1)
            cv2.putText(frame, status_text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            
            if retval and faces is not None:
                for face in faces:
                    # Bounding Box
                    bbox = face[0:4].astype(int)
                    x, y, w, h = bbox
                    
                    # Ensure bbox coords are inside frame
                    x = max(0, x)
                    y = max(0, y)
                    w = min(width - x, w)
                    h = min(height - y, h)
                    
                    # Draw bounding box
                    cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
                    
                    # Align and extract embedding
                    try:
                        aligned = self.recognizer.alignCrop(frame, face)
                        emb = self.recognizer.feature(aligned)[0]
                        
                        # Match Face
                        student, dist = self.match_face(emb)
                        
                        if student:
                            name = f"{student['first_name']} {student['last_name']}"
                            roll = student['roll_number']
                            display_str = f"{name} ({dist:.2f})"
                            
                            # Handle suspensions or access marking
                            if student.get('status') == 'Suspended':
                                # Bounding box turns red
                                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                                cv2.putText(frame, f"{name} (BLOCKED)", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                                cv2.putText(frame, "ACCESS DENIED", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                                print(f"[Local AI Scan] Rejected blocked student: {name} ({roll})")
                            else:
                                # Draw name & green bounding box
                                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                                cv2.putText(frame, display_str, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                                
                                # Attendance Marking Automation Logic
                                if active_class:
                                    student_id = student['student_id']
                                    class_id = active_class['class_id']
                                    
                                    # Check duplicate scans or upgrade Absent logs
                                    record = get_student_attendance_for_class(student_id, class_id, date_str)
                                    if not record or record['status'] == 'Absent':
                                        # Calculate status: Present or Late
                                        # If student arrives > 15 minutes after start time, mark as Late, else Present
                                        start_time = datetime.datetime.strptime(active_class['start_time'], "%H:%M")
                                        curr_time = datetime.datetime.strptime(current_time_str, "%H:%M")
                                        minutes_late = (curr_time - start_time).total_seconds() / 60.0
                                        
                                        status = "Present"
                                        if minutes_late > 15:
                                            status = "Late"
                                            
                                        if record:
                                            update_attendance_status(record['log_id'], status, "AI_System")
                                        else:
                                            log_attendance(student_id, class_id, status, "AI_System")
                                        print(f"Logged attendance for {name} ({roll}): {status} (AI_System)")
                                        
                                        # Show confirmation message on screen
                                        cv2.putText(frame, "ATTENDANCE LOGGED!", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                    else:
                                        # Already marked today
                                        cv2.putText(frame, "Already Marked", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
                                else:
                                    cv2.putText(frame, "Out of Class Hours", (x, y + h + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                        else:
                            # Unknown face
                            display_str = "Unknown"
                            if dist is not None:
                                display_str += f" ({dist:.2f})"
                            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 0, 255), 2)
                            cv2.putText(frame, display_str, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    except Exception as ex:
                        print(f"Error processing face: {ex}")
            
            # Show display
            cv2.imshow("Face Recognition Attendance System", frame)
            
            # Listen to key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r') or (time.time() - last_db_refresh > 10): # Reload database every 10 seconds or on 'r' press
                self.load_known_faces()
                last_db_refresh = time.time()
                
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam stream ingestion thread stopped.")
        return True

if __name__ == '__main__':
    engine = FaceRecognizerEngine()
    engine.start_recognition_loop()
