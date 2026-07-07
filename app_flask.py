from flask import Flask, render_template, request, jsonify, redirect, url_for, flash, session
import os
import cv2
import numpy as np
import datetime
import base64
import database
from recognition import FaceRecognizerEngine
from functools import wraps

app = Flask(__name__)
app.secret_key = 'face_attendance_secret_key'

# Initialize the face recognizer engine (loads model files and DB student embeddings cache)
engine = FaceRecognizerEngine()

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('logged_in'):
            if request.path.startswith('/api/'):
                return jsonify({"success": False, "message": "Authentication required"}), 401
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def decode_base64_image(base64_str):
    """Decode a base64 data URI string into an OpenCV BGR image."""
    if ',' in base64_str:
        base64_str = base64_str.split(',')[1]
    image_bytes = base64.b64decode(base64_str)
    np_arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img

@app.route('/login', methods=['GET', 'POST'])
def login():
    if session.get('logged_in'):
        return redirect(url_for('dashboard'))
        
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        if username == 'admin' and password == 'admin123':
            session['logged_in'] = True
            flash("Welcome! You have logged in successfully.", "success")
            return redirect(url_for('dashboard'))
        else:
            flash("Invalid administrative credentials. Please try again.", "danger")
            
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.pop('logged_in', None)
    flash("You have logged out successfully.", "success")
    return redirect(url_for('login'))

@app.route('/')
@login_required
def index():
    return redirect(url_for('dashboard'))

@app.route('/dashboard')
@login_required
def dashboard():
    now = datetime.datetime.now()
    day_of_week = now.strftime("%A")
    current_time_str = now.strftime("%H:%M")
    date_str = now.strftime("%Y-%m-%d")
    
    active_class = database.get_active_class(day_of_week, current_time_str)
    if active_class:
        database.sync_class_attendance_logs(active_class['class_id'], date_str)
        
    return render_template('dashboard.html')

@app.route('/api/scan_frame', methods=['POST'])
@login_required
def api_scan_frame():
    """Receive base64 frame from client-side webcam, identify face, and log attendance if matching classes exist."""
    data = request.get_json()
    if not data or 'image' not in data:
        return jsonify({"success": False, "message": "No image data provided"}), 400
        
    try:
        img = decode_base64_image(data['image'])
        if img is None:
            return jsonify({"success": False, "message": "Could not decode uploaded image frame"}), 400
            
        now = datetime.datetime.now()
        day_of_week = now.strftime("%A")
        current_time_str = now.strftime("%H:%M")
        date_str = now.strftime("%Y-%m-%d")
        
        # Check active class schedule slot
        active_class = database.get_active_class(day_of_week, current_time_str)
        if active_class:
            database.sync_class_attendance_logs(active_class['class_id'], date_str)
        
        # Perform face detection using YuNet
        faces = engine.detector.detect(img)
        detected_faces = []
        
        if faces[1] is not None:
            for face in faces[1]:
                # Draw boxes
                box = [int(x) for x in face[:4]]
                
                name = "Unknown"
                roll = ""
                dist = 9.9
                status = "None"
                marked = False
                
                try:
                    aligned = engine.recognizer.alignCrop(img, face)
                    emb = engine.recognizer.feature(aligned)[0]
                    
                    # Match against database profiles
                    student, match_dist = engine.match_face(emb)
                    
                    if student:
                        name = f"{student['first_name']} {student['last_name']}"
                        roll = student['roll_number']
                        dist = float(match_dist)
                        
                        # Check access status
                        if student.get('status') == 'Suspended':
                            status = "Access Suspended"
                            marked = False
                            print(f"[Browser AI Scan] Rejected suspended student: {name} ({roll})")
                        else:
                            # Mark attendance if class is session
                            if active_class:
                                student_id = student['student_id']
                                class_id = active_class['class_id']
                                
                                # Query existing log status (could be Absent)
                                record = database.get_student_attendance_for_class(student_id, class_id, date_str)
                                if not record or record['status'] == 'Absent':
                                    start_time_obj = datetime.datetime.strptime(active_class['start_time'], "%H:%M")
                                    curr_time_obj = datetime.datetime.strptime(current_time_str, "%H:%M")
                                    minutes_late = (curr_time_obj - start_time_obj).total_seconds() / 60.0
                                    
                                    status = "Present"
                                    if minutes_late > 15:
                                        status = "Late"
                                        
                                    if record:
                                        database.update_attendance_status(record['log_id'], status, "AI_System")
                                    else:
                                        database.log_attendance(student_id, class_id, status, "AI_System")
                                    print(f"[Browser AI Scan] Logged attendance for {name} ({roll}): {status}")
                                    marked = True
                                else:
                                    status = "Already Marked"
                                    marked = True
                            else:
                                status = "Out of Class Hours"
                except Exception as ex:
                    print(f"Error running recognition on uploaded face: {ex}")
                    
                detected_faces.append({
                    "bbox": box,
                    "name": name,
                    "roll": roll,
                    "distance": dist,
                    "status": status,
                    "marked": marked
                })
                
        return jsonify({
            "success": True,
            "faces": detected_faces,
            "active_class": active_class
        })
    except Exception as e:
        print(f"Error in api_scan_frame endpoint: {e}")
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/api/simulate_scan', methods=['POST'])
@login_required
def api_simulate_scan():
    """Simulate a scan for demo mode in sandbox environments where camera is absent."""
    try:
        now = datetime.datetime.now()
        day_of_week = now.strftime("%A")
        current_time_str = now.strftime("%H:%M")
        date_str = now.strftime("%Y-%m-%d")
        
        active_class = database.get_active_class(day_of_week, current_time_str)
        if not active_class:
            return jsonify({"success": False, "message": "No active class schedule slot found for today."})
            
        # Initialize default absent records
        database.sync_class_attendance_logs(active_class['class_id'], date_str)
            
        students_list = database.get_all_students()
        known_students = [s for s in students_list if s['face_embeddings'] is not None]
        if not known_students:
            return jsonify({"success": False, "message": "No biometric students registered in DB."})
            
        import random
        student = random.choice(known_students)
        
        student_id = student['student_id']
        class_id = active_class['class_id']
        
        marked = False
        
        if student.get('status') == 'Suspended':
            status = "Access Suspended"
        else:
            record = database.get_student_attendance_for_class(student_id, class_id, date_str)
            if not record or record['status'] == 'Absent':
                start_time_obj = datetime.datetime.strptime(active_class['start_time'], "%H:%M")
                curr_time_obj = datetime.datetime.strptime(current_time_str, "%H:%M")
                minutes_late = (curr_time_obj - start_time_obj).total_seconds() / 60.0
                
                status = "Present"
                if minutes_late > 15:
                    status = "Late"
                    
                if record:
                    database.update_attendance_status(record['log_id'], status, "AI_System")
                else:
                    database.log_attendance(student_id, class_id, status, "AI_System")
                print(f"[Simulated AI API] Logged attendance for {student['first_name']} {student['last_name']}: {status}")
                marked = True
            else:
                status = "Already Marked"
                marked = True
            
        return jsonify({
            "success": True,
            "face": {
                "name": f"{student['first_name']} {student['last_name']}",
                "roll": student['roll_number'],
                "status": status,
                "marked": marked
            },
            "active_class": active_class
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/timetable')
@login_required
def timetable():
    timetable_slots = database.get_timetable()
    
    # Organize by day
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    schedule_by_day = {day: [] for day in days}
    for slot in timetable_slots:
        day = slot['day_of_week']
        if day in schedule_by_day:
            schedule_by_day[day].append(slot)
            
    return render_template('timetable.html', schedule_by_day=schedule_by_day, days=days)

@app.route('/students')
@login_required
def students():
    students_list = database.get_all_students()
    
    # Fetch all logs and group them by student_id to show history
    all_logs = database.get_attendance_logs()
    logs_by_student = {}
    for log in all_logs:
        sid = log['student_id']
        if sid not in logs_by_student:
            logs_by_student[sid] = []
        logs_by_student[sid].append(log)
        
    return render_template('students.html', students=students_list, logs_by_student=logs_by_student)

@app.route('/api/attendance/current_session', methods=['GET'])
@login_required
def api_current_session():
    try:
        now = datetime.datetime.now()
        day_of_week = now.strftime("%A")
        current_time_str = now.strftime("%H:%M")
        date_str = now.strftime("%Y-%m-%d")
        
        active_class = database.get_active_class(day_of_week, current_time_str)
        
        # Get all active students
        conn = database.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT student_id, first_name, last_name, roll_number, profile_image, department FROM Students WHERE status = 'Active'")
        students = [dict(row) for row in cursor.fetchall()]
        conn.close()
        
        if active_class:
            class_id = active_class['class_id']
            # Make sure logs are synced first
            database.sync_class_attendance_logs(class_id, date_str)
            
            for student in students:
                record = database.get_student_attendance_for_class(student['student_id'], class_id, date_str)
                student['status'] = record['status'] if record else 'Absent'
                student['log_id'] = record['log_id'] if record else None
        else:
            for student in students:
                student['status'] = 'No Active Class'
                student['log_id'] = None
                
        return jsonify({
            "success": True,
            "active_class": active_class,
            "students": students
        })
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/api/attendance/logs', methods=['GET'])
@login_required
def api_get_logs():
    logs = database.get_attendance_logs()
    return jsonify(logs)

@app.route('/api/attendance/override', methods=['POST'])
@login_required
def api_attendance_override():
    data = request.get_json()
    if not data or 'log_id' not in data or 'status' not in data:
        return jsonify({"success": False, "message": "Invalid request parameters"}), 400
        
    log_id = data['log_id']
    status = data['status']
    
    if status not in ['Present', 'Absent', 'Late']:
        return jsonify({"success": False, "message": "Invalid status value"}), 400
        
    try:
        database.update_attendance_status(log_id, status, "Admin_Manual")
        return jsonify({"success": True, "message": f"Attendance updated to {status} successfully."})
    except Exception as e:
        return jsonify({"success": False, "message": str(e)}), 500

@app.route('/api/student/register', methods=['POST'])
@login_required
def api_student_register():
    first_name = request.form.get('first_name')
    last_name = request.form.get('last_name')
    roll_number = request.form.get('roll_number')
    address = request.form.get('address')
    mobile_number = request.form.get('mobile_number')
    parent_mobile = request.form.get('parent_mobile')
    department = request.form.get('department')
    file = request.files.get('profile_image')
    
    if not first_name or not last_name or not roll_number:
        flash("First Name, Last Name, and Roll Number are required.", "danger")
        return redirect(url_for('students'))
        
    embedding = None
    profile_image = None
    if file and file.filename != '':
        if not allowed_file(file.filename):
            flash("Invalid image file format. Allowed formats: PNG, JPG, JPEG.", "danger")
            return redirect(url_for('students'))
            
        try:
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            if img is None:
                flash("Could not decode the uploaded image.", "danger")
                return redirect(url_for('students'))
                
            embedding = engine.get_embedding_from_image(img)
            if embedding is None:
                flash("No face detected in the uploaded image. Please upload a clear photo of your face.", "danger")
                return redirect(url_for('students'))
                
            # Create uploads dir and write photo file
            upload_dir = os.path.join(app.static_folder, 'uploads', 'profiles')
            os.makedirs(upload_dir, exist_ok=True)
            filename = f"{roll_number}.jpg"
            cv2.imwrite(os.path.join(upload_dir, filename), img)
            profile_image = filename
                
        except Exception as e:
            flash(f"Error processing image: {str(e)}", "danger")
            return redirect(url_for('students'))
            
    student_id = database.register_student(
        first_name, last_name, roll_number, embedding, address, mobile_number, parent_mobile, department, 'Active', profile_image
    )
    
    if student_id:
        engine.load_known_faces()
        # Immediately sync this new student with the active class slot, if any
        now = datetime.datetime.now()
        day_of_week = now.strftime("%A")
        current_time_str = now.strftime("%H:%M")
        date_str = now.strftime("%Y-%m-%d")
        active_class = database.get_active_class(day_of_week, current_time_str)
        if active_class:
            database.sync_class_attendance_logs(active_class['class_id'], date_str)
            
        if embedding is not None:
            flash(f"Student {first_name} {last_name} registered successfully with face fingerprint!", "success")
        else:
            flash(f"Student {first_name} {last_name} registered successfully without face fingerprint (image optional).", "warning")
    else:
        flash(f"Failed to register student. Roll number {roll_number} may already exist.", "danger")
        
    return redirect(url_for('students'))

@app.route('/api/student/update/<int:student_id>', methods=['POST'])
@login_required
def api_student_update(student_id):
    first_name = request.form.get('first_name')
    last_name = request.form.get('last_name')
    roll_number = request.form.get('roll_number')
    address = request.form.get('address')
    mobile_number = request.form.get('mobile_number')
    parent_mobile = request.form.get('parent_mobile')
    department = request.form.get('department')
    status = request.form.get('status')
    file = request.files.get('profile_image')
    
    if not first_name or not last_name or not roll_number:
        flash("First Name, Last Name, and Roll Number are required.", "danger")
        return redirect(url_for('students'))
        
    if status not in ['Active', 'Suspended']:
        status = 'Active'
        
    profile_image = None
    embedding_updated = False
    
    if file and file.filename != '':
        if not allowed_file(file.filename):
            flash("Invalid image file format. Allowed formats: PNG, JPG, JPEG.", "danger")
            return redirect(url_for('students'))
            
        try:
            file_bytes = np.frombuffer(file.read(), np.uint8)
            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            
            if img is None:
                flash("Could not decode the uploaded image.", "danger")
                return redirect(url_for('students'))
                
            # Try to get face embedding from updated image
            embedding = engine.get_embedding_from_image(img)
            if embedding is not None:
                conn = database.get_db_connection()
                cursor = conn.cursor()
                embedding_bytes = database.serialize_embedding(embedding)
                cursor.execute("UPDATE Students SET face_embeddings = ? WHERE student_id = ?", (embedding_bytes, student_id))
                conn.commit()
                conn.close()
                embedding_updated = True
                
            # Create uploads dir and write photo file
            upload_dir = os.path.join(app.static_folder, 'uploads', 'profiles')
            os.makedirs(upload_dir, exist_ok=True)
            filename = f"{roll_number}.jpg"
            cv2.imwrite(os.path.join(upload_dir, filename), img)
            profile_image = filename
            
        except Exception as e:
            flash(f"Error processing image update: {str(e)}", "danger")
            return redirect(url_for('students'))
        
    success = database.update_student_details(
        student_id, first_name, last_name, roll_number, address, mobile_number, parent_mobile, department, status, profile_image
    )
    
    if success:
        engine.load_known_faces()
        msg = "Student details updated successfully."
        if embedding_updated:
            msg += " (Facial biometric signature updated)."
        flash(msg, "success")
    else:
        flash("Failed to update student details. Roll number may already be in use.", "danger")
        
    return redirect(url_for('students'))

@app.route('/api/student/toggle_status/<int:student_id>', methods=['POST'])
@login_required
def api_student_toggle_status(student_id):
    try:
        student = database.get_student_by_id(student_id)
        if not student:
            flash("Student not found.", "danger")
            return redirect(url_for('students'))
            
        new_status = 'Suspended' if student.get('status') == 'Active' else 'Active'
        
        conn = database.get_db_connection()
        cursor = conn.cursor()
        cursor.execute("UPDATE Students SET status = ? WHERE student_id = ?", (new_status, student_id))
        conn.commit()
        conn.close()
        
        engine.load_known_faces()
        
        # If activated, sync class attendance logs immediately
        if new_status == 'Active':
            now = datetime.datetime.now()
            day_of_week = now.strftime("%A")
            current_time_str = now.strftime("%H:%M")
            date_str = now.strftime("%Y-%m-%d")
            active_class = database.get_active_class(day_of_week, current_time_str)
            if active_class:
                database.sync_class_attendance_logs(active_class['class_id'], date_str)
                
        flash(f"Student access updated to {new_status} successfully.", "success")
    except Exception as e:
        flash(f"Failed to update access status: {str(e)}", "danger")
        
    return redirect(url_for('students'))

@app.route('/api/student/delete_biometrics/<int:student_id>', methods=['POST'])
@login_required
def api_student_delete_biometrics(student_id):
    try:
        database.delete_student_embeddings(student_id)
        engine.load_known_faces()
        flash("Student face biometrics cleared successfully.", "success")
    except Exception as e:
        flash(f"Failed to clear student biometrics: {str(e)}", "danger")
    return redirect(url_for('students'))

@app.route('/api/student/delete/<int:student_id>', methods=['POST'])
@login_required
def api_student_delete(student_id):
    try:
        # Remove profile image file from disk first
        student = database.get_student_by_id(student_id)
        if student and student.get('profile_image'):
            try:
                image_path = os.path.join(app.static_folder, 'uploads', 'profiles', student['profile_image'])
                if os.path.exists(image_path):
                    os.remove(image_path)
            except Exception as ex:
                print(f"Error removing profile image file: {ex}")
                
        database.delete_student(student_id)
        engine.load_known_faces()
        flash("Student deleted successfully.", "success")
    except Exception as e:
        flash(f"Failed to delete student: {str(e)}", "danger")
    return redirect(url_for('students'))

@app.route('/api/timetable/add', methods=['POST'])
@login_required
def api_timetable_add():
    subject_name = request.form.get('subject_name')
    day_of_week = request.form.get('day_of_week')
    start_time = request.form.get('start_time')
    end_time = request.form.get('end_time')
    instructor_name = request.form.get('instructor_name')
    
    if not subject_name or not day_of_week or not start_time or not end_time or not instructor_name:
        flash("All timetable fields are required.", "danger")
        return redirect(url_for('timetable'))
        
    try:
        database.add_timetable_slot(subject_name, day_of_week, start_time, end_time, instructor_name)
        flash("Timetable slot added successfully.", "success")
    except Exception as e:
        flash(f"Failed to add timetable slot: {str(e)}", "danger")
        
    return redirect(url_for('timetable'))

@app.route('/api/timetable/update/<int:class_id>', methods=['POST'])
@login_required
def api_timetable_update(class_id):
    subject_name = request.form.get('subject_name')
    day_of_week = request.form.get('day_of_week')
    start_time = request.form.get('start_time')
    end_time = request.form.get('end_time')
    instructor_name = request.form.get('instructor_name')
    
    if not subject_name or not day_of_week or not start_time or not end_time or not instructor_name:
        flash("All timetable fields are required.", "danger")
        return redirect(url_for('timetable'))
        
    try:
        database.update_timetable_slot(class_id, subject_name, day_of_week, start_time, end_time, instructor_name)
        flash("Timetable slot updated successfully.", "success")
    except Exception as e:
        flash(f"Failed to update timetable slot: {str(e)}", "danger")
        
    return redirect(url_for('timetable'))

@app.route('/api/timetable/delete/<int:class_id>', methods=['POST'])
@login_required
def api_timetable_delete(class_id):
    try:
        database.delete_timetable_slot(class_id)
        flash("Timetable slot deleted successfully.", "success")
    except Exception as e:
        flash(f"Failed to delete timetable slot: {str(e)}", "danger")
    return redirect(url_for('timetable'))

if __name__ == '__main__':
    database.init_db()
    app.run(host='0.0.0.0', port=5000, debug=True)
