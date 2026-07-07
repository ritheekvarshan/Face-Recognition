import streamlit as st
import datetime
import os
import cv2
import numpy as np
import base64
import database
import pandas as pd
from recognition import FaceRecognizerEngine

# Initialize SQLite database schema
database.init_db()

# Set up page configurations
st.set_page_config(
    page_title="AI Face Attendance System",
    page_icon="👤",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Dark Mode Sleek CSS Injection
st.markdown("""
<style>
    /* Gradient headers */
    .header-style {
        background: linear-gradient(135deg, #1E88E5 0%, #1565C0 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 800;
        font-size: 2.5rem;
        margin-bottom: 0.5rem;
    }
    .subheader-style {
        color: #94A3B8;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    /* Sleek card elements */
    .custom-card {
        background-color: #1E293B;
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #334155;
        margin-bottom: 1.5rem;
    }
    
    .status-badge-present {
        background-color: #064E3B;
        color: #34D399;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 0.9rem;
    }
    .status-badge-onduty {
        background-color: #1E3A8A;
        color: #60A5FA;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 0.9rem;
    }
    .status-badge-late {
        background-color: #78350F;
        color: #FBBF24;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 0.9rem;
    }
    .status-badge-absent {
        background-color: #7F1D1D;
        color: #F87171;
        padding: 4px 8px;
        border-radius: 6px;
        font-weight: bold;
        font-size: 0.9rem;
    }
    
    /* Sidebar adjustments */
    section[data-testid="stSidebar"] {
        background-color: #0F172A;
        border-right: 1px solid #1E293B;
    }
</style>
""", unsafe_allow_html=True)

# Ensure folders exist
UPLOAD_DIR = os.path.join("static", "uploads", "profiles")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Initialize Session State
if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False

if 'print_student_id' not in st.session_state:
    st.session_state.print_student_id = None

if 'engine' not in st.session_state:
    with st.spinner("Loading Face Detection Models & Database Biometrics Cache..."):
        st.session_state.engine = FaceRecognizerEngine()

# --- ADMIN LOGIN GATEWAY ---
if not st.session_state.logged_in:
    st.markdown('<div class="header-style" style="text-align: center; margin-top: 50px;">FaceAttend AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader-style" style="text-align: center;">Administrative Biometric Attendance Portal</div>', unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 1.4, 1])
    with col2:
        st.markdown('<div class="custom-card">', unsafe_allow_html=True)
        st.markdown('<h3 style="margin-top: 0; text-align: center;">Administrator Sign In</h3>', unsafe_allow_html=True)
        with st.form("login_form"):
            username = st.text_input("Username", value="", placeholder="Enter admin username")
            password = st.text_input("Password", type="password", placeholder="Enter admin password")
            submit_btn = st.form_submit_button("Authenticate Access", use_container_width=True)
            if submit_btn:
                if username == 'admin' and password == 'admin123':
                    st.session_state.logged_in = True
                    st.success("Authentication successful! Loading console...")
                    st.rerun()
                else:
                    st.error("Invalid administrator username or password credentials.")
        st.markdown('</div>', unsafe_allow_html=True)
    st.stop()

# --- LOGGED-IN PORTAL ---

# Sidebar Navigation Panel
st.sidebar.markdown('<h1 style="color:#1E88E5; font-size:1.8rem; font-weight:800; margin-bottom:5px; margin-top:-30px;">FaceAttend AI</h1>', unsafe_allow_html=True)
st.sidebar.markdown('<p style="color:#64748B; font-size:0.9rem; margin-bottom:20px;">Management Control Panel</p>', unsafe_allow_html=True)

page = st.sidebar.radio(
    "Console Menu",
    ["Dashboard", "Students Directory", "Timetable Management", "Attendance Logs"]
)

st.sidebar.markdown("---")
st.sidebar.markdown("🔒 **Account Security**")
st.sidebar.caption("Role: System Administrator")
if st.sidebar.button("Sign Out / Lock Console", use_container_width=True):
    st.session_state.logged_in = False
    st.success("Successfully logged out.")
    st.rerun()

# --- CONSOLE VIEWS ---

# VIEW 1: DASHBOARD (Active class slot, real-time cameras scanner, session logs list, overrides)
if page == "Dashboard":
    st.markdown('<div class="header-style">Dashboard Console</div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader-style">Monitor real-time class attendance session statuses and scan face biometrics.</div>', unsafe_allow_html=True)
    
    # Active Class & Time slots calculation
    now = datetime.datetime.now()
    day_of_week = now.strftime("%A")
    current_time_str = now.strftime("%H:%M")
    date_str = now.strftime("%Y-%m-%d")
    
    active_class = database.get_active_class(day_of_week, current_time_str)
    
    # Stats Panels Grid
    col_time, col_class, col_attendance_stat = st.columns([1, 1.5, 1])
    with col_time:
        st.markdown(f"""
        <div class="custom-card">
            <small style="color:#94A3B8; font-weight: 600; text-transform: uppercase;">CURRENT TIME</small>
            <h3 style="margin:5px 0 0 0; font-size:1.6rem; color: #f8fafc;">{now.strftime("%H:%M:%S")}</h3>
            <span style="color:#64748B; font-size:0.9rem;">{day_of_week}, {date_str}</span>
        </div>
        """, unsafe_allow_html=True)
        
    with col_class:
        if active_class:
            database.sync_class_attendance_logs(active_class['class_id'], date_str)
            st.markdown(f"""
            <div class="custom-card" style="border-left: 4px solid #10B981;">
                <small style="color:#10B981; font-weight:bold; text-transform: uppercase;">ACTIVE CLASS SLOT</small>
                <h3 style="margin:5px 0 0 0; font-size:1.6rem; color:#f8fafc;">{active_class['subject_name']}</h3>
                <span style="color:#94A3B8; font-size:0.9rem;">{active_class['start_time']} - {active_class['end_time']} | Prof. {active_class['instructor_name']}</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="custom-card" style="border-left: 4px solid #EF4444;">
                <small style="color:#EF4444; font-weight:bold; text-transform: uppercase;">ACTIVE CLASS SLOT</small>
                <h3 style="margin:5px 0 0 0; font-size:1.6rem; color:#f8fafc;">No Scheduled Class</h3>
                <span style="color:#94A3B8; font-size:0.9rem;">No active class slot registered for this day/time.</span>
            </div>
            """, unsafe_allow_html=True)
            
    with col_attendance_stat:
        conn = database.get_db_connection()
        cursor = conn.cursor()
        if active_class:
            cursor.execute("SELECT status, count(*) as count FROM AttendanceLogs WHERE class_id = ? AND date(timestamp) = date(?) GROUP BY status", (active_class['class_id'], date_str))
            counts = {row['status']: row['count'] for row in cursor.fetchall()}
            present = counts.get('Present', 0) + counts.get('Late', 0) + counts.get('On Duty', 0)
            absent = counts.get('Absent', 0)
            st.markdown(f"""
            <div class="custom-card">
                <small style="color:#94A3B8; font-weight: 600; text-transform: uppercase;">SESSION RECORD</small>
                <h3 style="margin:5px 0 0 0; font-size:1.6rem; color:#f8fafc;">P: {present} | A: {absent}</h3>
                <span style="color:#64748B; font-size:0.9rem;">Total Registered Active: {present + absent}</span>
            </div>
            """, unsafe_allow_html=True)
        else:
            cursor.execute("SELECT count(*) as count FROM Students WHERE status = 'Active'")
            active_std = cursor.fetchone()['count']
            cursor.execute("SELECT count(*) as count FROM Students WHERE status = 'Suspended'")
            susp_std = cursor.fetchone()['count']
            st.markdown(f"""
            <div class="custom-card">
                <small style="color:#94A3B8; font-weight: 600; text-transform: uppercase;">STUDENT DIRECTORY STATS</small>
                <h3 style="margin:5px 0 0 0; font-size:1.6rem; color:#f8fafc;">{active_std} Active Profiles</h3>
                <span style="color:#64748B; font-size:0.9rem;">{susp_std} suspended student records.</span>
            </div>
            """, unsafe_allow_html=True)
        conn.close()

    # Left & Right Console Layout
    col_left, col_right = st.columns([1.1, 0.9])
    
    with col_left:
        st.markdown("### 📷 Biometrics Scanner Portal")
        
        scan_mode = st.radio(
            "Select Scanner Interface",
            ["Browser Webcam Capture", "Simulated Random Scan (Demo)", "Launch Local OS Camera Window"],
            horizontal=True
        )
        
        if scan_mode == "Browser Webcam Capture":
            run_cam = st.toggle("📷 Start Scanner Camera", value=False)
            if run_cam:
                camera_image = st.camera_input("Scanner Camera")
                if camera_image is not None:
                    bytes_data = camera_image.getvalue()
                    np_arr = np.frombuffer(bytes_data, np.uint8)
                    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                    
                    h, w = img.shape[:2]
                    st.session_state.engine.detector.setInputSize((w, h))
                    retval, faces = st.session_state.engine.detector.detect(img)
                    
                    annotated_img = img.copy()
                    
                    if retval and faces is not None:
                        detected_faces = []
                        for face in faces:
                            box = [int(x) for x in face[:4]]
                            x, y, w_box, h_box = box
                            x = max(0, x)
                            y = max(0, y)
                            w_box = min(w - x, w_box)
                            h_box = min(h - y, h_box)
                            
                            name = "Unknown"
                            roll = ""
                            dist = 9.9
                            status = "None"
                            marked = False
                            
                            try:
                                aligned = st.session_state.engine.recognizer.alignCrop(img, face)
                                emb = st.session_state.engine.recognizer.feature(aligned)[0]
                                student, match_dist = st.session_state.engine.match_face(emb)
                                
                                if student:
                                    name = f"{student['first_name']} {student['last_name']}"
                                    roll = student['roll_number']
                                    dist = float(match_dist)
                                    
                                    if student.get('status') == 'Suspended':
                                        status = "Access Suspended"
                                        cv2.rectangle(annotated_img, (x, y), (x + w_box, y + h_box), (0, 0, 255), 2)
                                        cv2.putText(annotated_img, "ACCESS DENIED (SUSPENDED)", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                                    else:
                                        cv2.rectangle(annotated_img, (x, y), (x + w_box, y + h_box), (0, 255, 0), 2)
                                        cv2.putText(annotated_img, f"{name} ({dist:.2f})", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                                        
                                        if active_class:
                                            student_id = student['student_id']
                                            class_id = active_class['class_id']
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
                                                marked = True
                                            else:
                                                status = "Already Marked"
                                                marked = True
                                        else:
                                            status = "Out of Class Hours"
                                else:
                                    cv2.rectangle(annotated_img, (x, y), (x + w_box, y + h_box), (0, 0, 255), 2)
                                    cv2.putText(annotated_img, f"Unknown ({match_dist:.2f})" if match_dist else "Unknown", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                            except Exception as ex:
                                st.error(f"Error extracting face embedding features: {ex}")
                                
                            # Present Status Message Feedback
                            if name == "Unknown":
                                st.error("Face Identification Error: Unknown person scanned.")
                            elif status == "Access Suspended":
                                st.error(f"Access Denied: {name} ({roll})'s administrative status is Suspended.")
                            elif status == "Already Marked":
                                st.warning(f"Scan Info: {name} ({roll})'s attendance has already been logged today.")
                            elif marked:
                                st.success(f"Attendance Logged: Identified {name} ({roll}) as **{status}**.")
                            elif status == "Out of Class Hours":
                                st.info(f"Student {name} ({roll}) identified, but currently out of timetable class hours.")
                                
                        # Convert to RGB to render in Streamlit
                        annotated_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
                        st.image(annotated_rgb, caption="Biometric Scan Process Result", use_column_width=True)
                    else:
                        st.warning("No face profiles detected in scanner view frame. Ensure proper positioning.")
            else:
                st.info("Scanner camera is stopped. Turn on the switch above to start capturing.")
                    
        elif scan_mode == "Simulated Random Scan (Demo)":
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown("<h5>Demo Sandbox Mode</h5>", unsafe_allow_html=True)
            st.write("Trigger artificial logs to simulate system scanner inputs.")
            if st.button("Simulate Scanner Detection", use_container_width=True):
                if not active_class:
                    st.error("Simulation failed. No active class slot scheduled in the timetable today at this hour.")
                else:
                    students_list = database.get_all_students()
                    known_students = [s for s in students_list if s['face_embeddings'] is not None]
                    if not known_students:
                        st.error("Simulation failed. There are no registered student profiles with biometrics in database.")
                    else:
                        import random
                        student = random.choice(known_students)
                        student_id = student['student_id']
                        class_id = active_class['class_id']
                        name = f"{student['first_name']} {student['last_name']}"
                        roll = student['roll_number']
                        
                        if student.get('status') == 'Suspended':
                            st.error(f"Simulation Rejected: Blocked suspended student {name} ({roll}) access.")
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
                                st.success(f"Simulated biometric match success! Marked {name} ({roll}) as **{status}**.")
                            else:
                                st.warning(f"Student {name} ({roll}) has already been marked today.")
            st.markdown('</div>', unsafe_allow_html=True)
            
        elif scan_mode == "Launch Local OS Camera Window":
            st.markdown('<div class="custom-card">', unsafe_allow_html=True)
            st.markdown("<h5>Local OpenCV Window Stream</h5>", unsafe_allow_html=True)
            st.write("Launch a high-performance local camera display window on the host hardware (requires physical device camera index 0 access).")
            if st.button("Launch System Camera Stream Window", use_container_width=True):
                st.info("Local video stream window launched on server host screen. Focus window and press 'q' to shut down stream.")
                success = st.session_state.engine.start_recognition_loop()
                if not success:
                    st.error("Failed to acquire connection to local device camera (Index 0).")
                else:
                    st.success("Closed local camera stream connection.")
                    st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

    with col_right:
        st.markdown("### 📝 Active Session Attendance Roster")
        if active_class:
            class_id = active_class['class_id']
            # Sync session logs
            database.sync_class_attendance_logs(class_id, date_str)
            
            # Fetch active students
            conn = database.get_db_connection()
            cursor = conn.cursor()
            cursor.execute("SELECT student_id, first_name, last_name, roll_number, profile_image, department FROM Students WHERE status = 'Active'")
            students = [dict(row) for row in cursor.fetchall()]
            conn.close()
            
            if students:
                st.write(f"Roster list date: **{date_str}**")
                for s in students:
                    record = database.get_student_attendance_for_class(s['student_id'], class_id, date_str)
                    current_status = record['status'] if record else 'Absent'
                    log_id = record['log_id'] if record else None
                    
                    st.markdown(f"""
                    <div style="background-color:#1E293B; border-radius:8px; padding:12px; border-left:4px solid {'#10B981' if current_status=='Present' else '#3B82F6' if current_status=='On Duty' else '#F59E0B' if current_status=='Late' else '#EF4444'}; margin-bottom:10px;">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <div>
                                <strong style="font-size:1rem; color:#f8fafc;">{s['first_name']} {s['last_name']}</strong> <span style="color:#94A3B8; font-size:0.85rem;">({s['department']})</span><br/>
                                <small style="color:#64748B;">Roll Number: {s['roll_number']}</small>
                            </div>
                            <div>
                                <span class="{'status-badge-present' if current_status=='Present' else 'status-badge-onduty' if current_status=='On Duty' else 'status-badge-late' if current_status=='Late' else 'status-badge-absent'}">{current_status}</span>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Manual Override Selectbox below the panel
                    if log_id:
                        options = ["Absent", "Present", "Late", "On Duty"]
                        default_idx = options.index(current_status) if current_status in options else 0
                        new_status = st.selectbox(
                            f"Override Status: {s['first_name']} {s['last_name']}",
                            options,
                            index=default_idx,
                            key=f"roster_over_{s['student_id']}",
                            label_visibility="collapsed"
                        )
                        if new_status != current_status:
                            database.update_attendance_status(log_id, new_status, "Admin_Manual")
                            st.toast(f"Status overridden: {s['first_name']} set to {new_status}", icon="📝")
                            st.rerun()
            else:
                st.info("No active students found in directory database. Please add students first.")
        else:
            st.info("Roster management is only enabled during active class hours.")

# VIEW 2: STUDENTS DIRECTORY (List profiles, register students, edit, delete, biometrics toggle, history)
elif page == "Students Directory":
    st.markdown('<div class="header-style">Students Directory</div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader-style">Register profiles, update details, toggle student status, and inspect history logs.</div>', unsafe_allow_html=True)
    
    # Print Preview Box
    if st.session_state.print_student_id:
        print_std = database.get_student_by_id(st.session_state.print_student_id)
        if print_std:
            st.markdown('<div class="custom-card" style="border-left: 4px solid #1E88E5;">', unsafe_allow_html=True)
            st.markdown('<h3 style="margin-top:0;">🖨️ Profile Print Preview</h3>', unsafe_allow_html=True)
            
            # Close Preview Button
            if st.button("❌ Close Print Preview", key="close_preview"):
                st.session_state.print_student_id = None
                st.rerun()
                
            # Compute stats
            all_logs = database.get_attendance_logs()
            std_logs = [l for l in all_logs if l['student_id'] == print_std['student_id']]
            total_sessions = len(std_logs)
            present_sessions = sum(1 for l in std_logs if l['status'] in ['Present', 'Late', 'On Duty'])
            rate = (present_sessions / total_sessions) * 100 if total_sessions > 0 else 0
            
            # Load profile picture base64
            img_base64 = ""
            profile_pic = print_std.get('profile_image')
            if profile_pic:
                pic_path = os.path.join(UPLOAD_DIR, profile_pic)
                if os.path.exists(pic_path):
                    try:
                        with open(pic_path, "rb") as image_file:
                            img_base64 = base64.b64encode(image_file.read()).decode('utf-8')
                    except Exception:
                        pass

            img_html = f'<img src="data:image/jpeg;base64,{img_base64}" style="width:110px; height:110px; object-fit:cover; border-radius:8px; border: 1px solid #ddd;"/>' if img_base64 else '<div style="width:110px; height:110px; border:1px dashed #ccc; border-radius:8px; display:flex; align-items:center; justify-content:center; color:#888;">No Photo</div>'
            
            logs_rows = ""
            for l in std_logs[:10]:
                logs_rows += f"""
                <tr>
                    <td style="padding: 6px; border-bottom: 1px solid #eee;">{l['timestamp']}</td>
                    <td style="padding: 6px; border-bottom: 1px solid #eee;">{l['subject_name']}</td>
                    <td style="padding: 6px; border-bottom: 1px solid #eee; font-weight:bold;">{l['status']}</td>
                    <td style="padding: 6px; border-bottom: 1px solid #eee;">{l['marked_by']}</td>
                </tr>
                """
            if not logs_rows:
                logs_rows = '<tr><td colspan="4" style="padding:10px; text-align:center; color:#888;">No attendance history.</td></tr>'
                
            print_html = f"""
            <html>
            <head>
                <style>
                    body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; color: #333; margin: 10px; background-color: #fff; }}
                    .dossier {{ border: 2px solid #334155; border-radius: 12px; padding: 20px; max-width: 580px; margin: 0 auto; box-shadow: 0 4px 6px rgba(0,0,0,0.05); }}
                    .banner {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 2px solid #334155; padding-bottom: 12px; margin-bottom: 15px; }}
                    .sys-title {{ font-size: 22px; font-weight: 800; color: #1E88E5; margin: 0; }}
                    .sys-subtitle {{ font-size: 12px; color: #64748B; margin: 2px 0 0 0; }}
                    .detail-row {{ margin: 6px 0; font-size: 14px; display: flex; }}
                    .lbl {{ font-weight: bold; width: 140px; color: #475569; }}
                    .val {{ color: #1E293B; }}
                    .section-hdr {{ font-size: 14px; font-weight: bold; margin-top: 15px; margin-bottom: 6px; border-bottom: 1px solid #94A3B8; padding-bottom: 3px; color: #334155; }}
                    table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
                    th {{ text-align: left; padding: 5px; background-color: #F1F5F9; border-bottom: 1px solid #CBD5E1; color: #475569; }}
                    @media print {{
                        body {{ margin: 0; background-color: #fff; }}
                        .dossier {{ border: none; box-shadow: none; max-width: 100%; padding: 0; }}
                        .no-print {{ display: none !important; }}
                    }}
                </style>
            </head>
            <body>
                <div class="dossier">
                    <div class="banner">
                        <div>
                            <h2 class="sys-title">FaceAttend AI</h2>
                            <p class="sys-subtitle">Official Student Biometric Profile Summary</p>
                        </div>
                        <div>{img_html}</div>
                    </div>
                    
                    <div class="detail-row"><span class="lbl">Full Name:</span><span class="val">{print_std['first_name']} {print_std['last_name']}</span></div>
                    <div class="detail-row"><span class="lbl">Roll Number:</span><span class="val">{print_std['roll_number']}</span></div>
                    <div class="detail-row"><span class="lbl">Department:</span><span class="val">{print_std['department'] or 'Unassigned'}</span></div>
                    <div class="detail-row"><span class="lbl">Account Status:</span><span class="val">{print_std['status']}</span></div>
                    <div class="detail-row"><span class="lbl">Mobile Contact:</span><span class="val">{print_std['mobile_number'] or 'N/A'}</span></div>
                    <div class="detail-row"><span class="lbl">Emergency contact:</span><span class="val">{print_std['parent_mobile'] or 'N/A'}</span></div>
                    <div class="detail-row"><span class="lbl">Residential Address:</span><span class="val">{print_std['address'] or 'N/A'}</span></div>
                    <div class="detail-row"><span class="lbl">Attendance Rate:</span><span class="val"><strong>{rate:.1f}%</strong> ({present_sessions}/{total_sessions} sessions)</span></div>
                    
                    <div class="section-hdr">Recent Activity Logs (Max 10)</div>
                    <table>
                        <thead>
                            <tr>
                                <th>Timestamp</th>
                                <th>Class/Subject</th>
                                <th>Status</th>
                                <th>Marked By</th>
                            </tr>
                        </thead>
                        <tbody>
                            {logs_rows}
                        </tbody>
                    </table>
                    
                    <div class="no-print" style="margin-top: 20px; text-align: center;">
                        <button onclick="window.print();" style="padding: 8px 16px; font-size: 14px; background-color: #1E88E5; color: #fff; border: none; border-radius: 6px; cursor: pointer; font-weight:bold;">🖨️ Trigger Print</button>
                    </div>
                </div>
                <script>
                    window.onload = function() {{
                        window.print();
                    }}
                </script>
            </body>
            </html>
            """
            
            import streamlit.components.v1 as components
            components.html(print_html, height=600, scrolling=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
    # Collapsible Registration View Form
    with st.expander("➕ Register New Student Profile", expanded=False):
        with st.form("register_student_form", clear_on_submit=True):
            col_reg1, col_reg2 = st.columns(2)
            with col_reg1:
                reg_first = st.text_input("First Name*", placeholder="Enter first name")
                reg_last = st.text_input("Last Name*", placeholder="Enter last name")
                reg_roll = st.text_input("Roll Number (Unique)*", placeholder="e.g. CS202601")
                reg_dept = st.text_input("Department/Major", placeholder="e.g. Computer Science")
            with col_reg2:
                reg_mob = st.text_input("Mobile Number Contact", placeholder="e.g. +1-555-0101")
                reg_parent = st.text_input("Emergency/Parent Contact", placeholder="e.g. +1-555-0102")
                reg_addr = st.text_area("Residential Address Details", placeholder="Enter full address details")
            
            reg_photo = st.file_uploader("Upload Biometric Profile Photo (Optional)", type=["png", "jpg", "jpeg"])
            
            st.markdown("<small style='color:#94A3B8;'>* Note: Fields demarcated with * are strictly required. Adding a clear facial photo saves biometric signatures.</small>", unsafe_allow_html=True)
            submit_reg = st.form_submit_button("Register Student Record Profile", use_container_width=True)
            
            if submit_reg:
                if not reg_first or not reg_last or not reg_roll:
                    st.error("First Name, Last Name, and Roll Number are strictly required fields.")
                else:
                    embedding = None
                    profile_image = None
                    
                    if reg_photo:
                        try:
                            file_bytes = np.frombuffer(reg_photo.read(), np.uint8)
                            img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                            
                            if img is not None:
                                embedding = st.session_state.engine.get_embedding_from_image(img)
                                if embedding is None:
                                    st.warning("Face detection failed. No profile face recognized. Registering student without biometric signature cache.")
                                else:
                                    filename = f"{reg_roll}.jpg"
                                    cv2.imwrite(os.path.join(UPLOAD_DIR, filename), img)
                                    profile_image = filename
                            else:
                                st.error("Image decoding failed. Please use proper formatting.")
                        except Exception as e:
                            st.error(f"Image processing pipeline failure error: {e}")
                    
                    # Register Student in DB
                    student_id = database.register_student(
                        reg_first, reg_last, reg_roll, embedding, reg_addr, reg_mob, reg_parent, reg_dept, 'Active', profile_image
                    )
                    
                    if student_id:
                        st.session_state.engine.load_known_faces()
                        # Sync logs immediately if active session exists
                        now = datetime.datetime.now()
                        day_of_week = now.strftime("%A")
                        current_time_str = now.strftime("%H:%M")
                        date_str = now.strftime("%Y-%m-%d")
                        active_class = database.get_active_class(day_of_week, current_time_str)
                        if active_class:
                            database.sync_class_attendance_logs(active_class['class_id'], date_str)
                            
                        if embedding is not None:
                            st.success(f"Success! {reg_first} {reg_last} registered with facial biometrics.")
                        else:
                            st.warning(f"Success! Registered {reg_first} {reg_last} without facial biometrics.")
                        st.rerun()
                    else:
                        st.error(f"Registration failed. Roll number '{reg_roll}' already exists in student records.")

    # Database Search Roster Bar
    search_query = st.text_input("🔍 Search Student Database", placeholder="Filter roster list by Name, Department, or Roll Number")
    
    # Retrieve student lists
    all_students = database.get_all_students()
    
    if search_query:
        search_query_lower = search_query.lower()
        filtered_students = [
            s for s in all_students 
            if search_query_lower in s['first_name'].lower() 
            or search_query_lower in s['last_name'].lower() 
            or search_query_lower in s['roll_number'].lower()
            or (s['department'] and search_query_lower in s['department'].lower())
        ]
    else:
        filtered_students = all_students

    if not filtered_students:
        st.info("No matching student profile logs found.")
    else:
        st.write(f"Total Matches: **{len(filtered_students)}**")
        for std in filtered_students:
            status_text = "Active" if std['status'] == 'Active' else "Suspended"
            
            with st.expander(f"👤 {std['first_name']} {std['last_name']} ({std['roll_number']}) — {std['department'] or 'No Dept'} — [{status_text}]"):
                col_info, col_actions = st.columns([2, 1])
                
                with col_info:
                    st.markdown("#### Student Dossier Details")
                    
                    profile_pic = std.get('profile_image')
                    if profile_pic:
                        pic_path = os.path.join(UPLOAD_DIR, profile_pic)
                        if os.path.exists(pic_path):
                            st.image(pic_path, width=150, caption=f"Roll ID: {std['roll_number']}")
                        else:
                            st.warning("Linked profile photo file not found on disk storage.")
                    else:
                        st.info("No registered biometric photo uploaded.")
                    
                    st.write(f"**First Name:** {std['first_name']}")
                    st.write(f"**Last Name:** {std['last_name']}")
                    st.write(f"**Roll Number:** `{std['roll_number']}`")
                    st.write(f"**Department:** {std['department'] or 'Unassigned'}")
                    st.write(f"**Mobile Contact:** {std['mobile_number'] or 'N/A'}")
                    st.write(f"**Parent contact:** {std['parent_mobile'] or 'N/A'}")
                    st.write(f"**Residential Address:** {std['address'] or 'N/A'}")
                    
                    if std['embedding'] is not None:
                        st.success("✅ Facial biometric signature cached (128-D embedding). Ready for AI scans.")
                    else:
                        st.warning("⚠️ No biometric face credentials cached. Facial scanning disabled.")
                        
                with col_actions:
                    st.markdown("#### Registry Actions")
                    
                    # Active Toggle Access
                    toggle_label = "Suspend Account Privileges" if std['status'] == 'Active' else "Activate Account Privileges"
                    if st.button(toggle_label, key=f"toggle_acc_{std['student_id']}", use_container_width=True):
                        new_status = 'Suspended' if std['status'] == 'Active' else 'Active'
                        conn = database.get_db_connection()
                        cursor = conn.cursor()
                        cursor.execute("UPDATE Students SET status = ? WHERE student_id = ?", (new_status, std['student_id']))
                        conn.commit()
                        conn.close()
                        st.session_state.engine.load_known_faces()
                        
                        if new_status == 'Active':
                            now = datetime.datetime.now()
                            day_of_week = now.strftime("%A")
                            current_time_str = now.strftime("%H:%M")
                            date_str = now.strftime("%Y-%m-%d")
                            active_class = database.get_active_class(day_of_week, current_time_str)
                            if active_class:
                                database.sync_class_attendance_logs(active_class['class_id'], date_str)
                                
                        st.success(f"Updated account privileges for {std['first_name']} to {new_status}!")
                        st.rerun()
                        
                    # Delete Embedding signature
                    if std['embedding'] is not None:
                        if st.button("Delete Face Embedding Biometrics", key=f"delete_bio_{std['student_id']}", use_container_width=True):
                            database.delete_student_embeddings(std['student_id'])
                            st.session_state.engine.load_known_faces()
                            st.success("Cleared face embeddings caching records from database.")
                            st.rerun()
                            
                    # Edit profile toggle view form
                    edit_panel = st.checkbox("Toggle Profile Edit Mode", key=f"edit_panel_toggle_{std['student_id']}")
                    if edit_panel:
                        with st.form(f"edit_form_student_{std['student_id']}"):
                            ed_first = st.text_input("First Name", value=std['first_name'])
                            ed_last = st.text_input("Last Name", value=std['last_name'])
                            ed_roll = st.text_input("Roll Number", value=std['roll_number'])
                            ed_dept = st.text_input("Department", value=std['department'] or "")
                            ed_mob = st.text_input("Mobile Contact", value=std['mobile_number'] or "")
                            ed_parent = st.text_input("Parent Contact", value=std['parent_mobile'] or "")
                            ed_addr = st.text_area("Address", value=std['address'] or "")
                            ed_pic = st.file_uploader("Replace Profile Photo", type=["png", "jpg", "jpeg"], key=f"edit_pic_uploader_{std['student_id']}")
                            
                            submit_edit = st.form_submit_button("Save Profile Updates", use_container_width=True)
                            
                            if submit_edit:
                                update_img = None
                                if ed_pic:
                                    try:
                                        file_bytes = np.frombuffer(ed_pic.read(), np.uint8)
                                        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
                                        if img is not None:
                                            emb = st.session_state.engine.get_embedding_from_image(img)
                                            if emb is not None:
                                                conn = database.get_db_connection()
                                                cursor = conn.cursor()
                                                embedding_bytes = database.serialize_embedding(emb)
                                                cursor.execute("UPDATE Students SET face_embeddings = ? WHERE student_id = ?", (embedding_bytes, std['student_id']))
                                                conn.commit()
                                                conn.close()
                                                st.toast("Facial biometric signature updated!", icon="👤")
                                            
                                            filename = f"{ed_roll}.jpg"
                                            cv2.imwrite(os.path.join(UPLOAD_DIR, filename), img)
                                            update_img = filename
                                    except Exception as ex:
                                        st.error(f"Image processing failed: {ex}")
                                        
                                success = database.update_student_details(
                                    std['student_id'], ed_first, ed_last, ed_roll, ed_addr, ed_mob, ed_parent, ed_dept, std['status'], update_img
                                )
                                if success:
                                    st.session_state.engine.load_known_faces()
                                    st.success("Successfully updated student details.")
                                    st.rerun()
                                else:
                                    st.error("Failed to update profile details. Roll number is already in use.")
                                    
                    # Absolute Delete Profile
                    if st.button("🚨 Delete Student Profile Roster", key=f"absolute_delete_{std['student_id']}", use_container_width=True):
                        if std.get('profile_image'):
                            try:
                                img_path = os.path.join(UPLOAD_DIR, std['profile_image'])
                                if os.path.exists(img_path):
                                    os.remove(img_path)
                            except Exception as ex:
                                print(f"File remove error: {ex}")
                        database.delete_student(std['student_id'])
                        st.session_state.engine.load_known_faces()
                        st.success("Student records completely deleted from database.")
                        st.rerun()
                        
                    # Print Student Profile button
                    if st.button("🖨️ Print Student Dossier", key=f"print_btn_{std['student_id']}", use_container_width=True):
                        st.session_state.print_student_id = std['student_id']
                        st.rerun()
                
                # Student logs list
                st.markdown("---")
                st.markdown("##### Attendance History Log File")
                all_logs = database.get_attendance_logs()
                std_logs = [l for l in all_logs if l['student_id'] == std['student_id']]
                
                if std_logs:
                    total_sessions = len(std_logs)
                    present_sessions = sum(1 for l in std_logs if l['status'] in ['Present', 'Late', 'On Duty'])
                    rate = (present_sessions / total_sessions) * 100 if total_sessions > 0 else 0
                    st.write(f"Roster Attendance rate: **{rate:.1f}%** ({present_sessions}/{total_sessions} classes)")
                    
                    # Build edit dataframe for individual student logs
                    std_display_df = pd.DataFrame(std_logs)[[
                        'log_id', 'timestamp', 'subject_name', 'status', 'marked_by', 'instructor_name'
                    ]].rename(columns={
                        'log_id': 'Log ID',
                        'timestamp': 'Timestamp',
                        'subject_name': 'Subject/Class',
                        'status': 'Status',
                        'marked_by': 'Marked By',
                        'instructor_name': 'Instructor'
                    })
                    
                    st.write("💡 Double-click 'Status' cell below to override this student's attendance:")
                    
                    std_editor_key = f"std_logs_editor_{std['student_id']}"
                    edited_std_data = st.data_editor(
                        std_display_df,
                        column_config={
                            "Log ID": None,
                            "Status": st.column_config.SelectboxColumn(
                                "Status",
                                options=["Present", "Late", "Absent", "On Duty"],
                                required=True,
                            )
                        },
                        disabled=["Timestamp", "Subject/Class", "Marked By", "Instructor"],
                        use_container_width=True,
                        hide_index=True,
                        key=std_editor_key
                    )
                    
                    # Write changes back to database
                    if std_editor_key in st.session_state and st.session_state[std_editor_key] and "edited_rows" in st.session_state[std_editor_key]:
                        edited_rows = st.session_state[std_editor_key]["edited_rows"]
                        if edited_rows:
                            need_rerun = False
                            for index, changes in edited_rows.items():
                                if "Status" in changes:
                                    new_status = changes["Status"]
                                    log_id = int(std_display_df.iloc[index]["Log ID"])
                                    current_db_status = std_display_df.iloc[index]["Status"]
                                    if new_status != current_db_status:
                                        database.update_attendance_status(log_id, new_status, "Admin_Manual")
                                        st.toast(f"Status updated to {new_status}!", icon="📝")
                                        need_rerun = True
                            if need_rerun:
                                st.rerun()
                else:
                    st.info("No recorded attendance history logged for this student profile.")

# VIEW 3: TIMETABLE MANAGEMENT (Weekly view list, Add, Edit, Delete slots)
elif page == "Timetable Management":
    st.markdown('<div class="header-style">Timetable Management</div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader-style">Configure class slots, subjects, timings, and instructor assignments.</div>', unsafe_allow_html=True)
    
    # Form to add slot
    with st.expander("➕ Add Class Schedule Slot", expanded=False):
        with st.form("add_timetable_form"):
            col_t1, col_t2 = st.columns(2)
            with col_t1:
                t_sub = st.text_input("Subject Name*", placeholder="e.g. AI & Deep Learning")
                t_day = st.selectbox("Day of Week*", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
                t_inst = st.text_input("Instructor Name*", placeholder="e.g. Dr. Antigravity")
            with col_t2:
                t_start = st.text_input("Start Time (HH:MM)*", placeholder="e.g. 09:00")
                t_end = st.text_input("End Time (HH:MM)*", placeholder="e.g. 10:30")
                
            submit_slot = st.form_submit_button("Add Schedule Slot", use_container_width=True)
            if submit_slot:
                if not t_sub or not t_day or not t_inst or not t_start or not t_end:
                    st.error("All schedule slot fields are required.")
                else:
                    try:
                        database.add_timetable_slot(t_sub, t_day, t_start, t_end, t_inst)
                        st.success("New timetable slot added successfully.")
                        st.rerun()
                    except Exception as e:
                        st.error(f"Failed to save schedule slot: {e}")

    # Display slots grouped by day
    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    timetable_slots = database.get_timetable()
    
    schedule_by_day = {day: [] for day in days}
    for slot in timetable_slots:
        day = slot['day_of_week']
        if day in schedule_by_day:
            schedule_by_day[day].append(slot)
            
    for day in days:
        slots = schedule_by_day[day]
        st.markdown(f"#### 📅 {day}")
        
        if not slots:
            st.info("No class schedules registered for this day.")
        else:
            for s in slots:
                col_details, col_actions = st.columns([3, 1])
                with col_details:
                    st.markdown(f"""
                    <div style="background-color:#1E293B; border-radius:8px; padding:12px; margin-bottom:10px; border-left:4px solid #1E88E5;">
                        <span style="font-size:1.1rem; font-weight:bold; color:#f8fafc;">{s['subject_name']}</span><br/>
                        <span style="font-size:0.9rem; color:#94A3B8;">⏰ Time: {s['start_time']} - {s['end_time']} | 👤 Instructor: Prof. {s['instructor_name']}</span>
                    </div>
                    """, unsafe_allow_html=True)
                with col_actions:
                    # Edit & Delete forms
                    edit_exp = st.expander("✏️ Edit")
                    with edit_exp:
                        with st.form(f"edit_slot_{s['class_id']}"):
                            ed_sub = st.text_input("Subject Name", value=s['subject_name'])
                            ed_day = st.selectbox("Day of Week", days, index=days.index(s['day_of_week']))
                            ed_start = st.text_input("Start Time (HH:MM)", value=s['start_time'])
                            ed_end = st.text_input("End Time (HH:MM)", value=s['end_time'])
                            ed_inst = st.text_input("Instructor Name", value=s['instructor_name'])
                            
                            sub_edit_slot = st.form_submit_button("Save Changes")
                            if sub_edit_slot:
                                try:
                                    database.update_timetable_slot(s['class_id'], ed_sub, ed_day, ed_start, ed_end, ed_inst)
                                    st.success("Timetable slot updated successfully.")
                                    st.rerun()
                                except Exception as e:
                                    st.error(f"Failed to update slot: {e}")
                                    
                    if st.button("🗑️ Delete Slot", key=f"del_slot_{s['class_id']}", use_container_width=True):
                        try:
                            database.delete_timetable_slot(s['class_id'])
                            st.success("Schedule slot deleted successfully.")
                            st.rerun()
                        except Exception as e:
                            st.error(f"Failed to delete: {e}")

# VIEW 4: ATTENDANCE LOGS (Complete logs view, filtering, export downloads)
elif page == "Attendance Logs":
    st.markdown('<div class="header-style">Attendance Logs</div>', unsafe_allow_html=True)
    st.markdown('<div class="subheader-style">Query, filter, inspect, and export database attendance logs.</div>', unsafe_allow_html=True)
    
    # Fetch logs
    all_logs = database.get_attendance_logs()
    
    if not all_logs:
        st.info("No recorded attendance logs found in database.")
    else:
        df = pd.DataFrame(all_logs)
        df['student_name'] = df['first_name'] + ' ' + df['last_name']
        
        # Filters Row UI
        col_f1, col_f2, col_f3, col_f4 = st.columns(4)
        
        with col_f1:
            subject_options = ["All Subjects"] + list(df['subject_name'].unique())
            sel_subject = st.selectbox("Filter Subject", subject_options)
            
        with col_f2:
            status_options = ["All Statuses", "Present", "Late", "Absent", "On Duty"]
            sel_status = st.selectbox("Filter Status", status_options)
            
        with col_f3:
            df['date_only'] = df['timestamp'].apply(lambda x: x.split()[0] if x else '')
            date_options = ["All Dates"] + sorted(list(df['date_only'].unique()), reverse=True)
            sel_date = st.selectbox("Filter Date", date_options)
            
        with col_f4:
            search_name = st.text_input("Search Name/Roll Number", placeholder="Search roster query...")
            
        # Run Filters
        filtered_df = df.copy()
        if sel_subject != "All Subjects":
            filtered_df = filtered_df[filtered_df['subject_name'] == sel_subject]
        if sel_status != "All Statuses":
            filtered_df = filtered_df[filtered_df['status'] == sel_status]
        if sel_date != "All Dates":
            filtered_df = filtered_df[filtered_df['date_only'] == sel_date]
        if search_name:
            search_name_lower = search_name.lower()
            filtered_df = filtered_df[
                filtered_df['student_name'].str.lower().str.contains(search_name_lower) |
                filtered_df['roll_number'].str.lower().str.contains(search_name_lower)
            ]
            
        st.markdown("---")
        st.write(f"Total Matches Found: **{len(filtered_df)}**")
        
        if filtered_df.empty:
            st.warning("No recorded logs matched filter queries.")
        else:
            display_df = filtered_df[[
                'log_id', 'timestamp', 'student_name', 'roll_number', 'department', 
                'subject_name', 'status', 'marked_by', 'instructor_name'
            ]].rename(columns={
                'log_id': 'Log ID',
                'timestamp': 'Timestamp',
                'student_name': 'Student Name',
                'roll_number': 'Roll Number',
                'department': 'Department',
                'subject_name': 'Subject/Class',
                'status': 'Status',
                'marked_by': 'Marked By',
                'instructor_name': 'Instructor'
            })
            
            st.info("💡 Double-click the 'Status' cell of any record below to manually edit it. Changes save instantly.")
            
            edited_data = st.data_editor(
                display_df,
                column_config={
                    "Log ID": None,
                    "Status": st.column_config.SelectboxColumn(
                        "Status",
                        options=["Present", "Late", "Absent", "On Duty"],
                        required=True,
                    )
                },
                disabled=["Timestamp", "Student Name", "Roll Number", "Department", "Subject/Class", "Marked By", "Instructor"],
                use_container_width=True,
                hide_index=True,
                key="logs_editor"
            )
            
            # Write changes back to database
            if "logs_editor" in st.session_state and st.session_state.logs_editor and "edited_rows" in st.session_state.logs_editor:
                edited_rows = st.session_state.logs_editor["edited_rows"]
                if edited_rows:
                    need_rerun = False
                    for index, changes in edited_rows.items():
                        if "Status" in changes:
                            new_status = changes["Status"]
                            log_id = int(display_df.iloc[index]["Log ID"])
                            current_db_status = display_df.iloc[index]["Status"]
                            if new_status != current_db_status:
                                database.update_attendance_status(log_id, new_status, "Admin_Manual")
                                st.toast(f"Status updated to {new_status}!", icon="📝")
                                need_rerun = True
                    if need_rerun:
                        st.rerun()
            
            # Export CSV Download
            csv = display_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Export Logs to CSV Document",
                data=csv,
                file_name=f"attendance_logs_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime='text/csv',
                use_container_width=True
            )
