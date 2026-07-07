import sqlite3
import numpy as np
import os

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'attendance.db')

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn

def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create Students table with new fields: department, status, and profile_image
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS Students (
            student_id INTEGER PRIMARY KEY AUTOINCREMENT,
            first_name TEXT NOT NULL,
            last_name TEXT NOT NULL,
            roll_number TEXT UNIQUE NOT NULL,
            face_embeddings BLOB,
            address TEXT,
            mobile_number TEXT,
            parent_mobile TEXT,
            department TEXT,
            status TEXT CHECK(status IN ('Active', 'Suspended')) DEFAULT 'Active',
            profile_image TEXT
        )
    """)
    
    # Create Timetable table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS Timetable (
            class_id INTEGER PRIMARY KEY AUTOINCREMENT,
            subject_name TEXT NOT NULL,
            day_of_week TEXT NOT NULL,
            start_time TEXT NOT NULL, -- HH:MM format
            end_time TEXT NOT NULL,   -- HH:MM format
            instructor_name TEXT NOT NULL
        )
    """)
    
    # Create AttendanceLogs table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS AttendanceLogs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_id INTEGER NOT NULL,
            class_id INTEGER NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            status TEXT CHECK(status IN ('Present', 'Absent', 'Late', 'On Duty')) NOT NULL,
            marked_by TEXT CHECK(marked_by IN ('AI_System', 'Admin_Manual')) NOT NULL,
            FOREIGN KEY (student_id) REFERENCES Students(student_id) ON DELETE CASCADE,
            FOREIGN KEY (class_id) REFERENCES Timetable(class_id) ON DELETE CASCADE
        )
    """)
    
    # Run migration if the old check constraint is present
    cursor.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='AttendanceLogs'")
    tbl_row = cursor.fetchone()
    if tbl_row:
        sql = tbl_row[0]
        if "'On Duty'" not in sql and '"On Duty"' not in sql:
            print("Migrating AttendanceLogs table to support 'On Duty' status check...")
            cursor.execute("PRAGMA foreign_keys=OFF")
            cursor.execute("ALTER TABLE AttendanceLogs RENAME TO AttendanceLogs_old")
            cursor.execute("""
                CREATE TABLE AttendanceLogs (
                    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id INTEGER NOT NULL,
                    class_id INTEGER NOT NULL,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
                    status TEXT CHECK(status IN ('Present', 'Absent', 'Late', 'On Duty')) NOT NULL,
                    marked_by TEXT CHECK(marked_by IN ('AI_System', 'Admin_Manual')) NOT NULL,
                    FOREIGN KEY (student_id) REFERENCES Students(student_id) ON DELETE CASCADE,
                    FOREIGN KEY (class_id) REFERENCES Timetable(class_id) ON DELETE CASCADE
                )
            """)
            cursor.execute("""
                INSERT INTO AttendanceLogs (log_id, student_id, class_id, timestamp, status, marked_by)
                SELECT log_id, student_id, class_id, timestamp, status, marked_by FROM AttendanceLogs_old
            """)
            cursor.execute("DROP TABLE AttendanceLogs_old")
            cursor.execute("PRAGMA foreign_keys=ON")
            print("Migration completed successfully.")
            
    conn.commit()
    conn.close()
    print("Database initialized successfully.")

def serialize_embedding(embedding: np.ndarray) -> bytes:
    """Serialize numpy embedding array to bytes."""
    if embedding is None:
        return None
    return embedding.astype(np.float32).tobytes()

def deserialize_embedding(blob: bytes) -> np.ndarray:
    """Deserialize bytes back to numpy embedding array."""
    if blob is None:
        return None
    return np.frombuffer(blob, dtype=np.float32)

# Students queries
def register_student(first_name, last_name, roll_number, embedding=None, address=None, mobile_number=None, parent_mobile=None, department=None, status='Active', profile_image=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    embedding_bytes = serialize_embedding(embedding) if embedding is not None else None
    try:
        cursor.execute("""
            INSERT INTO Students (first_name, last_name, roll_number, face_embeddings, address, mobile_number, parent_mobile, department, status, profile_image)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (first_name, last_name, roll_number, embedding_bytes, address, mobile_number, parent_mobile, department, status, profile_image))
        conn.commit()
        student_id = cursor.lastrowid
        return student_id
    except sqlite3.IntegrityError as e:
        print(f"Error registering student: {e}")
        return None
    finally:
        conn.close()

def update_student_details(student_id, first_name, last_name, roll_number, address, mobile_number, parent_mobile, department, status, profile_image=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        if profile_image is not None:
            cursor.execute("""
                UPDATE Students
                SET first_name = ?, last_name = ?, roll_number = ?, address = ?, mobile_number = ?, parent_mobile = ?, department = ?, status = ?, profile_image = ?
                WHERE student_id = ?
            """, (first_name, last_name, roll_number, address, mobile_number, parent_mobile, department, status, profile_image, student_id))
        else:
            cursor.execute("""
                UPDATE Students
                SET first_name = ?, last_name = ?, roll_number = ?, address = ?, mobile_number = ?, parent_mobile = ?, department = ?, status = ?
                WHERE student_id = ?
            """, (first_name, last_name, roll_number, address, mobile_number, parent_mobile, department, status, student_id))
        conn.commit()
        return True
    except sqlite3.IntegrityError as e:
        print(f"Error updating student: {e}")
        return False
    finally:
        conn.close()

def delete_student_embeddings(student_id):
    """Clear biometric access embedding for student, keeping basic details and photo intact."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE Students
        SET face_embeddings = NULL
        WHERE student_id = ?
    """, (student_id,))
    conn.commit()
    conn.close()

def get_all_students():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT student_id, first_name, last_name, roll_number, face_embeddings, address, mobile_number, parent_mobile, department, status, profile_image 
        FROM Students
    """)
    rows = cursor.fetchall()
    conn.close()
    
    students = []
    for row in rows:
        student = dict(row)
        if row['face_embeddings']:
            student['embedding'] = deserialize_embedding(row['face_embeddings'])
        else:
            student['embedding'] = None
        students.append(student)
    return students

def get_student_by_id(student_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT student_id, first_name, last_name, roll_number, face_embeddings, address, mobile_number, parent_mobile, department, status, profile_image 
        FROM Students 
        WHERE student_id = ?
    """, (student_id,))
    row = cursor.fetchone()
    conn.close()
    if row:
        student = dict(row)
        if row['face_embeddings']:
            student['embedding'] = deserialize_embedding(row['face_embeddings'])
        else:
            student['embedding'] = None
        return student
    return None

def delete_student(student_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM Students WHERE student_id = ?", (student_id,))
    conn.commit()
    conn.close()

# Timetable queries
def add_timetable_slot(subject_name, day_of_week, start_time, end_time, instructor_name):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO Timetable (subject_name, day_of_week, start_time, end_time, instructor_name)
        VALUES (?, ?, ?, ?, ?)
    """, (subject_name, day_of_week, start_time, end_time, instructor_name))
    conn.commit()
    class_id = cursor.lastrowid
    conn.close()
    return class_id

def update_timetable_slot(class_id, subject_name, day_of_week, start_time, end_time, instructor_name):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE Timetable
        SET subject_name = ?, day_of_week = ?, start_time = ?, end_time = ?, instructor_name = ?
        WHERE class_id = ?
    """, (subject_name, day_of_week, start_time, end_time, instructor_name, class_id))
    conn.commit()
    conn.close()

def delete_timetable_slot(class_id):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM Timetable WHERE class_id = ?", (class_id,))
    conn.commit()
    conn.close()

def get_timetable():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT class_id, subject_name, day_of_week, start_time, end_time, instructor_name FROM Timetable ORDER BY day_of_week, start_time")
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def get_active_class(day_of_week, current_time_str):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT class_id, subject_name, day_of_week, start_time, end_time, instructor_name
        FROM Timetable
        WHERE day_of_week = ? AND ? >= start_time AND ? <= end_time
    """, (day_of_week, current_time_str, current_time_str))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

# Attendance queries
def log_attendance(student_id, class_id, status, marked_by, timestamp=None):
    conn = get_db_connection()
    cursor = conn.cursor()
    if timestamp:
        cursor.execute("""
            INSERT INTO AttendanceLogs (student_id, class_id, status, marked_by, timestamp)
            VALUES (?, ?, ?, ?, ?)
        """, (student_id, class_id, status, marked_by, timestamp))
    else:
        cursor.execute("""
            INSERT INTO AttendanceLogs (student_id, class_id, status, marked_by)
            VALUES (?, ?, ?, ?)
        """, (student_id, class_id, status, marked_by))
    conn.commit()
    log_id = cursor.lastrowid
    conn.close()
    return log_id

def update_attendance_status(log_id, status, marked_by):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE AttendanceLogs
        SET status = ?, marked_by = ?
        WHERE log_id = ?
    """, (status, marked_by, log_id))
    conn.commit()
    conn.close()

def check_duplicate_attendance(student_id, class_id, date_str):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT log_id FROM AttendanceLogs
        WHERE student_id = ? AND class_id = ? AND date(timestamp) = date(?)
    """, (student_id, class_id, date_str))
    row = cursor.fetchone()
    conn.close()
    return row is not None

def get_attendance_logs():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT l.log_id, l.student_id, l.class_id, l.timestamp, l.status, l.marked_by,
               s.first_name, s.last_name, s.roll_number, s.profile_image, s.department,
               t.subject_name, t.start_time, t.end_time, t.instructor_name
        FROM AttendanceLogs l
        JOIN Students s ON l.student_id = s.student_id
        JOIN Timetable t ON l.class_id = t.class_id
        ORDER BY l.timestamp DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [dict(row) for row in rows]

def sync_class_attendance_logs(class_id, date_str):
    """
    Ensure all currently 'Active' students have a record for this class on this date.
    If a student is missing a record (e.g. newly registered), create an 'Absent' log.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Get all active student IDs
    cursor.execute("SELECT student_id FROM Students WHERE status = 'Active'")
    active_students = [row['student_id'] for row in cursor.fetchall()]
    
    # Get student IDs who already have logs for this class on this date
    cursor.execute("""
        SELECT student_id FROM AttendanceLogs 
        WHERE class_id = ? AND date(timestamp) = date(?)
    """, (class_id, date_str))
    logged_students = {row['student_id'] for row in cursor.fetchall()}
    
    # Find missing students and insert Absent records
    import datetime
    local_now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for student_id in active_students:
        if student_id not in logged_students:
            cursor.execute("""
                INSERT INTO AttendanceLogs (student_id, class_id, status, marked_by, timestamp)
                VALUES (?, ?, 'Absent', 'AI_System', ?)
            """, (student_id, class_id, local_now_str))
            
    conn.commit()
    conn.close()

def get_student_attendance_for_class(student_id, class_id, date_str):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT log_id, status FROM AttendanceLogs
        WHERE student_id = ? AND class_id = ? AND date(timestamp) = date(?)
    """, (student_id, class_id, date_str))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

if __name__ == '__main__':
    init_db()
