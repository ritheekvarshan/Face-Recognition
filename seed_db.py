import datetime
from database import get_db_connection, init_db, register_student, add_timetable_slot, log_attendance
import numpy as np

def seed_data():
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Clean existing data first
    cursor.execute("DELETE FROM AttendanceLogs")
    cursor.execute("DELETE FROM Timetable")
    cursor.execute("DELETE FROM Students")
    conn.commit()
    conn.close()
    
    print("Existing data cleared.")
    
    # 1. Seed Students with new attributes (Address, Mobile, Parent Mobile, Department, Status)
    np.random.seed(42)
    
    # Dummy 1: Active CS student
    emb1 = np.random.randn(128).astype(np.float32)
    emb1 /= np.linalg.norm(emb1)
    student1_id = register_student(
        "John", "Doe", "CS202601", emb1,
        address="123 Science Dr, Tech Campus, NY 10001",
        mobile_number="+1-555-0101",
        parent_mobile="+1-555-0102",
        department="Computer Science",
        status="Active"
    )
    
    # Dummy 2: Active Electrical Engineering student
    emb2 = np.random.randn(128).astype(np.float32)
    emb2 /= np.linalg.norm(emb2)
    student2_id = register_student(
        "Jane", "Smith", "CS202602", emb2,
        address="456 Academic Way, Dorm A, NY 10002",
        mobile_number="+1-555-0201",
        parent_mobile="+1-555-0202",
        department="Electrical Engineering",
        status="Active"
    )
    
    # Dummy 3: Suspended Physics student (To test scanner restriction)
    emb3 = np.random.randn(128).astype(np.float32)
    emb3 /= np.linalg.norm(emb3)
    student3_id = register_student(
        "Bob", "Johnson", "CS202603", emb3,
        address="789 Library Ln, Apts 4B, NY 10003",
        mobile_number="+1-555-0301",
        parent_mobile="+1-555-0302",
        department="Physics",
        status="Suspended"
    )
    
    print("Students seeded.")
    
    # 2. Seed Timetable
    slot1 = add_timetable_slot("AI & Deep Learning", "Saturday", "09:00", "17:00", "Dr. Antigravity")
    slot2 = add_timetable_slot("Mathematics", "Monday", "09:00", "10:30", "Dr. Smith")
    slot3 = add_timetable_slot("Physics", "Tuesday", "11:00", "12:30", "Dr. Jones")
    slot4 = add_timetable_slot("Chemistry", "Wednesday", "13:00", "14:30", "Prof. Davis")
    slot5 = add_timetable_slot("Computer Science", "Friday", "14:00", "15:30", "Prof. Wilson")
    slot6 = add_timetable_slot("Biology", "Thursday", "10:00", "11:30", "Dr. Taylor")
    
    print("Timetable seeded.")
    
    # 3. Seed Attendance Logs
    last_friday = datetime.datetime.now() - datetime.timedelta(days=1)
    last_friday_str = last_friday.strftime("%Y-%m-%d") + " 14:15:00"
    log_attendance(student1_id, slot5, "Present", "AI_System", last_friday_str)
    
    last_wednesday = datetime.datetime.now() - datetime.timedelta(days=3)
    last_wednesday_str = last_wednesday.strftime("%Y-%m-%d") + " 13:40:00"
    log_attendance(student2_id, slot4, "Late", "Admin_Manual", last_wednesday_str)
    
    last_tuesday = datetime.datetime.now() - datetime.timedelta(days=4)
    last_tuesday_str = last_tuesday.strftime("%Y-%m-%d") + " 11:00:00"
    log_attendance(student3_id, slot3, "Absent", "Admin_Manual", last_tuesday_str)
    
    print("Attendance logs seeded.")
    print("Database seeding completed.")

if __name__ == '__main__':
    init_db()
    seed_data()
