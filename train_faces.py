import os
import cv2
import database
from recognition import FaceRecognizerEngine

def batch_train_faces():
    print("====================================================")
    print("         STARTING FACE EMBEDDING EXTRACTION         ")
    print("====================================================")
    
    # Initialize database schema and load face recognizer models
    database.init_db()
    engine = FaceRecognizerEngine()
    
    profiles_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static', 'uploads', 'profiles')
    if not os.path.exists(profiles_dir):
        print(f"Profiles directory does not exist: {profiles_dir}")
        return
        
    image_files = [f for f in os.listdir(profiles_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    if not image_files:
        print("No profile images found to process.")
        return
        
    print(f"Found {len(image_files)} image file(s) in profiles directory.")
    
    conn = database.get_db_connection()
    cursor = conn.cursor()
    
    success_count = 0
    fail_count = 0
    
    for filename in image_files:
        # Get roll number from filename (e.g. '24C001.jpg' -> '24C001')
        roll_number, _ = os.path.splitext(filename)
        img_path = os.path.join(profiles_dir, filename)
        
        print(f"\nProcessing photo for roll number: {roll_number}...")
        
        # Check if student exists in database
        cursor.execute("SELECT student_id, first_name, last_name FROM Students WHERE roll_number = ?", (roll_number,))
        student = cursor.fetchone()
        
        if not student:
            print(f"[WARN] Student with roll number '{roll_number}' not found in database. Skipping embedding extraction.")
            fail_count += 1
            continue
            
        student_id = student['student_id']
        student_name = f"{student['first_name']} {student['last_name']}"
        
        # Read photo
        img = cv2.imread(img_path)
        if img is None:
            print(f"[FAIL] Failed to read image file: {img_path}")
            fail_count += 1
            continue
            
        try:
            # Extract 128-d face fingerprint
            embedding = engine.get_embedding_from_image(img)
            if embedding is None:
                print(f"[FAIL] No face detected in image for {student_name} ({roll_number}). Please use a clearer photo.")
                fail_count += 1
                continue
                
            # Serialize and save embedding to database
            embedding_bytes = database.serialize_embedding(embedding)
            cursor.execute("UPDATE Students SET face_embeddings = ?, profile_image = ? WHERE student_id = ?", 
                           (embedding_bytes, filename, student_id))
            conn.commit()
            print(f"[OK] Successfully extracted and saved biometric signature for {student_name} ({roll_number}).")
            success_count += 1
        except Exception as e:
            print(f"[FAIL] Error processing face data for {student_name}: {e}")
            fail_count += 1
            
    conn.close()
    print("\n====================================================")
    print(f"Biometric Processing Completed: {success_count} succeeded, {fail_count} failed.")
    print("====================================================")

if __name__ == '__main__':
    batch_train_faces()
