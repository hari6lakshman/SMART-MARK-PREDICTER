import os
import pickle
import cv2
import numpy as np

models = ["predictor.pkl", "scaler.pkl", "q_table.pkl", "cluster_model.pkl", "face_model.yml"]
if any(not os.path.exists(m) for m in models):
    print("Please run register_face.py and train.py first to compile backend files.")
    exit()

with open("predictor.pkl", "rb") as f: predictor = pickle.load(f)
with open("scaler.pkl", "rb") as f: scaler = pickle.load(f)
with open("q_table.pkl", "rb") as f: q_table = pickle.load(f)
with open("cluster_model.pkl", "rb") as f: cluster_model = pickle.load(f)

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
face_recognizer = cv2.face.LBPHFaceRecognizer_create()
face_recognizer.read("face_model.yml")

print("\n================================================================")
print("Opening Camera for Facial Authentication...")
print("Look closely at the lens. Press 'q' to exit manually.")
print("================================================================\n")

video_capture = cv2.VideoCapture(0)
authenticated_student_id = None

# Balanced threshold sweet spot
CONFIDENCE_THRESHOLD = 58

while True:
    ret, frame = video_capture.read()
    if not ret:
        break
        
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    detected_faces = face_cascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5)
    
    for (x, y, w, h) in detected_faces:
        face_roi = gray_frame[y:y+h, x:x+w]
        
        # Standardize matching frame contrast
        face_roi = cv2.equalizeHist(face_roi)
        
        label_id, confidence = face_recognizer.predict(face_roi)
        
        if label_id == 1 and confidence < CONFIDENCE_THRESHOLD:
            authenticated_student_id = "Hari"
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"Hari Verified ({int(confidence)})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 0, 255), 2)
            cv2.putText(frame, f"Unknown ({int(confidence)})", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
    cv2.imshow("Student Verification Portal", frame)
    
    if authenticated_student_id or cv2.waitKey(1) & 0xFF == ord('q'):
        break

video_capture.release()
cv2.destroyAllWindows()

if not authenticated_student_id:
    print("Authentication incomplete.")
    exit()

DB_FILE = "student_db.pickle"
student_db = pickle.load(open(DB_FILE, "rb")) if os.path.exists(DB_FILE) else {"name": "Hari", "logs": []}
current_day = len(student_db["logs"]) + 1

print("\n================================================================")
print("Facial Recognition Authentication Successful")
print(f"Student Name: {student_db['name']}")
print(f"Current Logged Day: Day {current_day}")
print("================================================================\n\n")
print("Options:")
print("1: Log Today's Study Hours and Test Marks")
print("2: Calculate Metrics and Predict Final Marks")
choice = input("Select an option (1 or 2): ").strip()

if choice == "1":
    try:
        hours = float(input("Enter study hours completed at home today: "))
        hours = max(0.0, min(6.0, hours))
        marks = float(input("Enter daily test score (0-100): "))
        marks = max(0.0, min(100.0, marks))
        
        student_db["logs"].append({"hours": hours, "marks": marks})
        with open(DB_FILE, "wb") as f: pickle.dump(student_db, f)
        print(f"Data saved successfully for Day {current_day}.")
    except ValueError:
        print("Invalid data format entered.")

elif choice == "2":
    if len(student_db["logs"]) == 0:
        print("No historical entries available yet. Please log data first.")
        exit()
        
    avg_hours = np.mean([log["hours"] for log in student_db["logs"]])
    avg_marks = np.mean([log["marks"] for log in student_db["logs"]])
    input_vector = np.array([[avg_hours, avg_marks]])
    
    cluster_id = cluster_model.predict(input_vector)[0]
    centers = cluster_model.cluster_centers_
    sorted_clusters = np.argsort(centers[:, 1])
    
    if cluster_id == sorted_clusters[2]:
        persona = "High Efficiency Learner (Excellent marks achieved independently)"
    elif cluster_id == sorted_clusters[0]:
        persona = "Vulnerable Learning Track (Needs extra foundational attention)"
    else:
        persona = "Balanced / Consistent Progress Profile"
        
    scaled_features = scaler.transform(input_vector)
    predicted_final_grade = np.clip(predictor.predict(scaled_features)[0], 0.0, 100.0)
    
    h_idx = int(min(6, max(0, avg_hours)))
    m_idx = int(min(10, max(0, avg_marks // 10)))
    best_action = np.argmax(q_table[h_idx, m_idx])
    
    suggestions = {
        0: "Rest and consolidate. Additional study time tonight risks burnout.",
        1: "Stable routine. Keep maintaining your current tracking pattern.",
        2: "Minor expansion. Increasing study time slightly optimizes final outcomes."
    }
    
    print("================================================================\n")
    print(f"Performance of {student_db['name']}")
    print(f"Learner Classification: {persona}")
    print(f"Average Daily Study Duration: {avg_hours:.1f} Hours/Day")
    print(f"Average Daily Test Performance: {avg_marks:.1f}%")
    print(f"Predicted Final Exam Mark: {predicted_final_grade:.2f}%")
    print(f"Strategic Action Suggestion: {suggestions[best_action]}")
    print("================================================================\n")