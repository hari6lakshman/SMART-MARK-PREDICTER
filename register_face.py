import os
import cv2
import numpy as np

dataset_dir = "data_set"
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
recognizer = cv2.face.LBPHFaceRecognizer_create()

faces = []
labels = []
student_id = 1

print("Processing dataset images...")

if not os.path.exists(dataset_dir):
    print(f"Error: Folder '{dataset_dir}' not found. Please create it and add your images.")
    exit()

for filename in os.listdir(dataset_dir):
    if filename.endswith((".jpeg", ".jpg", ".png")):
        img_path = os.path.join(dataset_dir, filename)
        gray_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        
        if gray_img is None:
            continue
            
        detected_faces = face_cascade.detectMultiScale(gray_img, scaleFactor=1.1, minNeighbors=5)
        
        for (x, y, w, h) in detected_faces:
            face_roi = gray_img[y:y+h, x:x+w]
            
            # Critical normalization step
            face_roi = cv2.equalizeHist(face_roi)
            
            faces.append(face_roi)
            labels.append(student_id)

if len(faces) > 0:
    print("Training face recognition model...")
    recognizer.train(faces, np.array(labels))
    recognizer.save("face_model.yml")
    print("Model trained and saved successfully as 'face_model.yml'!")
else:
    print("No faces detected in the dataset folder. Please verify image content.")