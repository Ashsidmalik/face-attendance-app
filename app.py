import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array
from datetime import datetime
from pymongo import MongoClient

# ---------- CONSTANTS ----------
MODEL_PATH = "face_model.h5"
LABELS_PATH = "class_labels.pkl"
CONFIDENCE_THRESHOLD = 0.6
FRAME_SCALE = 1.3
MIN_NEIGHBORS = 5

# ---------- LOAD MODEL ----------
print("🔄 Loading model...")
model = load_model(MODEL_PATH)
with open(LABELS_PATH, 'rb') as f:
    class_labels = pickle.load(f)
print("Classes detected:", class_labels)

# ---------- MONGODB SETUP ----------
conn_str = "mongodb+srv://attendance_user:Password123@cluster0.uvadz.mongodb.net/"
client = MongoClient(conn_str)
db = client['attendancedb']
collection = db['records']

# Track attendance already marked today
today_str = datetime.now().strftime("%Y-%m-%d")
marked_today = {rec["RegNo"] for rec in collection.find({"Date": today_str})}

# ---------- START WEBCAM ----------
cap = cv2.VideoCapture(0)
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
print("📸 Webcam started. Press 'q' or ESC to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, FRAME_SCALE, MIN_NEIGHBORS)

    for (x, y, w, h) in faces:
        face = cv2.resize(gray[y:y+h, x:x+w], (100,100))/255.0
        face = img_to_array(face)
        face = np.expand_dims(face, axis=0)

        preds = model.predict(face, verbose=0)[0]
        label_index = np.argmax(preds)
        confidence = preds[label_index]

        reg_no = class_labels[label_index] if confidence > CONFIDENCE_THRESHOLD else "Unknown"
        color = (0,255,0) if reg_no != "Unknown" else (0,0,255)

        cv2.rectangle(frame, (x,y), (x+w, y+h), color, 2)
        cv2.putText(frame, f"{reg_no} ({confidence*100:.1f}%)", (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        if reg_no != "Unknown" and reg_no not in marked_today:
            record = {
                "RegNo": reg_no,
                "Date": today_str,
                "Time": datetime.now().strftime("%H:%M:%S")
            }
            collection.insert_one(record)
            marked_today.add(reg_no)
            print(f"✅ Attendance marked for {reg_no} at {record['Time']}")

    cv2.imshow("Attendance System", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q') or key == 27:  # ESC to quit
        break

cap.release()
cv2.destroyAllWindows()
print("✅ Attendance saved successfully to MongoDB!")
