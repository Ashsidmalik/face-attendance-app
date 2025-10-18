import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from datetime import datetime
from pymongo import MongoClient

# ---------- CONSTANTS ----------
MODEL_FILE = "face_model.h5"
CLASS_LABELS_FILE = "class_labels.pkl"
CONFIDENCE_THRESHOLD = 0.80

# ---------- LOAD MODEL AND LABELS ----------
print("[INFO] Loading model and labels...")
model = load_model(MODEL_FILE)
with open(CLASS_LABELS_FILE, "rb") as f:
    class_labels = pickle.load(f)
print("✅ Model and labels loaded successfully!")

# ---------- MONGODB SETUP ----------
conn_str = "mongodb+srv://attendance_user:Password123@cluster0.uvadz.mongodb.net/"
client = MongoClient(conn_str)
db = client['attendancedb']
collection = db['records']

# ---------- FACE RECOGNITION ----------
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cap = cv2.VideoCapture(0)
print("[INFO] Starting camera for recognition... Press 'q' to quit.")

# Track which students already marked today
today_str = datetime.now().strftime("%Y-%m-%d")
marked_today = {rec["RegNo"] for rec in collection.find({"Date": today_str})}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    for (x, y, w, h) in faces:
        face = cv2.resize(gray[y:y+h, x:x+w], (100, 100)) / 255.0
        face_input = np.expand_dims(face, axis=(0, -1))

        preds = model.predict(face_input, verbose=0)
        label_index = np.argmax(preds)
        confidence = np.max(preds)
        name = class_labels[label_index]

        if confidence > CONFIDENCE_THRESHOLD:
            if name not in marked_today:
                record = {
                    "RegNo": name,
                    "Date": today_str,
                    "Time": datetime.now().strftime("%H:%M:%S")
                }
                collection.insert_one(record)
                marked_today.add(name)
                print(f"✅ Attendance marked for {name} at {record['Time']}")
            color = (0, 255, 0)
            text = f"{name} ({confidence*100:.1f}%)"
        else:
            color = (0, 0, 255)
            text = "Unknown"

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Recognition Attendance", frame)
    if cv2.waitKey(10) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("📁 Attendance saved to MongoDB successfully!")
