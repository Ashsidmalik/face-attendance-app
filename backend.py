from flask import Flask, request, jsonify
import cv2
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from datetime import datetime
from pymongo import MongoClient
import base64
import io

app = Flask(__name__)

# Load model & labels
MODEL_FILE = "face_model.h5"
CLASS_LABELS_FILE = "class_labels.pkl"
CONFIDENCE_THRESHOLD = 0.80

model = load_model(MODEL_FILE)
with open(CLASS_LABELS_FILE, "rb") as f:
    class_labels = pickle.load(f)

# MongoDB
conn_str = "mongodb+srv://attendance_user:Password123@cluster0.uvadz.mongodb.net/"
client = MongoClient(conn_str)
db = client['attendancedb']
collection = db['records']

# Face classifier
face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

@app.route("/recognize", methods=["POST"])
def recognize():
    data = request.json
    img_data = data["image"]  # image sent as base64 string
    img_bytes = base64.b64decode(img_data)
    nparr = np.frombuffer(img_bytes, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_classifier.detectMultiScale(gray, 1.3, 5)

    today_str = datetime.now().strftime("%Y-%m-%d")
    results = []

    for (x, y, w, h) in faces:
        face = cv2.resize(gray[y:y+h, x:x+w], (100, 100))/255.0
        face_input = np.expand_dims(face, axis=(0, -1))

        preds = model.predict(face_input, verbose=0)
        label_index = np.argmax(preds)
        confidence = np.max(preds)
        name = class_labels[label_index] if confidence > CONFIDENCE_THRESHOLD else "Unknown"

        if name != "Unknown":
            exists = collection.find_one({"RegNo": name, "Date": today_str})
            if not exists:
                collection.insert_one({
                    "RegNo": name,
                    "Date": today_str,
                    "Time": datetime.now().strftime("%H:%M:%S")
                })

        results.append({"name": name, "confidence": float(confidence)})

    return jsonify({"results": results})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
