import tensorflow as tf
import numpy as np
import cv2
import os
import pickle

# ---------- PATHS ----------
TFLITE_MODEL_PATH = "face_model.tflite"
CLASS_LABELS_PATH = "class_labels.pkl"
DATASET_PATH = "dataset/train"  # Your folder with student images

# ---------- LOAD TFLITE MODEL ----------
interpreter = tf.lite.Interpreter(model_path=TFLITE_MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("✅ TFLite model loaded")
print("Input shape:", input_details[0]['shape'])
print("Output shape:", output_details[0]['shape'])

# ---------- LOAD CLASS LABELS ----------
with open(CLASS_LABELS_PATH, 'rb') as f:
    class_labels = pickle.load(f)
print("Classes detected:", class_labels)

# ---------- TESTING ----------
total = 0
correct = 0

for student in os.listdir(DATASET_PATH):
    student_dir = os.path.join(DATASET_PATH, student)
    if not os.path.isdir(student_dir):
        continue
    
    for img_file in os.listdir(student_dir):
        img_path = os.path.join(student_dir, img_file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        
        img = cv2.resize(img, (100, 100))
        img = img.astype("float32") / 255.0
        img = np.expand_dims(img, axis=(0, -1))  # shape -> (1,100,100,1)
        
        # Run inference
        interpreter.set_tensor(input_details[0]['index'], img)
        interpreter.invoke()
        output_data = interpreter.get_tensor(output_details[0]['index'])
        predicted_index = np.argmax(output_data)
        predicted_name = class_labels[predicted_index]
        
        total += 1
        if predicted_name == student:
            correct += 1
        
        print(f"Image: {img_file}, True: {student}, Predicted: {predicted_name}")

# ---------- PRINT ACCURACY ----------
accuracy = (correct / total) * 100 if total > 0 else 0
print(f"\n✅ Tested {total} images. Accuracy: {accuracy:.2f}%")

