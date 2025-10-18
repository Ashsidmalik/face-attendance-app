import cv2
import os
import shutil
import numpy as np
import pandas as pd
import re
import pickle
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.preprocessing.image import img_to_array, ImageDataGenerator
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical

# ---------- CONSTANTS ----------
DATASET_PATH = "dataset/train"
STUDENTS_FILE = "students.csv"
CLASS_LABELS_FILE = "class_labels.pkl"
MODEL_FILE = "face_model.h5"

# ---------- STUDENT MANAGEMENT ----------

def load_students():
    if not os.path.exists(STUDENTS_FILE):
        df = pd.DataFrame(columns=["RegNo", "Name", "Section"])
        df.to_csv(STUDENTS_FILE, index=False)
    else:
        df = pd.read_csv(STUDENTS_FILE)
    return df

def save_students(df):
    df.to_csv(STUDENTS_FILE, index=False)

def get_valid_reg_no():
    pattern = r"^(FA|SP)\d{2}-[A-Z]{2,4}-\d{1,3}$"
    while True:
        reg_no = input("Enter registration number (e.g., FA23-BCS-135): ").strip().upper()
        if re.match(pattern, reg_no):
            return reg_no
        print("❌ Invalid format! Must be like FA23-BCS-135 or SP24-MBA-22.")

def add_student():
    df = load_students()
    reg_no = get_valid_reg_no()

    if reg_no in df["RegNo"].values:
        print(f"⚠️ Student with RegNo {reg_no} already exists!")
        return

    name = input("Enter full name: ").strip().title()
    section = input("Enter section (e.g., A, B, C): ").strip().upper()

    df = pd.concat([df, pd.DataFrame([[reg_no, name, section]], columns=["RegNo", "Name", "Section"])], ignore_index=True)
    save_students(df)
    print(f"✅ Student {name} ({reg_no}) added!")
    capture_faces(reg_no, name)

def update_student():
    df = load_students()
    print(df)
    reg_no = get_valid_reg_no()
    if reg_no not in df["RegNo"].values:
        print("❌ Student not found!")
        return

    new_name = input("Enter new full name (leave blank to skip): ").strip().title()
    new_section = input("Enter new section (leave blank to skip): ").strip().upper()

    if new_name:
        df.loc[df["RegNo"] == reg_no, "Name"] = new_name
    if new_section:
        df.loc[df["RegNo"] == reg_no, "Section"] = new_section

    save_students(df)
    print(f"✅ Student {reg_no} updated!")

def delete_student():
    df = load_students()
    print(df)
    reg_no = get_valid_reg_no()
    if reg_no not in df["RegNo"].values:
        print("❌ Student not found!")
        return

    df = df[df["RegNo"] != reg_no]
    save_students(df)

    folder_path = os.path.join(DATASET_PATH, reg_no)
    if os.path.exists(folder_path):
        shutil.rmtree(folder_path)
    print(f"✅ Student {reg_no} deleted!")

def view_students():
    df = load_students()
    if df.empty:
        print("📭 No students found.")
    else:
        print("\n📋 Registered Students:")
        print(df.to_string(index=False))

# ---------- FACE CAPTURE ----------

def capture_faces(reg_no, name):
    person_path = os.path.join(DATASET_PATH, reg_no)
    os.makedirs(person_path, exist_ok=True)

    face_classifier = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    cap = cv2.VideoCapture(0)
    count = 0

    print(f"📸 Capturing faces for {name} ({reg_no})... Press 'q' to quit early.")
    print("💡 Tip: Capture multiple angles, different lighting, and expressions for better recognition.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_classifier.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            count += 1
            face = cv2.resize(gray[y:y+h, x:x+w], (100, 100))
            file_path = os.path.join(person_path, f"{count}.jpg")
            cv2.imwrite(file_path, face)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f'Count: {count}', (50, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        cv2.imshow("Face Capture", frame)
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            print("🛑 Quit requested by user.")
            break
        elif count >= 100:
            print("✅ Collected 100 images, stopping capture.")
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Captured {count} images for {name} ({reg_no})")

# ---------- TRAIN MODEL ----------

def train_model():
    images = []
    labels = []

    for person in os.listdir(DATASET_PATH):
        person_dir = os.path.join(DATASET_PATH, person)
        if not os.path.isdir(person_dir):
            continue
        for img_file in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_file)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            img = img_to_array(img)/255.0
            images.append(img)
            labels.append(person)

    if not images:
        print("❌ No images found! Capture faces first.")
        return

    X = np.array(images).reshape(-1, 100, 100, 1)
    le = LabelEncoder()
    y = le.fit_transform(labels)
    y = to_categorical(y)

    # Save class labels
    with open(CLASS_LABELS_FILE, "wb") as f:
        pickle.dump(list(le.classes_), f)
    print(f"✅ Class labels saved to {CLASS_LABELS_FILE}")

    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(100, 100, 1)),
        MaxPooling2D(2, 2),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(2, 2),
        Flatten(),
        Dense(128, activation='relu'),
        Dense(len(le.classes_), activation='softmax')
    ])
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    print("📈 Training model with data augmentation...")

    # --- Data augmentation ---
    datagen = ImageDataGenerator(
        rotation_range=15,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True
    )

    model.fit(datagen.flow(X, y, batch_size=8), epochs=30, verbose=1)
    model.save(MODEL_FILE)
    print(f"✅ Model trained and saved as {MODEL_FILE}")
    print("Classes:", list(le.classes_))

# ---------- MAIN MENU ----------

def main_menu():
    while True:
        print("\n===== STUDENT MANAGEMENT MENU =====")
        print("1. Add new student")
        print("2. Update student details")
        print("3. Recapture student images")
        print("4. Delete student")
        print("5. View all students")
        print("6. Train model")
        print("7. Exit")

        choice = input("Enter choice: ").strip()
        if choice == '1':
            add_student()
        elif choice == '2':
            update_student()
        elif choice == '3':
            reg_no = get_valid_reg_no()
            df = load_students()
            if reg_no in df["RegNo"].values:
                name = df.loc[df["RegNo"] == reg_no, "Name"].values[0]
                capture_faces(reg_no, name)
            else:
                print("❌ Student not found!")
        elif choice == '4':
            delete_student()
        elif choice == '5':
            view_students()
        elif choice == '6':
            train_model()
        elif choice == '7':
            break
        else:
            print("❌ Invalid choice!")

if __name__ == "__main__":
    main_menu()
