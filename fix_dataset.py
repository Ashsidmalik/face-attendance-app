import cv2
import os

DATASET_DIR = r"D:\Face_Attendance_System\dataset"


for reg_no in os.listdir(DATASET_DIR):
    student_folder = os.path.join(DATASET_DIR, reg_no)
    print("Checking folder:", student_folder)
    if os.path.isdir(student_folder):
        for img_name in os.listdir(student_folder):
            print("Found image:", img_name)
            img_path = os.path.join(student_folder, img_name)
            try:
                # Read image in unchanged mode
                img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
                if img is None:
                    print(f"⚠️ Could not read {img_path}, skipping...")
                    continue

                # Ensure 8-bit
                if img.dtype != 'uint8':
                    img = (img / img.max() * 255).astype('uint8')

                # Convert to RGB if grayscale or RGBA
                if len(img.shape) == 2:
                    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
                elif img.shape[2] == 4:
                    img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
                else:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

                # Overwrite with standard 8-bit RGB
                cv2.imwrite(img_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

            except Exception as e:
                print(f"⚠️ Error fixing {img_path}: {e}")

print("✅ All dataset images fixed to 8-bit RGB.")
