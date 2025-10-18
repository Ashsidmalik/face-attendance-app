import tensorflow as tf

# Load your existing Keras model
model = tf.keras.models.load_model("face_model.h5")

# Create a TFLite converter
converter = tf.lite.TFLiteConverter.from_keras_model(model)

# Optional: Optimize for mobile (smaller & faster)
converter.optimizations = [tf.lite.Optimize.DEFAULT]

# Convert the model
tflite_model = converter.convert()

# Save the converted model
with open("face_model.tflite", "wb") as f:
    f.write(tflite_model)

print("✅ Model converted and saved as face_model.tflite")
