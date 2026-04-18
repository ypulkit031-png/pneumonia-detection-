import numpy as np
import cv2
from tensorflow.keras.models import load_model

# ----------------------------
# PARAMETERS
# ----------------------------
IMG_SIZE = 150
MODEL_PATH = "cnn_pneumonia_model.h5"

# ----------------------------
# LOAD MODEL
# ----------------------------
model = load_model(MODEL_PATH)
print("Model loaded!")

# ----------------------------
# LOAD IMAGE
# ----------------------------
def preprocess_image(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img / 255.0
    img = np.reshape(img, (1, IMG_SIZE, IMG_SIZE, 3))
    return img

# ----------------------------
# PREDICT
# ----------------------------
def predict_image(img_path):
    img = preprocess_image(img_path)
    prediction = model.predict(img)[0][0]

    print("\nPrediction Score:", prediction)

    print(f"Raw Score: {prediction:.6f}")

    confidence = prediction if prediction > 0.5 else 1 - prediction

    print(f"Raw Score: {prediction:.6f}")

    if prediction > 0.95:
        print(f"Prediction: PNEUMONIA ({prediction:.2f})")

    elif prediction < 0.3:
        print(f"Prediction: NORMAL ({1 - prediction:.2f})")
    else:
        print("Prediction: UNCERTAIN")

# ----------------------------
# CHANGE IMAGE PATH HERE
# ----------------------------
image_path = "chest_xray/val/PNEUMONIA/person1947_bacteria_4876.jpeg"

predict_image(image_path)
