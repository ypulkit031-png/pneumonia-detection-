import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras import layers, models

# ----------------------------
# PARAMETERS
# ----------------------------
IMG_SIZE = 64
TRAIN_PATH = "chest_xray/train/NORMAL"

# ----------------------------
# LOAD DATA
# ----------------------------
def load_images(path, limit=None):
    images = []
    files = os.listdir(path)

    if limit:
        files = files[:limit]

    for file in files:
        img_path = os.path.join(path, file)
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img / 255.0
        images.append(img)

    images = np.array(images)
    images = np.reshape(images, (-1, IMG_SIZE, IMG_SIZE, 1))

    return images

print("Loading NORMAL training data...")
X_train = load_images(TRAIN_PATH, limit=1000)  # limit for faster training
np.random.shuffle(X_train)

print("Dataset shape:", X_train.shape)

# ----------------------------
# BUILD MODEL
# ----------------------------
def build_autoencoder():
    input_img = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 1))

    # Encoder (strong compression)
    x = layers.Conv2D(16, 3, activation='relu', padding='same')(input_img)
    x = layers.MaxPooling2D(2, padding='same')(x)

    x = layers.Conv2D(8, 3, activation='relu', padding='same')(x)
    x = layers.MaxPooling2D(2, padding='same')(x)

    x = layers.Conv2D(4, 3, activation='relu', padding='same')(x)
    encoded = layers.MaxPooling2D(2, padding='same')(x)

    # Decoder
    x = layers.Conv2D(4, 3, activation='relu', padding='same')(encoded)
    x = layers.UpSampling2D(2)(x)

    x = layers.Conv2D(8, 3, activation='relu', padding='same')(x)
    x = layers.UpSampling2D(2)(x)

    x = layers.Conv2D(16, 3, activation='relu', padding='same')(x)
    x = layers.UpSampling2D(2)(x)

    decoded = layers.Conv2D(1, 3, activation='sigmoid', padding='same')(x)

    model = models.Model(input_img, decoded)
    model.compile(optimizer='adam', loss='mse')

    return model
model = build_autoencoder()
model.summary()

# ----------------------------
# TRAIN
# ----------------------------
print("Training model...")
history = model.fit(
    X_train, X_train,
    epochs=20,
    batch_size=32,
    validation_split=0.1,
    shuffle=True
)

# ----------------------------
# SAVE MODEL
# ----------------------------
model.save("autoencoder_model.h5")
print("Model saved as autoencoder_model.h5")

# ----------------------------
# VISUAL CHECK
# ----------------------------
def show_results(model, data):
    preds = model.predict(data[:5])

    plt.figure(figsize=(10,4))
    for i in range(5):
        # Original
        plt.subplot(2,5,i+1)
        plt.imshow(data[i].reshape(IMG_SIZE, IMG_SIZE), cmap='gray')
        plt.title("Original")
        plt.axis('off')

        # Reconstructed
        plt.subplot(2,5,i+6)
        plt.imshow(preds[i].reshape(IMG_SIZE, IMG_SIZE), cmap='gray')
        plt.title("Reconstructed")
        plt.axis('off')

    plt.tight_layout()
    plt.show()

show_results(model, X_train)
# ----------------------------
# LOAD TEST DATA
# ----------------------------
NORMAL_TEST_PATH = "chest_xray/test/NORMAL"
PNEUMONIA_TEST_PATH = "chest_xray/test/PNEUMONIA"

X_test_normal = load_images(NORMAL_TEST_PATH, limit=100)
X_test_pneumonia = load_images(PNEUMONIA_TEST_PATH, limit=100)

# ----------------------------
# CALCULATE RECONSTRUCTION ERROR
# ----------------------------
def reconstruction_error(model, data):
    preds = model.predict(data)
    errors = np.mean((data - preds) ** 2, axis=(1,2,3))
    return errors

normal_errors = reconstruction_error(model, X_test_normal)
pneumonia_errors = reconstruction_error(model, X_test_pneumonia)

print("\nAverage Normal Error:", np.mean(normal_errors))
print("Average Pneumonia Error:", np.mean(pneumonia_errors))
