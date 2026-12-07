"""
Training script for ESP32 Cats vs Dogs Classifier (MobileNetV2 FLOAT32).
Recommended environment: Google Colab with T4 GPU runtime.
"""

import subprocess
import sys

# Ensure importlib_resources is installed for tensorflow_datasets on Python 3.13+
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "importlib_resources"])

import tensorflow as tf
import tensorflow_datasets as tfds

IMG_SIZE = 64

# 1. Load the official Cats vs Dogs dataset
(ds_train, ds_val), _ = tfds.load(
    'cats_vs_dogs',
    split=['train[:85%]', 'train[85%:]'],
    as_supervised=True,
    with_info=True
)

def preprocess(image, label):
    image = tf.image.resize(image, (IMG_SIZE, IMG_SIZE))
    image = (tf.cast(image, tf.float32) / 127.5) - 1.0  # Normalize to [-1.0, +1.0]
    return image, label

ds_train = ds_train.map(preprocess).shuffle(1000).batch(64).prefetch(tf.data.AUTOTUNE)
ds_val = ds_val.map(preprocess).batch(64).prefetch(tf.data.AUTOTUNE)

# 2. Build MobileNetV2 Transfer Learning model (alpha=0.35 for embedded footprint)
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    alpha=0.35,
    include_top=False,
    weights='imagenet'
)
base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(2, activation='softmax')  # 0 = Cat, 1 = Dog
])

early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=3,
    restore_best_weights=True
)

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.fit(ds_train, epochs=15, validation_data=ds_val, callbacks=[early_stop])

# 3. Convert to pure FLOAT32 TensorFlow Lite model
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

# 4. Export as C++ header file for PlatformIO
output_header = "cats_dogs_model.h"
with open(output_header, "w") as f:
    f.write("#pragma once\n\n")
    f.write(f"const unsigned int cats_dogs_model_len = {len(tflite_model)};\n")
    f.write("alignas(8) const unsigned char cats_dogs_model[] = {\n")
    for i, byte in enumerate(tflite_model):
        f.write(f"0x{byte:02x}, ")
        if (i + 1) % 16 == 0:
            f.write("\n")
    f.write("\n};\n")

print(f"Done! Binary model size: {len(tflite_model) / 1024:.1f} KB. Saved to '{output_header}'.")
