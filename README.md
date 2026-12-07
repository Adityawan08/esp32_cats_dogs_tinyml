# ESP32 Cats vs Dogs Image Classifier (TinyML + Web UI)

An offline, on-device **Cats vs Dogs image classifier** running on an **ESP32-WROVER** microcontroller using **TensorFlow Lite for Microcontrollers (`EloquentTinyML`)** and an interactive HTML5 Web Server.

## Features
- **100% Offline Edge Inference:** Runs locally on the ESP32 with zero cloud dependencies.
- **Standalone Wi-Fi Access Point:** Broadcasts its own Wi-Fi network (`ESP32-Pet-AI`) so any smartphone or laptop can connect directly.
- **Interactive Web Interface:** Supports uploading photos from the gallery or capturing directly via a smartphone camera.
- **Client-Side Preprocessing:** Automatically center-crops and downscales images to `64×64` RGB pixels in the browser, encoding them into Base64 for reliable transmission.
- **PSRAM Utilization:** Allocates the TFLite model object, Tensor Arena (`350 KB`), and image buffers into the **3 MB external PSRAM** to prevent internal DRAM overflow.

## Hardware & Software Stack
- **Microcontroller:** ESP32-WROVER (Dual-Core Xtensa LX6 @ 240 MHz, 4 MB Flash, 3 MB PSRAM)
- **Framework:** Arduino via PlatformIO
- **Model Architecture:** Transfer Learning with **MobileNetV2** (`alpha=0.35`, `64×64×3` RGB input, `FLOAT32`)
- **Partition Scheme:** `huge_app.csv` (3 MB APP partition)

## Project Structure
- `platformio.ini` — Board configuration, `huge_app.csv` partition table, `-DBOARD_HAS_PSRAM` flag, and library dependencies.
- `include/cats_dogs_model.h` — Trained TFLite MobileNetV2 model exported as a C++ byte array.
- `src/main.cpp` — Main firmware handling the Wi-Fi AP, Web Server, Base64 decoding, and TFLite inference.
- `scripts/train_model.py` — Python/Google Colab script used to train the MobileNetV2 model and export `cats_dogs_model.h`.

## Getting Started
1. Clone this repository and open it in **VS Code** with the **PlatformIO** extension installed.
2. Connect your **ESP32-WROVER** board via USB and click **PlatformIO: Upload**.
3. Connect your phone or computer to the Wi-Fi network:
   - **SSID:** `ESP32-Pet-AI`
   - **Password:** `12345678`
4. Open a web browser and navigate to **`http://192.168.4.1`**.
5. Select or take a photo of a cat or dog to view the predicted class, confidence score, and inference latency (`ms`).
