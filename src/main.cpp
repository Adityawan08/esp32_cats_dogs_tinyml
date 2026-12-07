#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include "mbedtls/base64.h"

// Include order is mandatory for EloquentTinyML v3
#include "cats_dogs_model.h"
#include <tflm_esp32.h>
#include <eloquent_tinyml.h>

#define IMG_W 64
#define IMG_H 64
#define NUM_INPUTS (IMG_W * IMG_H * 3) // 12,288 RGB values

#define TF_NUM_OPS 128
#define ARENA_SIZE 350000 // 350 KB Tensor Arena allocated in PSRAM

using ModelType = Eloquent::TF::Sequential<TF_NUM_OPS, ARENA_SIZE>;
ModelType *tf = nullptr;

WebServer server(80);
float *inputBuffer = nullptr;
uint8_t *rgbBuffer = nullptr;

const char HTML_PAGE[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>ESP32 Cats vs Dogs AI</title>
  <style>
    body { font-family: sans-serif; text-align: center; background: #121212; color: #fff; padding: 20px; margin: 0; }
    .card { max-width: 360px; margin: auto; background: #1e1e1e; padding: 20px; border-radius: 14px; box-shadow: 0 4px 12px rgba(0,0,0,0.5); }
    canvas { width: 220px; height: 220px; object-fit: cover; border-radius: 12px; border: 2px solid #00e676; margin: 15px 0; background: #000; }
    input[type="file"] { display: none; }
    .btn { display: inline-block; padding: 12px 20px; background: #00e676; color: #000; font-weight: bold; border-radius: 8px; cursor: pointer; font-size: 16px; border: none; }
    #result { font-size: 26px; font-weight: bold; color: #00e676; margin-top: 15px; }
    #conf { font-size: 15px; color: #bbb; margin-top: 5px; }
  </style>
</head>
<body>
  <div class="card">
    <h2>Cat or Dog?</h2>
    <p style="color:#aaa; font-size:14px;">Select an image from gallery or take a photo</p>
    
    <label class="btn">
      Choose / Take Photo
      <input type="file" id="fileInput" accept="image/*">
    </label><br>

    <canvas id="preview" width="64" height="64"></canvas>
    <div id="result">Waiting for photo...</div>
    <div id="conf"></div>
  </div>

  <script>
    const fileInput = document.getElementById('fileInput');
    const canvas = document.getElementById('preview');
    const ctx = canvas.getContext('2d');

    fileInput.addEventListener('change', (e) => {
      const file = e.target.files[0];
      if (!file) return;

      const reader = new FileReader();
      reader.onload = (event) => {
        const img = new Image();
        img.onload = () => {
          // Center-crop image to a 1:1 square before resizing to 64x64
          const minSide = Math.min(img.width, img.height);
          const sx = (img.width - minSide) / 2;
          const sy = (img.height - minSide) / 2;

          ctx.drawImage(img, sx, sy, minSide, minSide, 0, 0, 64, 64);
          sendImageToESP32();
        };
        img.src = event.target.result;
      };
      reader.readAsDataURL(file);
    });

    async function sendImageToESP32() {
      document.getElementById('result').innerText = "Analyzing...";
      document.getElementById('conf').innerText = "";

      const imgData = ctx.getImageData(0, 0, 64, 64).data;
      const rgbBytes = new Uint8Array(64 * 64 * 3);
      let j = 0;
      for (let i = 0; i < imgData.length; i += 4) {
        rgbBytes[j++] = imgData[i];     // R
        rgbBytes[j++] = imgData[i + 1]; // G
        rgbBytes[j++] = imgData[i + 2]; // B
      }

      // Encode to Base64 to prevent null-byte (0x00) truncation
      let binary = '';
      for (let i = 0; i < rgbBytes.byteLength; i++) {
        binary += String.fromCharCode(rgbBytes[i]);
      }
      const b64 = btoa(binary);

      const res = await fetch('/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'text/plain' },
        body: b64
      });

      const text = await res.text();
      const [label, prob, ms] = text.split(',');
      document.getElementById('result').innerText = label;
      document.getElementById('conf').innerText = `Confidence: ${prob}% (${ms} ms)`;
    }
  </script>
</body>
</html>
)rawliteral";

void handleRoot() {
  server.send(200, "text/html", HTML_PAGE);
}

void handlePredict() {
  if (!server.hasArg("plain")) {
    server.send(400, "text/plain", "Bad Request,0,0");
    return;
  }

  String b64 = server.arg("plain");
  size_t outLen = 0;

  // Decode Base64 payload back into 12,288 raw RGB bytes
  int ret = mbedtls_base64_decode(
      rgbBuffer, NUM_INPUTS, &outLen,
      (const unsigned char *)b64.c_str(), b64.length()
  );

  if (ret != 0 || outLen != NUM_INPUTS) {
    server.send(400, "text/plain", "Invalid Size,0,0");
    return;
  }

  // Normalize pixel values to [-1.0, +1.0] as expected by MobileNetV2
  for (int i = 0; i < NUM_INPUTS; i++) {
    inputBuffer[i] = (rgbBuffer[i] / 127.5f) - 1.0f;
  }

  unsigned long t0 = millis();
  if (!tf->predict(inputBuffer).isOk()) {
    Serial.println(tf->exception.toString());
    server.send(500, "text/plain", "Inference Failed,0,0");
    return;
  }
  unsigned long duration = millis() - t0;

  float catProb = tf->output(0);
  float dogProb = tf->output(1);

  String label = (catProb > dogProb) ? "CAT" : "DOG";
  float bestProb = max(catProb, dogProb) * 100.0f;

  String response = label + "," + String(bestProb, 1) + "," + String(duration);
  server.send(200, "text/plain", response);
}

void setup() {
  Serial.begin(115200);
  delay(1000);

  if (psramFound()) {
    void *mem = ps_malloc(sizeof(ModelType));
    tf = new (mem) ModelType();
    inputBuffer = (float *)ps_malloc(NUM_INPUTS * sizeof(float));
    rgbBuffer = (uint8_t *)ps_malloc(NUM_INPUTS);
    Serial.println("MobileNetV2 model & buffers allocated in PSRAM.");
  } else {
    Serial.println("ERROR: PSRAM is required for MobileNetV2!");
    while (1) delay(1000);
  }

  tf->setNumInputs(NUM_INPUTS);
  tf->setNumOutputs(2);
  
  // Register required TFLite operators for MobileNetV2
  tf->resolver.AddConv2D();
  tf->resolver.AddDepthwiseConv2D();
  tf->resolver.AddAdd();
  tf->resolver.AddMean();
  tf->resolver.AddFullyConnected();
  tf->resolver.AddSoftmax();
  tf->resolver.AddRelu6();
  tf->resolver.AddPad();

  while (!tf->begin(cats_dogs_model).isOk()) {
    Serial.println(tf->exception.toString());
    delay(1000);
  }
  Serial.println("MobileNetV2 Cats vs Dogs model ready!");

  WiFi.softAP("ESP32-Pet-AI", "12345678");
  Serial.print("Open browser at IP: ");
  Serial.println(WiFi.softAPIP());

  server.on("/", handleRoot);
  server.on("/predict", HTTP_POST, handlePredict);
  server.begin();
}

void loop() {
  server.handleClient();
}
