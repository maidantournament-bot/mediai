# MediAI Wearable Hardware Specification
# Build your own ECG + PPG sensor for $25

## Components List

### Core Microcontroller
- ESP32-WROOM-32 development board (~$4)
  - Dual-core 240MHz processor
  - Built-in WiFi + Bluetooth
  - Enough power to do basic signal preprocessing

### ECG Sensor
- AD8232 ECG module (~$5)
  - Single-lead ECG
  - Built-in amplifier and filter
  - 3 electrodes (RA, LA, RL)
  - Output: analog voltage proportional to heart voltage

### PPG Sensor
- MAX30102 Heart Rate & SpO2 sensor (~$3)
  - Red + infrared LED
  - Photodetector
  - Measures blood oxygen AND pulse
  - I2C interface (2 wires to ESP32)

### Temperature Sensor
- MLX90614 infrared thermometer (~$5)
  - Non-contact measurement
  - Accuracy ±0.5°C
  - I2C interface

### Power
- 3.7V 500mAh LiPo battery (~$3)
- TP4056 LiPo charging module (~$1)
  - USB-C charging
  - Battery protection circuit

### Case & Electrodes
- 3D printed wristband case (STL files included)
- Ag/AgCl snap electrodes (~$2 for 10 pack)
- Conductive gel for better contact

## Total Cost: ~$23-27 USD

---

## Wiring Diagram

```
ESP32 Pin   →  Component
─────────────────────────────────────────────
GPIO 34     →  AD8232 OUTPUT (ECG analog)
GPIO 32     →  AD8232 LO+ (lead off detection)
GPIO 33     →  AD8232 LO- (lead off detection)
3.3V        →  AD8232 VCC
GND         →  AD8232 GND

GPIO 21 (SDA) →  MAX30102 SDA (PPG)
GPIO 22 (SCL) →  MAX30102 SCL (PPG)
3.3V          →  MAX30102 VIN
GND           →  MAX30102 GND

GPIO 21 (SDA) →  MLX90614 SDA (Temperature)
GPIO 22 (SCL) →  MLX90614 SCL (Temperature)
3.3V          →  MLX90614 VCC
GND           →  MLX90614 GND

GPIO 2      →  Status LED
```

---

## ESP32 Firmware (Arduino Code)

```cpp
// MediAI Wearable Firmware
// Upload with Arduino IDE + ESP32 board package

#include <Wire.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include "MAX30105.h"           // SparkFun MAX30102 library
#include "MLX90614.h"           // Adafruit MLX90614 library

// ── Config ──────────────────────────────────────────────────────
const char* WIFI_SSID     = "YourWiFiName";
const char* WIFI_PASS     = "YourWiFiPassword";
const char* API_ENDPOINT  = "http://YOUR_SERVER_IP:8000/analyze/full";

// ── Pins ─────────────────────────────────────────────────────────
const int ECG_PIN     = 34;
const int LO_PLUS     = 32;
const int LO_MINUS    = 33;
const int STATUS_LED  = 2;

// ── Sensor objects ────────────────────────────────────────────────
MAX30105 ppgSensor;
MLX90614 tempSensor;

// ── Buffers ───────────────────────────────────────────────────────
const int ECG_SAMPLES = 5000;   // 10s at 500Hz
const int PPG_SAMPLES = 1920;   // 30s at 64Hz

float ecgBuffer[ECG_SAMPLES];
float ppgBuffer[PPG_SAMPLES];
int ecgIdx = 0, ppgIdx = 0;
bool scanning = false;

void setup() {
    Serial.begin(115200);
    pinMode(ECG_PIN, INPUT);
    pinMode(LO_PLUS, INPUT);
    pinMode(LO_MINUS, INPUT);
    pinMode(STATUS_LED, OUTPUT);

    // Initialize PPG sensor
    Wire.begin();
    if (!ppgSensor.begin(Wire, I2C_SPEED_FAST)) {
        Serial.println("MAX30102 not found!");
    } else {
        ppgSensor.setup(60, 4, 2, 100, 411, 4096);
        Serial.println("PPG sensor ready");
    }

    // Initialize temperature sensor
    tempSensor.begin();
    Serial.println("Temperature sensor ready");

    // Connect to WiFi
    WiFi.begin(WIFI_SSID, WIFI_PASS);
    Serial.print("Connecting to WiFi");
    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
        Serial.print(".");
    }
    Serial.println("\nWiFi connected: " + WiFi.localIP().toString());

    // Blink LED to signal ready
    for (int i = 0; i < 3; i++) {
        digitalWrite(STATUS_LED, HIGH);
        delay(200);
        digitalWrite(STATUS_LED, LOW);
        delay(200);
    }
    Serial.println("MediAI Wearable ready!");
}

void loop() {
    // ── Collect ECG at 500Hz ──────────────────────────────────────
    static unsigned long lastEcgTime = 0;
    if (micros() - lastEcgTime >= 2000) {  // 2000us = 500Hz
        lastEcgTime = micros();

        if (digitalRead(LO_PLUS) == 0 && digitalRead(LO_MINUS) == 0) {
            // Good contact — read ECG
            ecgBuffer[ecgIdx % ECG_SAMPLES] = analogRead(ECG_PIN) * (3.3 / 4095.0);
        }
        ecgIdx++;
    }

    // ── Collect PPG at 64Hz ───────────────────────────────────────
    static unsigned long lastPpgTime = 0;
    if (millis() - lastPpgTime >= 15) {  // ~64Hz
        lastPpgTime = millis();

        ppgSensor.check();
        if (ppgSensor.available()) {
            long red = ppgSensor.getRed();
            ppgBuffer[ppgIdx % PPG_SAMPLES] = (float)red / 262144.0;
            ppgSensor.nextSample();
            ppgIdx++;
        }
    }

    // ── Send scan when button pressed ─────────────────────────────
    // Or trigger automatically every 5 minutes
    static unsigned long lastScanTime = 0;
    if (millis() - lastScanTime >= 300000) {  // 5 minutes
        lastScanTime = millis();
        sendScan();
    }
}

void sendScan() {
    if (WiFi.status() != WL_CONNECTED) {
        Serial.println("WiFi disconnected, skipping scan");
        return;
    }

    digitalWrite(STATUS_LED, HIGH);
    Serial.println("Sending scan to MediAI API...");

    // Get temperature
    float tempC = tempSensor.readObjectTempC();

    // Build JSON payload
    DynamicJsonDocument doc(65536);  // 64KB buffer
    doc["temperature_celsius"] = tempC;

    JsonArray ecgArray = doc.createNestedArray("ecg_signal");
    for (int i = 0; i < ECG_SAMPLES; i++) {
        ecgArray.add(ecgBuffer[i]);
    }

    JsonArray ppgArray = doc.createNestedArray("ppg_signal");
    for (int i = 0; i < PPG_SAMPLES; i++) {
        ppgArray.add(ppgBuffer[i]);
    }

    String payload;
    serializeJson(doc, payload);

    // Send to API
    HTTPClient http;
    http.begin(API_ENDPOINT);
    http.addHeader("Content-Type", "application/json");

    int responseCode = http.POST(payload);

    if (responseCode == 200) {
        String response = http.getString();
        Serial.println("Scan result: " + response);
        // Parse and display on OLED if attached
    } else {
        Serial.println("API error: " + String(responseCode));
    }

    http.end();
    digitalWrite(STATUS_LED, LOW);
}
```

---

## PCB Design Notes

For a production-quality wearable:
1. Use KiCad (free) to design a custom PCB
2. Order from JLCPCB (~$2 for 5 boards)
3. Route ECG traces away from digital lines (EMI)
4. Add 100nF decoupling caps near sensor power pins
5. Shield ECG analog section with ground plane

## Future Sensors to Add (v2)
- Galvanic skin response (stress/anxiety)
- Accelerometer (tremor, gait, falls)
- Ambient light sensor (sleep cycle)
- Glucose (non-invasive, harder but possible)
