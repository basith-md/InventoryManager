// Smart-scale weight sensor firmware.
//
// Reads an HX711-amplified load cell and serves the current weight over the
// local WiFi network as JSON (http://<HOSTNAME>.local/weight), so a phone
// app (or anything else on the LAN) can poll it directly. No cloud backend
// is required for this to be useful -- once one exists, push the same
// reading out with an HTTPClient POST call from loop() instead of/alongside
// serving it locally.
//
// Calibration is done once over Serial (115200 baud):
//   t          -- tare: zero the reading with nothing on the scale
//   c<grams>   -- calibrate: with a known reference weight on the scale,
//                 e.g. "c500" for a 500g weight, computes and stores the
//                 scale factor
//   p          -- print current offset/scale factor
// Both values persist across reboots (stored in flash via Preferences), so
// this only needs to be done once per physical load cell.

#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <Preferences.h>
#include <HX711.h>
#include <ArduinoJson.h>

#include "config.h"

HX711 scale;
WebServer server(80);
Preferences prefs;

float calibrationFactor = 1.0f;  // raw units per gram
long tareOffset = 0;

const unsigned long READ_INTERVAL_MS = 200;
const int SMOOTHING_SAMPLES = 8;
const float STABLE_THRESHOLD_G = 1.5f;  // max jitter (g) between reads to call it "stable"

float lastGrams = 0;
bool isStable = false;
unsigned long lastReadAt = 0;

void loadCalibration() {
  prefs.begin("scale", true);
  tareOffset = prefs.getLong("offset", 0);
  calibrationFactor = prefs.getFloat("factor", 1.0f);
  prefs.end();
}

void saveOffset(long offset) {
  prefs.begin("scale", false);
  prefs.putLong("offset", offset);
  prefs.end();
  tareOffset = offset;
}

void saveFactor(float factor) {
  prefs.begin("scale", false);
  prefs.putFloat("factor", factor);
  prefs.end();
  calibrationFactor = factor;
}

void handleSerialCalibration() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  line.trim();
  if (line.length() == 0) return;

  if (line == "t") {
    long raw = scale.read_average(20);
    saveOffset(raw);
    Serial.printf("Tared. New offset=%ld\n", raw);
  } else if (line == "p") {
    Serial.printf("offset=%ld factor=%.4f\n", tareOffset, calibrationFactor);
  } else if (line.startsWith("c")) {
    float knownGrams = line.substring(1).toFloat();
    if (knownGrams <= 0) {
      Serial.println("Usage: c<grams>, e.g. c500  (place the known weight on the scale first)");
      return;
    }
    long raw = scale.read_average(20);
    float factor = (raw - tareOffset) / knownGrams;
    saveFactor(factor);
    Serial.printf("Calibrated with %.1fg. New factor=%.4f\n", knownGrams, factor);
  } else {
    Serial.println("Commands: t (tare) | c<grams> (calibrate) | p (print)");
  }
}

float readGrams() {
  if (!scale.is_ready()) return lastGrams;
  long raw = scale.read_average(SMOOTHING_SAMPLES);
  float grams = (raw - tareOffset) / (calibrationFactor == 0 ? 1.0f : calibrationFactor);
  return grams;
}

void handleWeight() {
  JsonDocument doc;
  doc["device_id"] = HOSTNAME;
  doc["grams"] = lastGrams;
  doc["stable"] = isStable;
  doc["uptime_ms"] = millis();

  String out;
  serializeJson(doc, out);
  server.send(200, "application/json", out);
}

void handleTare() {
  long raw = scale.read_average(20);
  saveOffset(raw);
  JsonDocument doc;
  doc["ok"] = true;
  doc["offset"] = tareOffset;
  String out;
  serializeJson(doc, out);
  server.send(200, "application/json", out);
}

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.setHostname(HOSTNAME);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);

  Serial.printf("Connecting to WiFi \"%s\"", WIFI_SSID);
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(300);
    Serial.print(".");
    if (millis() - start > 20000) {
      Serial.println("\nWiFi connect timed out, retrying...");
      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
      start = millis();
    }
  }
  Serial.printf("\nConnected. IP: %s\n", WiFi.localIP().toString().c_str());

  if (MDNS.begin(HOSTNAME)) {
    Serial.printf("mDNS ready: http://%s.local/weight\n", HOSTNAME);
  } else {
    Serial.println("mDNS setup failed (fall back to IP address above)");
  }
}

void setup() {
  Serial.begin(115200);
  delay(500);

  loadCalibration();

  scale.begin(HX711_DOUT_PIN, HX711_SCK_PIN);
  scale.set_gain(128);

  connectWifi();

  server.on("/weight", HTTP_GET, handleWeight);
  server.on("/tare", HTTP_GET, handleTare);
  server.begin();

  Serial.println("Ready. Serial calibration commands: t | c<grams> | p");
}

void loop() {
  handleSerialCalibration();
  server.handleClient();

  if (millis() - lastReadAt >= READ_INTERVAL_MS) {
    lastReadAt = millis();
    float grams = readGrams();
    isStable = fabs(grams - lastGrams) < STABLE_THRESHOLD_G;
    lastGrams = grams;
  }

  if (WiFi.status() != WL_CONNECTED) {
    connectWifi();
  }
}
