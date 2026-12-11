// First board test: scan nearby 2.4 GHz networks every 10 s and print
// SSID, channel and RSSI over serial (115200 baud).
#include <WiFi.h>

void setup() {
  Serial.begin(115200);
  WiFi.mode(WIFI_STA);
  WiFi.disconnect();
  delay(100);
  Serial.println("ESP32 scan test ready");
}

void loop() {
  int n = WiFi.scanNetworks();
  Serial.printf("--- %d networks ---\n", n);
  for (int i = 0; i < n; i++) {
    Serial.printf("ch %2d  rssi %4d dBm  %s\n",
                  WiFi.channel(i), WiFi.RSSI(i), WiFi.SSID(i).c_str());
  }
  WiFi.scanDelete();
  delay(10000);
}
