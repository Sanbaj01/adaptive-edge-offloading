// Link recorder: the ESP32 plays the drone, the laptop (hotspot) plays the
// edge server. Every 100 ms it measures
//   ping  - UDP round trip of a small packet (port 5005)
//   xfer  - time to send one 12 KB "frame" over TCP and get a 1-byte ack (5006)
//   rssi  - WiFi signal strength
// Results go into a ring buffer and are streamed to the laptop over UDP (5007).
// The laptop acks the last contiguous seq, so rows recorded during an outage
// are resent once the link is back instead of being lost.
#include <WiFi.h>
#include <WiFiUdp.h>
#include "secrets.h"

const uint16_t PING_PORT = 5005, XFER_PORT = 5006, LOG_PORT = 5007;
const uint32_t TICK_MS = 100;
const uint32_t PING_TIMEOUT_MS = 300;
const uint32_t XFER_TIMEOUT_MS = 2000;
const size_t FRAME_BYTES = 12 * 1024;
const int RING = 1024;          // ~100 s of rows buffered while offline
const int LINES_PER_LOG = 20;

struct Row {
  uint32_t seq, esp_ms;
  int16_t rssi;
  int32_t ping_us, xfer_us;     // -1 = timeout / failure
  uint8_t wifi_ok;
};

Row ring[RING];
uint32_t nextSeq = 0;           // seq of the next row to record
int64_t ackedSeq = -1;          // highest seq the laptop confirmed
uint32_t bootId;
uint8_t frame[FRAME_BYTES];

WiFiUDP pingUdp, logUdp;
WiFiClient xfer;
IPAddress server;

int32_t measurePing(uint32_t seq) {
  while (pingUdp.parsePacket() > 0) pingUdp.flush();  // drop late echoes
  uint32_t t0 = micros();
  pingUdp.beginPacket(server, PING_PORT);
  pingUdp.write((uint8_t *)&seq, 4);
  if (!pingUdp.endPacket()) return -1;
  while (micros() - t0 < PING_TIMEOUT_MS * 1000) {
    if (pingUdp.parsePacket() >= 4) {
      uint32_t echo;
      pingUdp.read((uint8_t *)&echo, 4);
      if (echo == seq) return micros() - t0;
    }
    delay(0);
  }
  return -1;
}

int32_t measureXfer() {
  if (!xfer.connected()) {
    xfer.stop();
    if (!xfer.connect(server, XFER_PORT, XFER_TIMEOUT_MS)) return -1;
    xfer.setNoDelay(true);
  }
  uint32_t t0 = micros();
  size_t sent = 0;
  while (sent < FRAME_BYTES && micros() - t0 < XFER_TIMEOUT_MS * 1000) {
    size_t n = xfer.write(frame + sent, FRAME_BYTES - sent);
    if (n == 0) delay(1);
    sent += n;
  }
  while (sent == FRAME_BYTES && micros() - t0 < XFER_TIMEOUT_MS * 1000) {
    if (xfer.available() && xfer.read() == 'A') return micros() - t0;
    delay(0);
  }
  xfer.stop();                  // timed out: drop the connection so no stale ack
  return -1;
}

void readAcks() {
  while (logUdp.parsePacket() > 0) {
    char buf[32];
    int n = logUdp.read((uint8_t *)buf, sizeof(buf) - 1);
    buf[max(n, 0)] = 0;
    if (buf[0] == 'A') ackedSeq = max(ackedSeq, (int64_t)atoll(buf + 1));
  }
}

void sendLog() {
  if (nextSeq - (ackedSeq + 1) > RING) ackedSeq = (int64_t)nextSeq - RING - 1;  // overflow: oldest lost
  uint32_t from = ackedSeq + 1;
  uint32_t to = min(nextSeq, from + LINES_PER_LOG);
  if (from >= to) return;
  logUdp.beginPacket(server, LOG_PORT);
  logUdp.printf("L%lu %lu\n", (unsigned long)bootId, (unsigned long)millis());  // send time syncs clocks
  for (uint32_t s = from; s < to; s++) {
    const Row &r = ring[s % RING];
    logUdp.printf("%lu,%lu,%d,%ld,%ld,%u\n", (unsigned long)r.seq,
                  (unsigned long)r.esp_ms, r.rssi, (long)r.ping_us,
                  (long)r.xfer_us, r.wifi_ok);
  }
  logUdp.endPacket();
}

void setup() {
  Serial.begin(115200);
  bootId = esp_random();
  for (size_t i = 0; i < FRAME_BYTES; i++) frame[i] = esp_random();
  server.fromString(SERVER_IP);
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);         // power save adds 100+ ms of latency jitter
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  pingUdp.begin(PING_PORT);
  logUdp.begin(LOG_PORT);
  Serial.printf("link_recorder boot %lu\n", (unsigned long)bootId);
}

void loop() {
  static uint32_t nextTick = 0;
  uint32_t now = millis();
  if ((int32_t)(now - nextTick) < 0) { delay(1); return; }
  nextTick = max(nextTick + TICK_MS, now);  // fall behind rather than burst

  Row &r = ring[nextSeq % RING];
  r.seq = nextSeq;
  r.esp_ms = now;
  r.wifi_ok = WiFi.status() == WL_CONNECTED;
  r.rssi = r.wifi_ok ? WiFi.RSSI() : 0;
  r.ping_us = r.wifi_ok ? measurePing(nextSeq) : -1;
  r.xfer_us = r.wifi_ok ? measureXfer() : -1;
  nextSeq++;

  if (r.wifi_ok) { readAcks(); sendLog(); }
  if (r.seq % 10 == 0)
    Serial.printf("seq %lu ok %u rssi %d ping %.1f ms xfer %.1f ms unacked %ld\n",
                  (unsigned long)r.seq, r.wifi_ok, r.rssi, r.ping_us / 1000.0,
                  r.xfer_us / 1000.0, (long)(nextSeq - 1 - ackedSeq));
}
