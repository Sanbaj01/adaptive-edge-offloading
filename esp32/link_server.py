"""Laptop side of the ESP32 link recorder (stdlib only).

Answers the ESP32's pings (UDP 5005) and 12 KB transfers (TCP 5006), and
writes every measurement row it streams (UDP 5007) to a CSV, tagged with the
location label you type while recording.

    python3 esp32/link_server.py --name my_room --note "laptop on desk"
    then type a label + Enter at any time, e.g.  desk   far_wall   door_closed
    Ctrl+C to stop.

Files written to runs/esp32/ (one set per run):
    <time>_<name>.csv         ESP32 rows, 10 Hz
    <time>_<name>_laptop.csv  hotspot's view of the ESP32 link (iw), 1 Hz
    <time>_<name>_meta.json   name, note, hotspot channel, label history
"""
import argparse
import bisect
import csv
import glob
import html
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FRAME_BYTES = 12 * 1024
IFACE = "wlo1"
FIELDS = ["boot", "seq", "esp_ms", "est_time", "rssi", "ping_ms", "xfer_ms",
          "wifi_ok", "label", "recv_time"]
LAPTOP_FIELDS = ["time", "station", "n_stations", "signal_dbm", "signal_avg_dbm",
                 "rx_bitrate_mbps", "tx_bitrate_mbps", "rx_packets", "tx_retries",
                 "tx_failed", "inactive_ms"]

lock = threading.Lock()
recent = []                       # rows received in the last status interval
label_times = [0.0]               # laptop time each label started
label_names = ["unlabeled"]
live = {"t": 0.0}                 # latest 2 s summary, shown on the phone page


def label_at(t):
    return label_names[bisect.bisect_right(label_times, t) - 1]


def ping_echo(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", port))
    while True:
        data, addr = s.recvfrom(64)
        s.sendto(data, addr)


def xfer_client(conn):
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    got = 0
    with conn:
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                return
            got += len(chunk)
            while got >= FRAME_BYTES:
                got -= FRAME_BYTES
                conn.sendall(b"A")


def xfer_server(port):
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind(("0.0.0.0", port))
    s.listen(4)
    while True:
        conn, _ = s.accept()
        threading.Thread(target=xfer_client, args=(conn,), daemon=True).start()


def log_receiver(port, writer, f, start):
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("0.0.0.0", port))
    boot, seen, contiguous, offset = None, set(), -1, None
    while True:
        data, addr = s.recvfrom(4096)
        lines = data.decode(errors="replace").strip().split("\n")
        if len(lines) < 2 or not lines[0].startswith("L"):
            continue
        head = lines[0][1:].split()
        now = time.time()
        if head[0] != boot:
            # New ESP32 boot, or this server restarted while the ESP32 kept
            # running: rows before the first one it sends were already acked
            # (by an earlier server run), so start counting from there.
            boot, seen, offset = head[0], set(), None
            contiguous = int(lines[1].split(",")[0]) - 1
            print(f"\n[ESP32 boot {boot} connected from {addr[0]}]", flush=True)
        # Laptop time = ESP32 clock + offset. The header carries the ESP32's
        # clock at send time; the smallest offset seen is the packet that
        # arrived with the least delay. Rows resent after an outage thus get
        # the label of when they were measured, not when they arrived.
        if len(head) > 1:
            o = now - int(head[1]) / 1000
            offset = o if offset is None else min(offset, o)
        with lock:
            for line in lines[1:]:
                p = line.split(",")
                if len(p) != 6 or int(p[0]) in seen:
                    continue
                seq, esp_s = int(p[0]), int(p[1]) / 1000
                seen.add(seq)
                if offset is None:
                    offset = now - esp_s
                est = esp_s + offset
                if est < start:   # measured while no server was running
                    continue
                ping = int(p[3]) / 1000 if int(p[3]) >= 0 else -1
                xfer = int(p[4]) / 1000 if int(p[4]) >= 0 else -1
                row = [boot, seq, p[1], f"{est:.3f}", p[2], ping, xfer, p[5],
                       label_at(est), f"{now:.3f}"]
                writer.writerow(row)
                recent.append(row)
            f.flush()
            # Each packet starts right after what the ESP32 considers acked.
            # After a long outage its ring buffer overflows and the oldest rows
            # are gone, so stop waiting for anything before the first one.
            contiguous = max(contiguous, int(lines[1].split(",")[0]) - 1)
            while contiguous + 1 in seen:
                contiguous += 1
        s.sendto(f"A{contiguous}".encode(), addr)


def num(pattern, text, cast=float):
    m = re.search(pattern, text)
    return cast(m.group(1)) if m else ""


def laptop_stats(path):
    """Log the hotspot's per-station view once a second (iw needs no root)."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(LAPTOP_FIELDS)
        while True:
            t = time.time()
            try:
                out = subprocess.run(["iw", "dev", IFACE, "station", "dump"],
                                     capture_output=True, text=True, timeout=2).stdout
            except (OSError, subprocess.TimeoutExpired):
                out = ""
            blocks = [b for b in re.split(r"(?m)^Station ", out) if b.strip()]
            for b in blocks:
                w.writerow([f"{t:.3f}", b.split()[0], len(blocks),
                            num(r"signal:\s*(-?\d+)", b, int),
                            num(r"signal avg:\s*(-?\d+)", b, int),
                            num(r"rx bitrate:\s*([\d.]+)", b),
                            num(r"tx bitrate:\s*([\d.]+)", b),
                            num(r"rx packets:\s*(\d+)", b, int),
                            num(r"tx retries:\s*(\d+)", b, int),
                            num(r"tx failed:\s*(\d+)", b, int),
                            num(r"inactive time:\s*(\d+)", b, int)])
            f.flush()
            time.sleep(max(0.0, 1.0 - (time.time() - t)))


def hotspot_info():
    try:
        out = subprocess.run(["iw", "dev", IFACE, "info"], capture_output=True,
                             text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return {}
    return {"ssid": num(r"ssid (.+)", out, str), "channel": num(r"channel (\d+)", out, int),
            "mode": num(r"type (\w+)", out, str)}


def status():
    while True:
        time.sleep(2)
        with lock:
            rows, recent[:] = recent[:], []
        lab = label_names[-1]
        if not rows:
            print(f"[{lab}] waiting for ESP32 ...", flush=True)
            continue
        pings = [r[5] for r in rows if r[5] >= 0]
        xfers = [r[6] for r in rows if r[6] >= 0]
        live.update(t=time.time(), rows=len(rows), rssi=int(rows[-1][4]),
                    ping=statistics.median(pings) if pings else None,
                    ping_max=max(pings) if pings else None,
                    xfer=statistics.median(xfers) if xfers else None,
                    xfer_max=max(xfers) if xfers else None,
                    lost=len(rows) - len(pings), failed=len(rows) - len(xfers))
        med = lambda v: f"{statistics.median(v):6.1f}" if v else "   n/a"
        print(f"[{lab}] rows {len(rows):3d}  rssi {rows[-1][4]:>4} dBm  "
              f"ping {med(pings)} ms ({len(rows) - len(pings)} lost)  "
              f"xfer {med(xfers)} ms ({len(rows) - len(xfers)} failed)",
              flush=True)


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Spot labels</title><style>
body{font-family:sans-serif;margin:16px;background:#111;color:#eee}
#cur{font-size:1.4em;margin:8px 0 16px}
#live{background:#222;border-radius:12px;padding:12px 14px;margin-bottom:12px}
#rssi{font-size:2.6em;font-weight:bold}
.row{display:flex;justify-content:space-between;font-size:1.15em;margin-top:6px}
.dim{color:#999;font-size:.9em}
button{display:block;width:100%%;font-size:1.5em;padding:22px;margin:10px 0;
border:0;border-radius:12px;background:#2a5;color:#fff}
button.on{background:#e83}
form{display:flex;gap:8px;margin-top:20px}input{flex:1;font-size:1.2em;padding:10px}
</style></head><body>
<div id="live"><div><span id="rssi">--</span> dBm <span id="q" class="dim"></span></div>
<div class="row"><span>ping</span><span id="ping">--</span></div>
<div class="row"><span>12 KB xfer</span><span id="xfer">--</span></div>
<div class="row"><span>lost / failed (2 s)</span><span id="loss">--</span></div>
<div class="dim" id="age">waiting for data</div></div>
<div id="cur">now: <b>%s</b></div>%s
<form onsubmit="send(this.l.value);this.l.value='';return false">
<input name="l" placeholder="other label"><button style="width:auto;padding:10px">set</button></form>
<script>
function send(l){if(!l)return;fetch('/label',{method:'POST',body:l}).then(r=>r.text()).then(t=>{
document.querySelector('#cur b').textContent=t;
document.querySelectorAll('button[data-l]').forEach(b=>b.classList.toggle('on',b.dataset.l===t));
if(navigator.vibrate)navigator.vibrate(80);});}
document.querySelectorAll('button[data-l]').forEach(b=>b.onclick=()=>send(b.dataset.l));
const $=id=>document.getElementById(id), ms=v=>v==null?'n/a':v.toFixed(1)+' ms';
function poll(){fetch('/stats').then(r=>r.json()).then(d=>{
 if(d.rssi==null){$('age').textContent='waiting for ESP32';return;}
 $('rssi').textContent=d.rssi;
 const [q,c]=d.rssi>=-60?['strong','#3c6']:d.rssi>=-70?['ok','#cc3']:d.rssi>=-80?['weak','#e83']:['very weak','#e44'];
 $('rssi').style.color=c;$('q').textContent=q;
 $('ping').textContent=ms(d.ping)+'  (max '+ms(d.ping_max)+')';
 $('xfer').textContent=ms(d.xfer)+'  (max '+ms(d.xfer_max)+')';
 $('loss').textContent=d.lost+' / '+d.failed+'  of '+d.rows;
 $('age').textContent=d.age>6?'no data for '+Math.round(d.age)+' s (ESP32 out of range?)':'updated '+d.age.toFixed(0)+' s ago';
 $('age').style.color=d.age>6?'#e44':'';
 document.querySelector('#cur b').textContent=d.label;}).catch(()=>{$('age').textContent='laptop unreachable';$('age').style.color='#e44';});}
poll();setInterval(poll,2000);
</script></body></html>"""


def past_labels(out_dir):
    """Spot names used in earlier runs, in order of first use."""
    seen = []
    for m in sorted(glob.glob(os.path.join(out_dir, "*_meta.json"))):
        try:
            labels = json.load(open(m)).get("labels", [])
        except (OSError, ValueError):
            continue
        for lab in labels:
            if lab["label"] not in seen:
                seen.append(lab["label"])
    return seen


def web_server(port, spots, set_label):
    """Phone page: one big button per spot; tapping one sets the label."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path.startswith("/stats"):
                d = dict(live, age=time.time() - live["t"], label=label_names[-1])
                self.reply(json.dumps(d), "application/json")
                return
            cur = html.escape(label_names[-1])
            buttons = "".join(
                f'<button data-l="{html.escape(sp)}"'
                f'{" class=on" if sp == label_names[-1] else ""}>{html.escape(sp)}</button>'
                for sp in spots)
            self.reply(PAGE % (cur, buttons), "text/html")

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            name = urllib.parse.unquote(self.rfile.read(n).decode()).strip()[:60]
            if name:
                set_label(name, "phone")
            self.reply(label_names[-1], "text/plain")

        def reply(self, body, ctype):
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", ctype + "; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="session", help="e.g. my_room, living_room")
    ap.add_argument("--note", default="", help="free text, e.g. where the laptop sits")
    ap.add_argument("--spots", default=None,
                    help="comma-separated phone buttons (default: labels from earlier runs)")
    ap.add_argument("--web-port", type=int, default=8000)
    args = ap.parse_args()
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "esp32")
    os.makedirs(out_dir, exist_ok=True)
    base = os.path.abspath(os.path.join(out_dir, time.strftime("%Y%m%d_%H%M%S") + "_" + args.name))
    meta = {"name": args.name, "note": args.note, "start": time.time(),
            "hotspot": hotspot_info(), "labels": []}

    def save_meta():
        with open(base + "_meta.json", "w") as m:
            json.dump(meta, m, indent=1)

    def set_label(name, source):
        t = time.time()
        with lock:
            label_times.append(t)
            label_names.append(name)
            meta["labels"].append({"time": t, "label": name, "source": source})
            save_meta()
        print(f"label -> {name}  ({source})", flush=True)

    spots = args.spots.split(",") if args.spots else past_labels(out_dir)

    save_meta()
    f = open(base + ".csv", "w", newline="")
    writer = csv.writer(f)
    writer.writerow(FIELDS)
    print(f"Writing {base}.csv (+ _laptop.csv, _meta.json)")
    print(f"Hotspot: {meta['hotspot']}")
    print("Type a location label + Enter to tag rows (e.g. desk, far_wall, door_closed).")
    print(f"Or on a phone joined to the hotspot: http://10.42.0.1:{args.web_port}  "
          f"(buttons: {', '.join(spots) or 'none yet, use the text box'})")

    for target, arg in [(ping_echo, 5005), (xfer_server, 5006),
                        (laptop_stats, base + "_laptop.csv")]:
        threading.Thread(target=target, args=(arg,), daemon=True).start()
    threading.Thread(target=log_receiver, args=(5007, writer, f, meta["start"]), daemon=True).start()
    threading.Thread(target=status, daemon=True).start()
    threading.Thread(target=web_server, args=(args.web_port, spots, set_label),
                     daemon=True).start()

    try:
        for line in sys.stdin:
            if line.strip():
                set_label(line.strip(), "keyboard")
    except KeyboardInterrupt:
        pass
    with lock:
        meta["end"] = time.time()
        save_meta()
    f.close()


if __name__ == "__main__":
    main()
