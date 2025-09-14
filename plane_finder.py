import socket
import time
import csv
import os
import logging
from logging.handlers import RotatingFileHandler
from collections import defaultdict
from datetime import datetime, timezone

# ==============================
# Configuration
# ==============================
HOST = "192.168.2.27"
PORT = 30003
BUFFER_SIZE = 4096
BUFFER_WINDOW = 5.0       # seconds to wait for incomplete aircraft messages
WRITE_INTERVAL = 60.0     # flush to file every 60 seconds
MAX_SNAPSHOTS = 10000     # safety cap

LOG_FILE = "collector.log"
LOG_MAX_BYTES = 5 * 1024 * 1024   # 5 MB per log file
LOG_BACKUP_COUNT = 5              # keep 5 rotated log files

FIELDNAMES = ["icao", "timestamp", "callsign", "lat", "lon", "altitude", "speed", "heading"]

# ==============================
# Logging setup with rotation
# ==============================
logger = logging.getLogger("adsb_collector")
logger.setLevel(logging.INFO)

handler = RotatingFileHandler(
    LOG_FILE, maxBytes=LOG_MAX_BYTES, backupCount=LOG_BACKUP_COUNT
)
formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
handler.setFormatter(formatter)
logger.addHandler(handler)

# Also log to console for visibility
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

# ==============================
# State
# ==============================
stream_buffer = ""
aircraft_buffer = defaultdict(lambda: {"last_seen": 0})
snapshots = []
csv_file = None
csv_writer = None
current_filename = None


# ==============================
# Helpers
# ==============================
def process_line(line: str):
    fields = line.split(",")
    if len(fields) < 22 or fields[0] != "MSG":
        return

    msg_type = fields[1]
    icao = fields[4].strip()
    if not icao:
        return

    entry = aircraft_buffer[icao]
    entry["icao"] = icao
    entry["last_seen"] = time.time()

    if msg_type == "1" and fields[10].strip():
        entry["callsign"] = fields[10].strip()

    if msg_type in ("2", "3", "4"):
        if fields[11].strip():
            try:
                entry["altitude"] = int(fields[11])
            except ValueError:
                pass
        if fields[12].strip():
            try:
                entry["speed"] = int(fields[12])
            except ValueError:
                pass
        if fields[13].strip():
            try:
                entry["heading"] = int(fields[13])
            except ValueError:
                pass
        if fields[14].strip() and fields[15].strip():
            try:
                entry["lat"] = float(fields[14])
                entry["lon"] = float(fields[15])
            except ValueError:
                pass


def flush_old():
    now = time.time()
    flushed = []
    to_delete = []
    for icao, data in aircraft_buffer.items():
        if now - data["last_seen"] > BUFFER_WINDOW:
            snapshot = {k: data.get(k) for k in FIELDNAMES}
            snapshot["timestamp"] = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
            flushed.append(snapshot)
            to_delete.append(icao)
    for icao in to_delete:
        del aircraft_buffer[icao]
    return flushed


def current_csv_filename():
    ts = datetime.now(timezone.utc).strftime("%Y%m%d%H")
    return f"adsb_{ts}.csv"


def get_csv_writer():
    global csv_file, csv_writer, current_filename
    filename = current_csv_filename()

    if filename != current_filename:
        if csv_file:
            csv_file.close()
        file_exists = os.path.isfile(filename)
        csv_file = open(filename, mode="a", newline="")
        csv_writer = csv.DictWriter(csv_file, fieldnames=FIELDNAMES)
        if not file_exists:
            csv_writer.writeheader()
        current_filename = filename
        logger.info(f"Now writing to {filename}")

    return csv_writer


def write_to_csv(rows):
    if not rows:
        return
    writer = get_csv_writer()
    writer.writerows(rows)
    csv_file.flush()
    logger.info(f"Wrote {len(rows)} rows to {current_filename}")


def connect_socket():
    while True:
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(10)
            s.connect((HOST, PORT))
            s.setblocking(False)
            logger.info(f"Connected to {HOST}:{PORT}")
            return s
        except Exception as e:
            logger.error(f"Connection failed: {e}. Retrying in 5s...")
            time.sleep(5)


# ==============================
# Main loop
# ==============================
def run_collector():
    global stream_buffer, snapshots
    last_write = time.time()
    s = connect_socket()

    while True:
        try:
            data = s.recv(BUFFER_SIZE).decode("utf-8", errors="ignore")
            if not data:
                time.sleep(0.1)
                continue
            stream_buffer += data
        except BlockingIOError:
            pass
        except (ConnectionResetError, OSError) as e:
            logger.warning(f"Socket error: {e}. Reconnecting...")
            s.close()
            s = connect_socket()
            continue

        while "\n" in stream_buffer:
            line, stream_buffer = stream_buffer.split("\n", 1)
            process_line(line.strip())

        snapshots.extend(flush_old())

        if time.time() - last_write >= WRITE_INTERVAL or len(snapshots) > MAX_SNAPSHOTS:
            write_to_csv(snapshots)
            snapshots.clear()
            last_write = time.time()

        time.sleep(0.01)


# ==============================
# Entry point
# ==============================
if __name__ == "__main__":
    logger.info("Starting ADS-B collector...")
    try:
        run_collector()
    except KeyboardInterrupt:
        logger.info("Shutting down collector...")
    finally:
        if csv_file:
            csv_file.close()
