"""Receiver link: serial I/O thread, live state, configuration and logging. No GUI code here."""
import collections
import csv
import datetime as dt
import json
import os
import queue
import threading
import time

from . import f9p_config, ubx
from .geom import BAND

DEMO_PORTS = {
    "DEMO: simulated receiver (footprint)": True,
    "DEMO: simulated receiver (reference)": False,
}
BAUDS = [38400, 115200, 230400, 460800, 921600]


def list_ports():
    try:
        from serial.tools import list_ports as lp
        # ports with no hardware id are the unused legacy ttyS* entries on Linux
        ports = sorted((p for p in lp.comports() if p.hwid and p.hwid != "n/a"), key=lambda p: (p.vid != 0x1546, p.device))
        out = [(p.device, f"{p.device}  {p.description}" + ("  [u-blox]" if p.vid == 0x1546 else "")) for p in ports]
    except Exception:
        out = []
    return out + [(name, name) for name in DEMO_PORTS]


def auto_port():
    """The one port that is clearly the receiver: a u-blox USB device, else the only serial device present.
    Returns (device or None, message)."""
    try:
        from serial.tools import list_ports as lp
        ports = [p for p in lp.comports() if p.hwid and p.hwid != "n/a"]
    except Exception as e:
        return None, f"Cannot list serial ports: {e}"
    ublox = [p for p in ports if p.vid == 0x1546]
    pick = ublox if ublox else ports
    if len(pick) == 1:
        return pick[0].device, f"Using {pick[0].device} ({pick[0].description})"
    if not pick:
        return None, "No serial devices found. Plug in the receiver, or name the port with --port."
    return None, "More than one serial device found; name one with --port: " + ", ".join(p.device for p in pick)


def session_dir(root, session, when=None):
    """Where a session's files go: <root>/<local date>/<session>/. Both sites produce the same layout,
    so copying one site's dated folder over the other's merges them."""
    when = when or dt.datetime.now()
    return os.path.join(root, f"{when:%Y-%m-%d}", session)


def utc_now():
    return dt.datetime.now(dt.timezone.utc)


def fsync_dir(path):
    """Make a rename in path's folder survive a power cut."""
    if os.name == "nt":
        return
    fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Live:
    """Latest decoded values for the display. Guarded by ReceiverLink.lock."""

    def __init__(self):
        self.pvt = None
        self.sats = {}           # (gnss, sv) -> (az, el)
        self.cno = {}            # (gnss, sv) -> {"L1": cno, "L2": cno}
        self.positions = collections.deque(maxlen=3000)   # (lat, lon, h)
        self.cno_hist = collections.deque(maxlen=600)     # (unix time, mean L1, mean L2), about 1 Hz
        self.jam = {}
        self.ver = None
        self.uid = ""
        self.rate_hz = None
        self.last_rx = 0.0
        self.last_ubx = 0.0
        self.counts = collections.Counter()
        self.reset_session()

    def reset_session(self):
        self.epochs = 0
        self.gaps = 0
        self.missing = 0
        self.overruns = 0
        self.overruns_base = None
        self.tx_errors = 0
        self.last_itow = None


class ReceiverLink:
    def __init__(self):
        self.ser = None
        self.lock = threading.Lock()
        self.wlock = threading.Lock()
        self.flock = threading.Lock()   # guards the log file against close-while-writing
        self._last_flush = 0.0
        self._last_sync = 0.0
        self.live = Live()
        self.stream = ubx.UbxStream()
        self.replies = queue.Queue()
        self.thread = None
        self.running = False
        self.error = None
        self.logfile = None
        self.log_path = None
        self.log_bytes = 0
        self.log_start = None
        self.meta = {}
        self.is_demo = False
        self._last_hist = 0.0

    # ---- connection ----
    def open(self, port, baud=None):
        """Open the port and look for the receiver. Returns (ok, message)."""
        self.close()
        self.live, self.stream, self.error = Live(), ubx.UbxStream(), None
        if port in DEMO_PORTS:
            from .simulator import FakeSerial
            self.ser, self.is_demo = FakeSerial(in_footprint=DEMO_PORTS[port]), True
        else:
            import serial
            self.ser, self.is_demo = serial.Serial(port, baud or BAUDS[0], timeout=0.2), False
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        for b in ([baud] if baud else BAUDS):
            if not self.is_demo:
                self.ser.baudrate = b
            if self.poll_identity():
                v = self.live.ver
                return True, f"Connected: {v['module'] or 'u-blox receiver'}, firmware {v['fw']}, ID {self.live.uid or 'unknown'}"
            if self.is_demo:
                break
        self.close()
        return False, "Port opened, but the receiver did not answer a version request. Check the port and baud rate."

    def close(self):
        self.stop_log()
        self.running = False
        if self.thread and self.thread is not threading.current_thread():
            self.thread.join(timeout=1.5)
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
        self.ser = None

    @property
    def connected(self):
        return self.ser is not None and self.running

    def _run(self):
        ser = self.ser
        while self.running:
            try:
                data = ser.read(max(1, min(65536, getattr(ser, "in_waiting", 1) or 1)))
            except Exception as e:  # unplugged cable, closed port
                self.error = f"Serial port error: {e}"
                self.running = False
                break
            if not data:
                continue
            now = time.monotonic()
            if self.logfile is not None:
                with self.flock:
                    f = self.logfile
                    if f is not None:
                        try:
                            f.write(data)
                            self.log_bytes += len(data)
                            if now - self._last_flush >= 1.0:
                                f.flush()
                                self._last_flush = now
                            if now - self._last_sync >= 5.0:   # on the card, not just in the page cache:
                                os.fsync(f.fileno())           # a power cut loses at most 5 s
                                self._last_sync = now
                        except Exception as e:
                            self.error = f"Cannot write log file: {e}"
            frames = self.stream.feed(data)
            with self.lock:
                self.live.last_rx = now
                for key, payload in frames:
                    try:
                        self._handle(key, payload, now)
                    except Exception:
                        self.live.counts["decode errors"] += 1

    def _handle(self, key, p, now):
        lv = self.live
        lv.last_ubx = now
        lv.counts[ubx.NAMES.get(key, "other")] += 1
        if key == ubx.NAV_PVT:
            d = ubx.decode_pvt(p)
            lv.pvt = d
            # Before the receiver knows the date and time (bits 0 and 1), iTOW is a free-running count that
            # jumps once time is acquired; comparing across that jump reports days of lost epochs.
            timed = d["valid"] & 3 == 3
            if timed and lv.last_itow is not None:
                step = (d["itow"] - lv.last_itow) % 604800000
                if lv.rate_hz is None and 0 < step <= 1000:
                    lv.rate_hz = round(1000 / step)
                nominal = 1000 / (lv.rate_hz or 5)
                if step > 1.5 * nominal:
                    lv.gaps += 1
                    lv.missing += int(round(step / nominal)) - 1
            lv.last_itow = d["itow"] if timed else None
            lv.epochs += 1
            if d["fix"] in (2, 3, 4) and d["flags"] & 1:   # rejected fixes (not gnssFixOK) stay off the plot
                lv.positions.append((d["lat"], d["lon"], d["height"]))
        elif key == ubx.RXM_RAWX:
            hdr, meas = ubx.decode_rawx(p)
            cno = {}
            for g, sv, sig, c in zip(meas["gnss"].tolist(), meas["sv"].tolist(), meas["sig"].tolist(), meas["cno"].tolist()):
                band = BAND.get((g, sig))
                if band:
                    cno.setdefault((g, sv), {})[band] = c
            lv.cno = cno
            if now - self._last_hist >= 1.0:
                self._last_hist = now
                l1 = [v["L1"] for v in cno.values() if "L1" in v]
                l2 = [v["L2"] for v in cno.values() if "L2" in v]
                lv.cno_hist.append((now, sum(l1) / len(l1) if l1 else float("nan"), sum(l2) / len(l2) if l2 else float("nan")))
        elif key == ubx.NAV_SAT:
            _, rec = ubx.decode_sat(p)
            lv.sats = {(g, s): (a, e) for g, s, a, e in zip(rec["gnss"].tolist(), rec["sv"].tolist(), rec["az"].tolist(), rec["el"].tolist())}
        elif key == ubx.MON_RF:
            lv.jam = {b["block"]: b["jam"] for b in ubx.decode_rf(p)}
        elif key == ubx.MON_COMMS:
            c = ubx.decode_comms(p)
            if lv.overruns_base is None:
                lv.overruns_base = c["overruns"]
            lv.overruns = max(0, c["overruns"] - lv.overruns_base)
            lv.tx_errors |= c["tx_errors"]
        elif key == ubx.MON_VER:
            lv.ver = ubx.decode_ver(p)
            self.replies.put((key, p))
        elif key == ubx.SEC_UNIQID:
            lv.uid = ubx.decode_uniqid(p)
            self.replies.put((key, p))
        elif key in (ubx.ACK_ACK, ubx.ACK_NAK, ubx.CFG_VALGET):
            self.replies.put((key, p))

    # ---- commands ----
    def _send(self, data):
        with self.wlock:
            self.ser.write(data)

    def _drain(self):
        while not self.replies.empty():
            try:
                self.replies.get_nowait()
            except queue.Empty:
                break

    def _wait(self, want, timeout=1.5):
        end = time.monotonic() + timeout
        while True:
            rem = end - time.monotonic()
            if rem <= 0:
                break
            try:
                key, p = self.replies.get(timeout=max(0.01, rem))
            except queue.Empty:
                break
            if want(key, p):
                return key, p
        return None

    def poll_identity(self, timeout=1.2):
        self._drain()
        self._send(ubx.frame(ubx.MON_VER))
        if not self._wait(lambda k, p: k == ubx.MON_VER, timeout):
            return False
        self._send(ubx.frame(ubx.SEC_UNIQID))
        self._wait(lambda k, p: k == ubx.SEC_UNIQID, 0.8)
        return True

    def _valset(self, items, layers):
        """Send items in chunks; returns True only if every chunk was acknowledged."""
        for i in range(0, len(items), 48):
            self._drain()
            self._send(f9p_config.valset(items[i:i + 48], layers))
            r = self._wait(lambda k, p: k in (ubx.ACK_ACK, ubx.ACK_NAK) and bytes(p[:2]) == bytes(ubx.CFG_VALSET), 2.0)
            if not r or r[0] != ubx.ACK_ACK:
                return False
        return True

    def configure(self, rate_hz=5, persist=True):
        """Apply the test plan configuration and read it back. Returns (ok, list of report lines)."""
        layers = f9p_config.LAYER_RAM | ((f9p_config.LAYER_BBR | f9p_config.LAYER_FLASH) if persist else 0)
        lines = []
        items = f9p_config.plan_items(rate_hz, span=False, sys_mon=False)
        if not self._valset(items, layers):
            # some boards refuse the flash layer; the settings still work from RAM for this power cycle
            if persist and self._valset(items, f9p_config.LAYER_RAM):
                layers, persist = f9p_config.LAYER_RAM, False
                lines.append("The receiver refused to save to flash; settings applied to RAM only.")
            else:
                return False, ["The receiver rejected the configuration (no acknowledgement). Nothing is guaranteed to have changed."]
        lines.append(f"Applied {len(items)} settings: {f9p_config.describe(rate_hz)}.")
        for opt, note in (
            (f9p_config.span_items(), "MON-SPAN is not supported by this firmware; RF spectrum will not be logged."),
            (f9p_config.sys_items(), "MON-SYS is not supported by this firmware; receiver CPU/temperature will not be logged."),
        ):
            if self._valset(opt, layers):
                items += opt
            else:
                lines.append(note)
        got = {}
        names = [n for n, _ in items]
        for i in range(0, len(names), 48):
            self._drain()
            self._send(f9p_config.valget(names[i:i + 48]))
            r = self._wait(lambda k, p: k == ubx.CFG_VALGET, 2.0)
            if r:
                got.update(f9p_config.parse_valget(r[1]))
        bad = [f"{n}: wanted {v}, receiver reports {got.get(n, 'no answer')}" for n, v in items if got.get(n) != v]
        if bad:
            return False, lines + ["Read-back does not match:"] + bad
        lines.append(f"Read-back verified: all {len(items)} settings match." + (" Saved to receiver flash." if persist else " RAM only: lost at power-off."))
        with self.lock:
            self.live.rate_hz = rate_hz
            self.live.reset_session()
        self.meta_config = dict(rate_hz=rate_hz, config=f9p_config.describe(rate_hz), persisted=persist)
        return True, lines

    # ---- logging ----
    def start_log(self, folder, session, role, extra=None, organize=True, name=None):
        """Open a new log. With organize, files go to <folder>/<local date>/<session>/. `name` replaces
        the default <time>_<session>_<role>_<receiver id> file name."""
        if organize:
            folder = session_dir(folder, session)
        os.makedirs(folder, exist_ok=True)
        now = utc_now()
        uid = self.live.uid or "unknownID"
        base = os.path.join(folder, name or f"{now:%Y%m%d_%H%M%S}_{session}_{role}_{uid}")
        self.log_path = base + ".ubx"
        ver = self.live.ver or {}
        self.meta = dict(role=role, session=session, receiver_id=uid, firmware=ver.get("fw", ""), module=ver.get("module", ""),
                         start_utc=now.isoformat(), stop_utc=None, simulated=self.is_demo)
        self.meta.update(getattr(self, "meta_config", {}))
        self.meta.update(extra or {})
        self._write_meta()
        with self.lock:
            self.live.reset_session()
        now_m = time.monotonic()
        with self.flock:
            self.log_bytes, self.log_start = 0, now_m
            self._last_flush = self._last_sync = now_m
            self.logfile = open(self.log_path, "wb")
        self._send(ubx.frame(ubx.MON_VER))     # so the firmware version and receiver ID are on record inside the file
        self._send(ubx.frame(ubx.SEC_UNIQID))
        return self.log_path

    def _write_meta(self):
        # write-then-rename, so a power cut leaves the old sidecar or the new one, never half of one
        with self.flock:
            path = os.path.splitext(self.log_path)[0] + ".json"
            with open(path + ".tmp", "w") as f:
                json.dump(self.meta, f, indent=1)
                f.flush()
                os.fsync(f.fileno())
            os.replace(path + ".tmp", path)
            fsync_dir(path)

    def save_meta(self):
        """Record the counts so far in the sidecar, while the log stays open."""
        with self.lock:
            lv = self.live
            self.meta.update(epochs=lv.epochs, epoch_gaps=lv.gaps, missing_epochs=lv.missing, overruns=lv.overruns, bytes=self.log_bytes)
        self._write_meta()

    def rename_log(self, name):
        """Give the open log (and its sidecars) a new file name in the same folder. Writing carries on
        through the open handle. Returns the new .ubx path."""
        with self.flock:
            old = os.path.splitext(self.log_path)[0]
            new = os.path.join(os.path.dirname(old), name)
            for ext in (".ubx", ".json", "_fieldlog.csv"):
                if os.path.exists(old + ext):
                    os.replace(old + ext, new + ext)
            self.log_path = new + ".ubx"
            fsync_dir(self.log_path)
        return self.log_path

    def stop_log(self):
        with self.flock:
            f, self.logfile = self.logfile, None
            if f is None:
                return None
            try:
                f.flush()
                os.fsync(f.fileno())
            except OSError as e:
                if not self.error:
                    self.error = f"Cannot flush log file: {e}"
            try:
                f.close()
            except OSError:
                pass
        self.meta["stop_utc"] = utc_now().isoformat()
        try:
            self.save_meta()
        except OSError as e:
            if not self.error:
                self.error = f"Cannot write sidecar: {e}"
        return self.log_path

    @property
    def logging(self):
        return self.logfile is not None

    def add_field_note(self, t10="", heading="", wind="", note=""):
        if not self.log_path:
            return None
        path = os.path.splitext(self.log_path)[0] + "_fieldlog.csv"
        new = not os.path.exists(path)
        stamp = utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["time_utc", "seconds_for_10_blade_passes", "nacelle_heading_deg", "wind", "note"])
            w.writerow([stamp, t10, heading, wind, note])
        return stamp
