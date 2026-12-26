"""Logger entry point. Opens the GUI when there is a display; runs from the command line otherwise.

Headless example (Raspberry Pi at the reference site):
    python f9p_logger.py --headless --role reference --session main --duration 120
Field unit (started at boot by deploy/turbine-logger.service):
    python f9p_logger.py --field
"""
import argparse
import datetime as dt
import os
import signal
import socket
import sys
import time

DEFAULT_ROOT = os.path.join(os.path.expanduser("~"), "turbine_test_data")
FIELD_ROOT = os.path.join(os.path.expanduser("~"), "field_data")


def parse(argv=None):
    ap = argparse.ArgumentParser(description="F9P turbine test logger. With no options it opens the GUI.")
    ap.add_argument("--headless", action="store_true", help="run without a window (automatic when there is no display)")
    ap.add_argument("--field", action="store_true", help="field unit: wait for the receiver, record until power-off, "
                    "name the file from GPS time and this machine's name (role taken from the name)")
    ap.add_argument("--name", help="field unit name (default: this machine's hostname)")
    ap.add_argument("--no-set-clock", action="store_true", help="field unit: do not set the system clock from GPS time")
    ap.add_argument("--led", choices=["inverted", "normal"], default="inverted",
                    help="field unit: status LED polarity (default inverted: on Ubuntu 24.04 for the Pi 5 the kernel's 'off' lights the ACT LED)")
    ap.add_argument("--role", choices=["footprint", "reference"], help="which receiver this is (required headless)")
    ap.add_argument("--session", choices=["baseline", "main"], default="main")
    ap.add_argument("--port", default="auto", help="serial port, or 'auto' (default), or 'demo' for the simulated receiver")
    ap.add_argument("--baud", type=int, help="serial speed; default tries the common ones")
    ap.add_argument("--rate", type=int, default=5, choices=[1, 2, 5, 10], help="measurement rate in Hz (default 5)")
    ap.add_argument("--out", help=f"data folder (default {DEFAULT_ROOT}, or {FIELD_ROOT} with --field); files go to <out>/<date>/<session>/")
    ap.add_argument("--duration", type=float, help="stop after this many minutes; default runs until Ctrl+C")
    ap.add_argument("--no-configure", action="store_true", help="log whatever the receiver already sends")
    ap.add_argument("--no-flash", action="store_true", help="configure RAM only; do not save settings to receiver flash")
    ap.add_argument("--status-every", type=float, default=10.0, help="seconds between status lines (default 10)")
    ap.add_argument("--antenna-height", type=float, help="antenna height above ground (m)")
    ap.add_argument("--antenna", default="", help="antenna model / serial")
    g = ap.add_argument_group("turbine geometry (footprint receiver)")
    g.add_argument("--distance", type=float, help="distance to tower (m)")
    g.add_argument("--bearing", type=float, help="bearing to tower (deg from true north)")
    g.add_argument("--hub", type=float, help="hub height (m)")
    g.add_argument("--rotor", type=float, help="rotor diameter (m)")
    return ap, ap.parse_args(argv)


def has_display():
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


def say(text):
    try:
        print(time.strftime("%H:%M:%S ", time.gmtime()) + text, flush=True)
    except OSError:   # terminal gone (dropped SSH session); the log still has to be closed
        # send the rest to nowhere, or flushing at exit fails and changes the exit code
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())


def status_line(link):
    with link.lock:
        lv = link.live
        p = lv.pvt
        l1 = [v["L1"] for v in lv.cno.values() if "L1" in v]
        l2 = [v["L2"] for v in lv.cno.values() if "L2" in v]
        fix = {0: "no fix", 2: "2D", 3: "3D"}.get(p["fix"], str(p["fix"])) if p else "no PVT"
        nav = f"sats {p['numsv']:2d}  PDOP {p['pdop']:.2f}" if p else ""
        l1_s = f"{sum(l1) / len(l1):.1f}" if l1 else "-"
        l2_s = f"{sum(l2) / len(l2):.1f}" if l2 else "-"
        cno = f"C/N0 {l1_s}/{l2_s}" if (l1 or l2) else "C/N0 -"
        bad = lv.gaps or lv.overruns or lv.tx_errors
        health = f"GAPS {lv.gaps} ({lv.missing} epochs lost)  overruns {lv.overruns}" if bad else "no gaps"
        el = max(0, int(time.monotonic() - link.log_start)) if link.log_start is not None else 0
        return (f"{el // 3600:d}:{el % 3600 // 60:02d}:{el % 60:02d}  {fix}  {nav}  {cno}  "
                f"epochs {lv.epochs}  {health}  {link.log_bytes / 1e6:.1f} MB")


def run(a):
    """Headless logging session. Returns a process exit code."""
    from .link import DEMO_PORTS, ReceiverLink, auto_port
    if not a.role:
        print("error: --role footprint|reference is required in headless mode", file=sys.stderr)
        return 2
    port = a.port
    if port == "demo":
        port = next(name for name, fp in DEMO_PORTS.items() if fp == (a.role == "footprint"))
    elif port == "auto":
        port, msg = auto_port()
        say(msg)
        if not port:
            return 2
    link = ReceiverLink()
    stop = {"flag": False}

    def on_signal(signum, _frame):
        stop["flag"] = True
    signal.signal(signal.SIGINT, on_signal)
    signal.signal(signal.SIGTERM, on_signal)
    # a dropped SSH session closes the files cleanly; under nohup (SIGHUP ignored) it keeps recording
    if hasattr(signal, "SIGHUP") and signal.getsignal(signal.SIGHUP) != signal.SIG_IGN:
        signal.signal(signal.SIGHUP, on_signal)

    try:
        ok, msg = link.open(port, a.baud)
    except Exception as e:
        say(f"Cannot open {port}: {e}")
        return 2
    say(msg)
    if not ok:
        link.close()
        return 2
    code = 0
    try:
        if not a.no_configure:
            ok, lines = link.configure(a.rate, persist=not a.no_flash)
            for line in lines:
                say(line)
            if not ok:
                say("Configuration failed; not logging.")
                return 3
        extra = {}
        for key, val in (("antenna_height_m", a.antenna_height), ("antenna", a.antenna), ("distance_to_tower_m", a.distance),
                         ("bearing_to_tower_deg", a.bearing), ("hub_height_m", a.hub), ("rotor_diameter_m", a.rotor)):
            if val not in (None, ""):
                extra[key] = val
        path = link.start_log(a.out, a.session, a.role, extra)
        say(f"Logging to {path}")
        say("Stop with Ctrl+C" + (f", or automatically after {a.duration:g} minutes" if a.duration else ""))
        t_start = time.monotonic()
        end = t_start + a.duration * 60 if a.duration else None
        next_status = t_start + min(a.status_every, 5)
        while not stop["flag"]:
            time.sleep(0.2)
            now = time.monotonic()
            if link.error:
                say(f"ERROR: {link.error}")
                code = 4
                break
            if not link.running:
                say("ERROR: receiver link stopped")
                code = 4
                break
            with link.lock:
                last_rx = link.live.last_rx
            if now - last_rx > 10 and now - t_start > 10:
                say("ERROR: no data from the receiver for 10 seconds")
                code = 4
                break
            if end and now >= end:
                say("Duration reached.")
                break
            if now >= next_status:
                say(status_line(link))
                next_status = now + a.status_every
    finally:
        path = link.stop_log()
        if path:
            say(status_line(link))
            say(f"File closed: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
            with link.lock:
                if link.live.gaps or link.live.overruns:
                    say(f"WARNING: {link.live.gaps} gap(s), {link.live.missing} epochs lost, {link.live.overruns} overruns")
                    code = code or 1
        link.close()
    return code


class Led:
    """The Pi's green activity LED as a status light: slow blink waiting, steady recording with a fix,
    fast blink error. Uses the kernel's timer trigger, which deploy/led-setup.sh hands to the service
    user. Does nothing where there is no such LED (laptops, tests).

    `inverted`: on Ubuntu 24.04 for the Pi 5 the ACT LED lights when the kernel turns it off, so the lit
    and dark times are swapped. Steady is then "never on" in kernel terms (delay_on 0), which stays lit."""
    BLINK = {"wait": (1000, 1000), "ok": (1000, 0), "error": (100, 100)}   # (lit ms, dark ms); dark 0 = steady

    def __init__(self, path=None, inverted=True):
        if path is None:
            path = "/sys/class/leds/ACT" if os.path.isdir("/sys/class/leds/ACT") else "/sys/class/leds/led0"
        self.path, self.state, self.inverted = path, None, inverted

    def set(self, state):
        if state == self.state:
            return
        self.state = state
        lit, dark = self.BLINK[state]
        on, off = (dark, lit) if self.inverted else (lit, dark)
        for name, val in (("delay_on", on), ("delay_off", off)):
            try:
                with open(os.path.join(self.path, name), "w") as f:
                    f.write(str(val))
            except OSError:
                pass


def gps_utc(pvt):
    """UTC time of a NAV-PVT message, or None until the receiver has fully resolved date and time."""
    if not pvt or pvt["valid"] & 7 != 7:   # validDate, validTime, fullyResolved
        return None
    try:
        t = dt.datetime(pvt["year"], pvt["month"], pvt["day"], pvt["hour"], pvt["min"], min(pvt["sec"], 59), tzinfo=dt.timezone.utc)
    except ValueError:
        return None
    return t + dt.timedelta(microseconds=pvt["nano"] / 1000)


def next_collect(root):
    """Collect number for this run, kept in <root>/.collect_count so names never repeat across boots."""
    path = os.path.join(root, ".collect_count")
    try:
        with open(path) as f:
            n = int(f.read().strip()) + 1
    except (OSError, ValueError):
        n = 1
    from .link import fsync_dir
    with open(path + ".tmp", "w") as f:
        f.write(f"{n}\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(path + ".tmp", path)
    fsync_dir(path)
    return n


def field(a):
    """Field unit: one collect per power-on. Returns a process exit code (systemd restarts on non-zero)."""
    from .link import DEMO_PORTS, ReceiverLink, auto_port
    led = Led(inverted=a.led == "inverted")
    led.set("wait")
    host = a.name or socket.gethostname()
    role = a.role or next((r for r in ("footprint", "reference") if r in host), None)
    if not role:
        say(f"error: the name {host!r} contains neither 'footprint' nor 'reference'; rename the unit or pass --role")
        led.set("error")
        return 2
    root = a.out or FIELD_ROOT
    os.makedirs(root, exist_ok=True)
    for name in os.listdir(root):   # half-written sidecar updates from a power cut; the .json beside each is intact
        if name.endswith(".tmp"):
            os.remove(os.path.join(root, name))
    stop = {"flag": False}

    def on_signal(signum, _frame):
        stop["flag"] = True
    for sig in ("SIGINT", "SIGTERM", "SIGHUP"):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), on_signal)

    say(f"Field unit {host}, role {role}, data in {root}")
    port, told = None, None
    while not stop["flag"]:
        if a.port == "demo":
            port = next(name for name, fp in DEMO_PORTS.items() if fp == (role == "footprint"))
        elif a.port != "auto":
            port = a.port if os.path.exists(a.port) else None
            msg = f"Waiting for {a.port}"
        else:
            port, msg = auto_port()
        if port:
            break
        if msg != told:
            say(msg + " (checking every 2 s)")
            told = msg
        time.sleep(2)
    if not port:
        return 0
    link = ReceiverLink()
    try:
        ok, msg = link.open(port, a.baud)
    except Exception as e:
        ok, msg = False, f"Cannot open {port}: {e}"
    say(msg)
    if not ok:
        link.close()
        led.set("error")
        return 2
    code = 0
    try:
        if not a.no_configure:
            ok, lines = link.configure(a.rate, persist=False)   # RAM only: no flash wear from a write every boot
            for line in lines:
                say(line)
            if not ok:
                led.set("error")
                return 3
        n = next_collect(root)
        uid = link.live.uid or "unknownID"
        path = link.start_log(root, "field", role, dict(unit=host, collect=n, start_utc_source="unit clock, not yet checked against GPS"),
                              organize=False, name=f"{host}_c{n:04d}")
        say(f"Collect {n}: logging to {path}; renamed from GPS time once the receiver has it")
        t_start = time.monotonic()
        end = t_start + a.duration * 60 if a.duration else None
        named, next_meta, next_status = False, t_start + 60, t_start + min(a.status_every, 5)
        while not stop["flag"]:
            time.sleep(0.2)
            now = time.monotonic()
            if link.error or not link.running:
                say(f"ERROR: {link.error or 'receiver link stopped'}")
                code = 4
                break
            with link.lock:
                last_rx = link.live.last_rx
                pvt = link.live.pvt
            if now - last_rx > 10 and now - t_start > 10:
                say("ERROR: no data from the receiver for 10 seconds")
                code = 4
                break
            utc = gps_utc(pvt)
            if utc and not named:
                start = utc - dt.timedelta(seconds=now - t_start)
                link.meta.update(start_utc=start.isoformat(), start_utc_source="GPS time minus time since the log opened")
                path = link.rename_log(f"{start:%Y%m%d_%H%M%S}_{host}_c{n:04d}_{uid}")
                link.save_meta()
                named = True
                say(f"GPS time acquired; collect {n} is now {path}")
                if not (a.no_set_clock or link.is_demo) and abs(time.time() - utc.timestamp()) > 2:
                    try:
                        time.clock_settime(time.CLOCK_REALTIME, utc.timestamp())
                        say(f"System clock set from GPS to {utc:%Y-%m-%d %H:%M:%S} UTC")
                    except (OSError, AttributeError) as e:
                        say(f"Could not set the system clock ({e}); file names still use GPS time")
            led.set("ok" if pvt and pvt["fix"] in (2, 3, 4) and pvt["flags"] & 1 else "wait")
            if now >= next_meta:
                link.save_meta()
                next_meta = now + 60
            if end and now >= end:
                say("Duration reached.")
                break
            if now >= next_status:
                say(status_line(link))
                next_status = now + a.status_every
    finally:
        path = link.stop_log()
        if path:
            say(f"File closed: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
        link.close()
    if code:
        led.set("error")   # the kernel keeps blinking after we exit, until systemd restarts us
    return code


def main(argv=None):
    ap, a = parse(argv)
    if a.field:
        return field(a)
    a.out = a.out or DEFAULT_ROOT
    if not a.headless and has_display():
        try:
            from .logger_gui import main as gui_main
        except ImportError as e:   # no tkinter / matplotlib on this machine
            print(f"GUI not available ({e}); running headless.", file=sys.stderr)
        else:
            return gui_main()
    elif not a.headless:
        print("No display found; running headless.", file=sys.stderr)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
