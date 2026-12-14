"""Logger entry point. Opens the GUI when there is a display; runs from the command line otherwise.

Headless example (Raspberry Pi at the reference site):
    python f9p_logger.py --headless --role reference --session main --duration 120
"""
import argparse
import os
import signal
import sys
import time

DEFAULT_ROOT = os.path.join(os.path.expanduser("~"), "turbine_test_data")


def parse(argv=None):
    ap = argparse.ArgumentParser(description="F9P turbine test logger. With no options it opens the GUI.")
    ap.add_argument("--headless", action="store_true", help="run without a window (automatic when there is no display)")
    ap.add_argument("--role", choices=["footprint", "reference"], help="which receiver this is (required headless)")
    ap.add_argument("--session", choices=["baseline", "main"], default="main")
    ap.add_argument("--port", default="auto", help="serial port, or 'auto' (default), or 'demo' for the simulated receiver")
    ap.add_argument("--baud", type=int, help="serial speed; default tries the common ones")
    ap.add_argument("--rate", type=int, default=5, choices=[1, 2, 5, 10], help="measurement rate in Hz (default 5)")
    ap.add_argument("--out", default=DEFAULT_ROOT, help=f"data folder (default {DEFAULT_ROOT}); files go to <out>/<date>/<session>/")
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
        cno = f"C/N0 {sum(l1) / len(l1):.1f}/{sum(l2) / len(l2):.1f}" if l1 and l2 else "C/N0 -"
        bad = lv.gaps or lv.overruns or lv.tx_errors
        health = f"GAPS {lv.gaps} ({lv.missing} epochs lost)  overruns {lv.overruns}" if bad else "no gaps"
        el = int(time.time() - link.log_start)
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
        end = time.time() + a.duration * 60 if a.duration else None
        next_status = time.time() + min(a.status_every, 5)
        while not stop["flag"]:
            time.sleep(0.2)
            now = time.time()
            if link.error:
                say(f"ERROR: {link.error}")
                code = 4
                break
            if not link.running:
                say("ERROR: receiver link stopped")
                code = 4
                break
            if now - link.live.last_rx > 10 and now - link.log_start > 10:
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


def main(argv=None):
    ap, a = parse(argv)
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
