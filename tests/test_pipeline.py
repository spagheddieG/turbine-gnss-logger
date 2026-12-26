"""End-to-end checks against the simulated receiver. Run: python -m unittest discover tests"""
import contextlib
import glob
import io
import json
import os
import re
import signal
import struct
import subprocess
import sys
import shutil
import tempfile
import time
import unittest
import unittest.mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from turbine_gnss import analysis, f9p_config, report, simulator, ubx
from turbine_gnss.geom import Turbine, enu_to_llh
from turbine_gnss.link import ReceiverLink


class Framing(unittest.TestCase):
    def test_known_frame(self):
        # MON-VER poll, as documented by u-blox
        self.assertEqual(ubx.frame(ubx.MON_VER), bytes.fromhex("b5620a0400000e34"))

    def test_stream_resyncs(self):
        s = ubx.UbxStream()
        good = ubx.frame(ubx.ACK_ACK, b"\x06\x8a")
        bad = bytearray(good)
        bad[-1] ^= 0xFF
        got = s.feed(b"$GNGGA,junk\r\n" + good[:5]) + s.feed(good[5:] + bytes(bad) + good)
        self.assertEqual([k for k, _ in got], [ubx.ACK_ACK, ubx.ACK_ACK])
        self.assertEqual(s.bad_checksums, 1)
        self.assertTrue(s.nmea_seen)

    def test_valset_roundtrip(self):
        items = f9p_config.plan_items(5)
        payload = f9p_config.valset(items)[6:-2]
        self.assertEqual(f9p_config.parse_valget(payload), dict(items))
        self.assertEqual(dict(items)["CFG_RATE_MEAS"], 200)
        self.assertEqual(dict(items)["CFG_MSGOUT_UBX_NAV_SAT_USB"], 5)

    def test_mon_rates_count_seconds(self):
        # the F9P paces MON messages in seconds, not epochs: at 5 Hz a rate of 5 gave one MON-RF every 5 s
        for hz in (1, 5, 10):
            items = dict(f9p_config.plan_items(hz))
            self.assertEqual(items["CFG_MSGOUT_UBX_MON_RF_USB"], 1)
            self.assertEqual(items["CFG_MSGOUT_UBX_MON_COMMS_USB"], 1)
            self.assertEqual(items["CFG_MSGOUT_UBX_MON_SPAN_USB"], 10)
            self.assertEqual(items["CFG_MSGOUT_UBX_MON_SYS_USB"], 10)
            self.assertEqual(items["CFG_MSGOUT_UBX_NAV_STATUS_USB"], hz)
            self.assertEqual(items["CFG_MSGOUT_UBX_NAV_COV_USB"], hz)
            self.assertEqual(items["CFG_UART1OUTPROT_UBX"], 0)
            self.assertEqual(items["CFG_USBOUTPROT_UBX"], 1)


class Slips(unittest.TestCase):
    def test_lock_reset_counts_once(self):
        n = 50
        lock = np.minimum(np.arange(n) * 200, 64500)
        lock[30:] = np.arange(n - 30) * 200  # one reset
        raw = dict(tk=np.arange(n) * 200, gnss=np.zeros(n, "u1"), sv=np.ones(n, "u1"), sig=np.zeros(n, "u1"), lock=lock)
        self.assertEqual(int(analysis.find_slips(raw).sum()), 1)

    def test_long_gap_is_not_a_slip(self):
        tk = np.r_[np.arange(10) * 200, 60000 + np.arange(10) * 200]
        lock = np.r_[np.arange(10) * 200 + 5000, np.arange(10) * 200]
        raw = dict(tk=tk, gnss=np.zeros(20, "u1"), sv=np.ones(20, "u1"), sig=np.zeros(20, "u1"), lock=lock)
        self.assertEqual(int(analysis.find_slips(raw).sum()), 0)


    def test_lock_lost_soon_after_locking_is_counted(self):
        # tracked for 0.4 s, gone for 5 s, back with a longer lock time than it left with; then gone for 30 s
        tk = np.array([0, 200, 400, 5400, 5600, 35600])
        raw = dict(tk=tk, gnss=np.zeros(6, "u1"), sv=np.ones(6, "u1"), sig=np.zeros(6, "u1"), lock=np.array([200, 400, 600, 1000, 1200, 2000]))
        self.assertEqual(list(np.flatnonzero(analysis.find_slips(raw))), [3])
        self.assertEqual(list(np.flatnonzero(analysis.find_slips(raw, analysis.SLIP_MS, analysis.LOSS_MS))), [5])
        raw["lock"] = np.array([5000, 5200, 5400, 10400, 10600, 40600])   # samples missing, lock held throughout
        self.assertEqual(int(analysis.find_slips(raw, 0, analysis.LOSS_MS).sum()), 0)
        raw["lock"] = np.zeros(6, int)                                    # never locked: nothing to lose
        self.assertEqual(int(analysis.find_slips(raw, 0, analysis.LOSS_MS).sum()), 0)


class SignalTypes(unittest.TestCase):
    def test_type_without_carrier_phase_is_left_out(self):
        import types
        gnss, sig = np.array([0, 0, 3, 3], "u1"), np.array([0, 0, 2, 2], "u1")
        ds = types.SimpleNamespace(raw=dict(gnss=gnss, sig=sig, band=np.array([0, 0, 1, 1]), trk=np.array([1, 7, 1, 1], "u1")),
                                   sig=dict(gnss=gnss, sig=sig, band=np.array([0, 0, 1, 1])))
        self.assertEqual(analysis._drop_code_only(ds), {(3, 2): 2})
        self.assertEqual(list(ds.raw["band"]), [0, 0, -1, -1])   # one valid phase keeps the whole type
        self.assertEqual(list(ds.sig["band"]), [0, 0, -1, -1])


class Movement(unittest.TestCase):
    def test_carried_antenna_is_flagged_with_the_still_stretch(self):
        import types
        n = 20 * 60
        east = np.where(np.arange(n) < 150, 50.0, 0.0) + np.random.default_rng(1).normal(0, 1, n)   # carried until 2:30
        lat, lon, h = enu_to_llh(east, np.zeros(n), np.zeros(n), simulator.ORIGIN)
        pvt = dict(tk=np.arange(n) * 1000, lat=lat, lon=lon, h=h, fix=np.full(n, 3), flags=np.ones(n), hacc=np.full(n, 0.5))
        mv = analysis.movement(types.SimpleNamespace(pvt=pvt))
        self.assertAlmostEqual(mv["max_m"], 50, delta=2)
        self.assertEqual((mv["start"], mv["stop"]), (240000, (n - 1) * 1000))   # the minute after the move is left out too
        pvt["lat"], pvt["lon"], pvt["h"] = enu_to_llh(east * (east < 25), np.zeros(n), np.zeros(n), simulator.ORIGIN)
        self.assertIsNone(analysis.movement(types.SimpleNamespace(pvt=pvt)))


class Gaps(unittest.TestCase):
    def test_time_acquisition_jump_is_not_a_gap(self):
        link = ReceiverLink()
        # (iTOW ms, NAV-PVT valid flags): cold start as seen on a real F9P, then one real missed epoch
        for itow, valid in [(400, 0xF0), (600, 0xF0), (161641310, 0xF6), (161647400, 0xF7), (161647600, 0xF7),
                            (161648000, 0xF7)]:
            f = [0] * len(struct.unpack(ubx.PVT_FMT, bytes(92)))
            f[0], f[7], f[29] = itow, valid, bytes(4)
            link._handle(ubx.NAV_PVT, struct.pack(ubx.PVT_FMT, *f), 0.0)
        self.assertEqual((link.live.epochs, link.live.gaps, link.live.missing), (6, 1, 1))


class BadFixes(unittest.TestCase):
    def test_rejected_fixes_do_not_count_as_position_error(self):
        with tempfile.TemporaryDirectory() as d:
            ds = analysis.load_ubx(simulator.write_demo(d, minutes=2, baseline_minutes=1)["footprint"])
        before = analysis.metrics(ds)[0]
        ds.pvt["lat"][:20] += 0.01     # about 1 km off, fix type still 3D
        ds.pvt["flags"][:20] = 0       # but not gnssFixOK
        after = analysis.metrics(ds)[0]
        self.assertAlmostEqual(after["h_rms"], before["h_rms"], delta=0.2)

    def test_no_fix_epochs_do_not_inflate_accuracy_or_pdop(self):
        with tempfile.TemporaryDirectory() as d:
            ds = analysis.load_ubx(simulator.write_demo(d, minutes=2, baseline_minutes=1)["footprint"])
        before = analysis.metrics(ds)[0]
        ds.pvt["fix"][:20] = 0          # what a real F9P reports before its first fix
        ds.pvt["flags"][:20] = 0
        ds.pvt["hacc"][:20] = 4294967.295
        ds.pvt["vacc"][:20] = 4294967.295
        ds.pvt["pdop"][:20] = 99.99
        after = analysis.metrics(ds)[0]
        for k in ("hacc", "vacc", "pdop"):
            self.assertAlmostEqual(after[k], before[k], delta=0.1 * before[k] + 0.01, msg=k)


class Geometry(unittest.TestCase):
    def test_masks(self):
        t = Turbine(80, 180, 90, 110)
        rotor, tower = t.masks([180, 180, 0, 180], [t.hub_el, 10, 45, 80])
        self.assertEqual(rotor.tolist(), [True, False, False, False])
        self.assertEqual(tower.tolist(), [False, True, False, False])


class Logger(unittest.TestCase):
    def test_connect_configure_log(self):
        link = ReceiverLink()
        ok, msg = link.open("DEMO: simulated receiver (footprint)")
        self.assertTrue(ok, msg)
        ok, lines = link.configure(5, persist=False)
        self.assertTrue(ok, lines)
        with tempfile.TemporaryDirectory() as d:
            path = link.start_log(d, "main", "footprint")
            time.sleep(3)
            link.add_field_note("15.4", "200", "SSW", "test")
            link.stop_log()
            link.close()
            ds = analysis.load_ubx(path)
            self.assertGreater(len(ds.epochs), 8)
            self.assertEqual(ds.rate_hz, 5)
            self.assertEqual(ds.ver["fw"], "HPG 1.32")
            self.assertEqual(len(ds.fieldlog), 1)
            with open(path[:-4] + ".json") as fh:
                self.assertEqual(json.load(fh)["epoch_gaps"], 0)


class Headless(unittest.TestCase):
    def test_headless_run_and_folder_layout(self):
        import datetime
        import shutil
        from turbine_gnss import headless, report_gui
        with tempfile.TemporaryDirectory() as d:
            _, args = headless.parse(["--headless", "--role", "reference", "--port", "demo", "--out", d,
                                      "--duration", "0.05", "--no-flash", "--antenna-height", "1.5"])
            self.assertEqual(headless.run(args), 0)
            day = os.path.join(d, datetime.datetime.now().strftime("%Y-%m-%d"))
            files = sorted(os.listdir(os.path.join(day, "main")))
            self.assertEqual([f.rsplit(".", 1)[1] for f in files], ["json", "ubx"])
            self.assertIn("_main_reference_", files[0])
            with open(os.path.join(day, "main", files[0])) as fh:
                meta = json.load(fh)
            self.assertEqual((meta["role"], meta["antenna_height_m"], meta["persisted"]), ("reference", 1.5, False))
            # the report tool finds files in the dated layout and puts the report beside the session folders
            fake = os.path.join(day, "main", files[1].replace("reference", "footprint"))
            shutil.copy(os.path.join(day, "main", files[1]), fake)
            found = report_gui.find_in_folder(d)
            self.assertEqual(found["footprint"], fake)
            self.assertTrue(found["reference"].endswith(files[1]))
            self.assertEqual(report_gui.default_out(fake), os.path.join(day, "report"))

    @unittest.skipUnless(hasattr(signal, "SIGHUP"), "no SIGHUP on this platform")
    def test_hangup_closes_the_session(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.Popen([sys.executable, "f9p_logger.py", "--headless", "--role", "reference", "--port", "demo",
                                  "--out", d, "--no-flash"], cwd=root, stdout=subprocess.PIPE, text=True)
            self.addCleanup(p.kill)
            for line in p.stdout:
                if "Stop with Ctrl+C" in line:
                    break
            time.sleep(1)
            p.stdout.close()                  # the terminal goes away...
            p.send_signal(signal.SIGHUP)      # ...and the shell hangs up
            self.assertEqual(p.wait(15), 0)
            with open(glob.glob(os.path.join(d, "*", "main", "*.json"))[0]) as fh:
                self.assertIsNotNone(json.load(fh)["stop_utc"])

    def test_role_is_required(self):
        from turbine_gnss import headless
        _, args = headless.parse(["--headless", "--port", "demo"])
        self.assertEqual(headless.run(args), 2)


class Report(unittest.TestCase):
    def test_simulated_test_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            p = simulator.write_demo(d, minutes=6, baseline_minutes=3)
            with open(p["site"]) as fh:
                site = json.load(fh)
            out = report.run(p["footprint"], p["reference"], site, os.path.join(d, "report"),
                             p["baseline_footprint"], p["baseline_reference"], progress=lambda m: None)
            for fmt in ("html", "docx", "pdf"):
                self.assertGreater(os.path.getsize(out[fmt]), 20000, fmt)
            with open(out["metrics"]) as fh:
                m = json.load(fh)
            f, r = m["footprint"], m["reference"]
            # the simulator degrades the footprint site; the analysis must see it
            self.assertGreater(f["slips_L1"] + f["slips_L2"], r["slips_L1"] + r["slips_L2"])
            self.assertLess(f["cno_rotor_L1"], r["cno_rotor_L1"] - 0.8)
            self.assertGreater(f["mp_rotor_L1"], 1.5 * r["mp_rotor_L1"])
            self.assertAlmostEqual(r["mp_L1"], 0.46, delta=0.08)   # simulator's multipath level, recovered from MP1
            self.assertAlmostEqual(m["blade"]["peak_hz"], 0.65, delta=0.06)
            self.assertGreater(m["blade"]["ratio"], 8)
            self.assertLess(m["pair"]["mcno_rotor_L1"], m["pair"]["mcno_clear_L1"] - 0.5)
            self.assertGreater(m["pair"]["avail_L1"], 50.0)
            self.assertGreater(f["prres_L1"], 0.0)
            self.assertGreater(f["cov_e"], 0.0)
            self.assertGreater(f["cpu_max"], 0.0)
            self.assertEqual(f["spoof_max"], 1.0)
            figs = os.path.join(d, "report", "figures")
            self.assertEqual(len(glob.glob(os.path.join(figs, "fig*.png"))), 6)
            self.assertEqual(len(glob.glob(os.path.join(figs, "delta_*.png"))), 9)   # footprint minus reference
            for role in ("footprint", "reference"):   # each receiver on its own
                self.assertEqual(len(glob.glob(os.path.join(figs, f"{role}_*.png"))), 12, role)
            with open(out["html"], encoding="utf-8") as fh:
                html = fh.read()
            parts = [html.index(f">Part {n}. ") for n in range(1, 7)]
            self.assertEqual(parts, sorted(parts))             # overview, footprint, reference, differences, assessment, method
            self.assertNotIn("attributed to the site", html)    # evidence only: no verdicts
            # the reference file was written with three epochs missing
            rf = analysis.load_ubx(p["reference"])
            t0, t1 = analysis.common_window(analysis.load_ubx(p["footprint"]), rf)
            integ = analysis.integrity(rf, t0, t1)
            self.assertEqual(integ["expected"] - integ["logged"], 3)
            self.assertEqual([n for _, n in integ["gaps"]], [3])


class QuietData(unittest.TestCase):
    def test_no_effect_found_is_not_blamed_on_a_turbine(self):
        with tempfile.TemporaryDirectory() as d:
            # the baseline pair sits away from the turbine, and 25 s is too short for any multipath arc
            p = simulator.write_demo(d, minutes=2, baseline_minutes=25 / 60)
            out = report.run(p["baseline_footprint"], p["baseline_reference"], {}, os.path.join(d, "report"),
                             formats=("html",), progress=lambda m: None)
            with open(out["html"], encoding="utf-8") as fh:
                html = fh.read()
        self.assertNotRegex(re.sub(r"data:[^\"']*", "", html), r"\bnan\b")   # embedded images are not text
        self.assertNotIn("(Figure 3)", html)
        self.assertNotIn("attributed to the turbine on three grounds", html)
        self.assertIn("no effect is attributed to the turbine", html)


class SingleReceiver(unittest.TestCase):
    def test_one_file_gives_a_single_receiver_report(self):
        from turbine_gnss import report_gui
        with tempfile.TemporaryDirectory() as d:
            p = simulator.write_demo(d, minutes=4, baseline_minutes=1)   # the reference drops epochs 1000 to 1002
            out_dir = os.path.join(d, "report")
            with contextlib.redirect_stdout(io.StringIO()):
                report_gui.main(["--reference", p["reference"], "--out", out_dir])   # every format: each writer must cope with a report that has no parts
            with open(glob.glob(os.path.join(out_dir, "gnss_single_report_*.html"))[0], encoding="utf-8") as fh:
                html = fh.read()
            with open(os.path.join(out_dir, "metrics.json")) as fh:
                m = json.load(fh)
            self.assertEqual(len(glob.glob(os.path.join(out_dir, "figures", "rx_*.png"))), 12)
        text = re.sub(r"data:[^\"']*", "", html)
        self.assertIn("One receiver only", text)
        self.assertNotIn("Footprint", text)             # nothing presented as a comparison
        self.assertNotIn("attributed", text)
        self.assertNotRegex(text, r"\bnan\b")
        self.assertNotIn("<td>LOW</td>", text)           # the simulator logs every message at its configured rate
        self.assertGreater(m["messages"]["RXM-RAWX"], 800)
        self.assertEqual(m["integrity"]["gaps"], 1)
        self.assertEqual(m["integrity"]["expected"] - m["integrity"]["logged"], 3)

    def test_single_receiver_uses_matching_role_from_site_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = simulator.write_demo(d, minutes=2, baseline_minutes=1)
            site = dict(
                footprint=dict(reference_llh=[41.91, -93.50, 300.0]),  # ~1.1 km away from simulator origin
                reference=dict(reference_llh=list(simulator.ORIGIN)),
            )
            out = report.run_single(p["reference"], site, os.path.join(d, "report"), formats=("html",), progress=lambda m: None)
            with open(out["metrics"]) as fh:
                m = json.load(fh)["receiver"]
            self.assertFalse(m["ref_is_mean"])
            self.assertLess(m["h_rms"], 5.0)


class Direction(unittest.TestCase):
    def test_low_signals_are_split_by_compass_quadrant(self):
        import types
        az = np.array([350.0, 10.0, 90.0, 180.0, 180.0])
        el = np.array([10.0, 10.0, 10.0, 10.0, 45.0])   # the last one is too high to count
        ds = types.SimpleNamespace(raw=dict(az=az, el=el, band=np.zeros(5, int), cno=np.array([30.0, 32.0, 40.0, 42.0, 50.0])))
        arr = dict(sky=np.ones(5, bool), slip=np.array([True, True, False, False, True]))
        rows = report._direction_rows(ds, arr)
        self.assertEqual(rows[0], ("North", "31.0", "2", "n/a", "n/a"))
        self.assertEqual(rows[2], ("South", "42.0", "0", "n/a", "n/a"))


class Place(unittest.TestCase):
    def test_nearest_city(self):
        from turbine_gnss.geom import nearest_city
        self.assertEqual(nearest_city(40.061, -82.999), "Columbus, Ohio (about 11 km north of the center)")
        self.assertTrue(nearest_city(0, 0).startswith("none"))   # never name a city that is far away


class FieldUnit(unittest.TestCase):
    def run_field(self, root, name, minutes=0.05):
        from turbine_gnss import headless
        with contextlib.redirect_stdout(io.StringIO()):
            return headless.main(["--field", "--name", name, "--port", "demo", "--duration", str(minutes), "--out", root, "--status-every", "60"])

    def test_each_run_is_a_new_collect_named_from_gps_time(self):
        with tempfile.TemporaryDirectory() as d:
            open(os.path.join(d, "old.json.tmp"), "w").close()   # left by a power cut mid-update
            self.assertEqual(self.run_field(d, "turbine-footprint"), 0)
            self.assertEqual(self.run_field(d, "turbine-footprint"), 0)
            ubxs = sorted(os.path.basename(p) for p in glob.glob(os.path.join(d, "*.ubx")))
            self.assertEqual(len(ubxs), 2)
            for n, name in enumerate(ubxs, start=1):
                self.assertRegex(name, rf"^\d{{8}}_\d{{6}}_turbine-footprint_c{n:04d}_[0-9A-F]+\.ubx$")
                with open(os.path.join(d, name[:-4] + ".json")) as fh:
                    meta = json.load(fh)
                self.assertEqual((meta["role"], meta["collect"], meta["unit"]), ("footprint", n, "turbine-footprint"))
                self.assertIn("GPS", meta["start_utc_source"])
                self.assertGreater(meta["epochs"], 0)
                self.assertTrue(meta["stop_utc"])
            with open(os.path.join(d, ".collect_count")) as fh:
                self.assertEqual(fh.read().strip(), "2")
            self.assertEqual(glob.glob(os.path.join(d, "*.tmp")), [])

    def test_role_comes_from_the_unit_name(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_field(d, "turbine-reference"), 0)
            with open(glob.glob(os.path.join(d, "*.json"))[0]) as fh:
                self.assertEqual(json.load(fh)["role"], "reference")
            self.assertEqual(self.run_field(d, "turbine-pi"), 2)   # neither role in the name: refuse

    def test_led_steady_on_an_inverted_led_is_never_on_in_kernel_terms(self):
        from turbine_gnss.headless import Led
        with tempfile.TemporaryDirectory() as d:
            def read():
                vals = []
                for f in ("delay_on", "delay_off"):
                    with open(os.path.join(d, f)) as fh:
                        vals.append(int(fh.read()))
                return tuple(vals)
            Led(d, inverted=True).set("ok")
            self.assertEqual(read(), (0, 1000))     # kernel off all the time: lit on the Pi 5 under Ubuntu
            Led(d, inverted=False).set("ok")
            self.assertEqual(read(), (1000, 0))
            Led(d, inverted=True).set("wait")
            self.assertEqual(read(), (1000, 1000))

    def test_no_name_until_time_is_fully_resolved(self):
        from turbine_gnss.headless import gps_utc
        pvt = dict(valid=0x03, year=2026, month=12, day=16, hour=14, min=5, sec=7, nano=250000000)
        self.assertIsNone(gps_utc(pvt))   # date and time valid but not fully resolved
        pvt["valid"] = 0x07
        self.assertEqual(gps_utc(pvt).isoformat(), "2026-12-16T14:05:07.250000+00:00")

    def test_killed_mid_collect_leaves_readable_files(self):
        # what a pulled plug does to the process (the page cache is covered by fsync every 5 s)
        with tempfile.TemporaryDirectory() as d:
            proc = subprocess.Popen([sys.executable, "f9p_logger.py", "--field", "--name", "turbine-footprint", "--port", "demo", "--out", d],
                                    cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.time() + 20
                while time.time() < deadline and not glob.glob(os.path.join(d, "2*_c0001_*.ubx")):
                    time.sleep(0.2)
                time.sleep(3)
            finally:
                proc.kill()
                proc.wait()
            ubx_path = glob.glob(os.path.join(d, "2*_c0001_*.ubx"))[0]
            with open(ubx_path[:-4] + ".json") as fh:
                meta = json.load(fh)   # whole and parseable
            self.assertIsNone(meta["stop_utc"])
            self.assertGreater(len(analysis.load_ubx(ubx_path).epochs), 5)


class Windows(unittest.TestCase):
    def test_window_cuts_a_session_out_of_a_long_recording(self):
        import datetime as dt
        with tempfile.TemporaryDirectory() as d:
            p = simulator.write_demo(d, minutes=4, baseline_minutes=1)
            ds = analysis.load_ubx(p["reference"])
            start = ds.utc(ds.raw["tk"].min()) + dt.timedelta(seconds=30)
            out = report.run_single(p["reference"], {}, os.path.join(d, "r"), ("html",), lambda m: None,
                                    window=(start, start + dt.timedelta(minutes=1)))
            with open(out["metrics"]) as fh:
                m = json.load(fh)
            self.assertEqual(m["integrity"]["expected"], 301)   # 60 s at 5 Hz, both ends included
            with self.assertRaises(ValueError):
                report.run_single(p["reference"], {}, os.path.join(d, "r"), ("html",), lambda m: None,
                                  window=(start + dt.timedelta(days=1), start + dt.timedelta(days=1, minutes=1)))

    def test_trim_recomputes_span_mean(self):
        with tempfile.TemporaryDirectory() as d:
            p = simulator.write_demo(d, minutes=2, baseline_minutes=1)
            ds = analysis.load_ubx(p["reference"])
        t_mid = int(np.median(ds.span_t["tk"]))
        early = ds.span_t["tk"] < t_mid
        ds.span_t["spectrum"][early] = 10.0
        ds.span_t["spectrum"][~early] = 50.0
        trimmed = ds.trim(t_mid, int(ds.raw["tk"].max()))
        self.assertTrue(np.allclose(trimmed.span[0]["spectrum"], 50.0))

    def test_inventory_duration_uses_full_file_when_stop_utc_missing(self):
        import datetime as dt
        with tempfile.TemporaryDirectory() as d:
            p = simulator.write_demo(d, minutes=4, baseline_minutes=1)
            meta_path = p["reference"][:-4] + ".json"
            with open(meta_path) as fh:
                meta = json.load(fh)
            meta["stop_utc"] = None   # as after a power cut on a field unit
            with open(meta_path, "w") as fh:
                json.dump(meta, fh)
            ds = analysis.load_ubx(p["reference"])
            t0 = int(ds.raw["tk"].min())
            dur, rows = report._inventory(ds, t0, t0 + 30000)   # 30 s window inside a 4 min file
            self.assertGreater(dur, 200.0)
            rawx_row = next(r for r in rows if r[0] == "RXM-RAWX")
            self.assertAlmostEqual(float(rawx_row[2]), 5.0, delta=0.3)
            start = int(ds.raw["tk"].min())
            for wrong in (0, start - 3 * 86400000):   # a cold start: epochs stamped 1980, or days out, before the first signal
                ds.pvt["tk"][:25] = wrong + np.arange(25) * 200
                self.assertAlmostEqual(report._inventory(ds, t0, t0 + 30000)[0], dur, delta=10)


class BladeSearchFalseAlarms(unittest.TestCase):
    def _pair(self, make, n_sats=12, minutes=10, fs=5):
        """Two datasets seeing the same satellites; `make(i, t)` gives satellite i's footprint C/N0."""
        import types
        t = np.arange(int(minutes * 60 * fs)) * (1000 // fs)
        rng = np.random.default_rng(3)
        mk = lambda fn: {256 + i: (t, fn(i), np.full(len(t), 360.0 * i / n_sats), np.full(len(t), 40.0)) for i in range(n_sats)}
        ds = types.SimpleNamespace(rate_hz=fs)
        A, B = mk(lambda i: make(i, t / 1000, rng)), mk(lambda i: 42 + rng.normal(0, 0.5, len(t)))
        with unittest.mock.patch.object(analysis, "_sat_series", side_effect=[A, B]):
            return analysis.blade_search(ds, ds)

    def test_slow_drift_is_not_a_blade_rate(self):
        # a random walk has a spectrum that rises toward low frequency: strong at 0.2 Hz, but no line
        s = self._pair(lambda i, t, rng: np.round(40 + np.cumsum(rng.normal(0, 0.15, len(t)))), n_sats=40)
        self.assertFalse(s["detected"])
        self.assertLess(s["n_spectral"], 0.1 * s["n_windows"])   # 45% of these windows pass without the line test

    def test_modulation_scattered_round_the_sky_is_not_one_turbine(self):
        s = self._pair(lambda i, t, rng: 42 + 3 * np.sin(2 * np.pi * 0.6 * t) + rng.normal(0, 0.5, len(t)))
        self.assertGreater(s["n_rate"], 20)      # every satellite, at every azimuth, wobbles at 0.6 Hz
        self.assertFalse(s["detected"])

    def test_modulation_in_one_direction_is_found(self):
        s = self._pair(lambda i, t, rng: 42 + (3 * np.sin(2 * np.pi * 0.6 * t) if i < 2 else 0) + rng.normal(0, 0.5, len(t)))
        self.assertTrue(s["detected"])
        self.assertAlmostEqual(s["f_med"], 0.6, delta=0.03)
        self.assertEqual(s["n_hit"], s["n_rate"])


class Batch(unittest.TestCase):
    def test_overlapping_collects_pair_up_and_the_rest_report_alone(self):
        from turbine_gnss import report_gui
        with tempfile.TemporaryDirectory() as d:
            p = simulator.write_demo(d, minutes=2, baseline_minutes=1)
            os.remove(p["baseline_reference"])   # leaves the baseline footprint collect with no partner
            os.makedirs(os.path.join(d, "copy"))
            shutil.copy(p["footprint"], os.path.join(d, "copy"))   # the same collect pulled twice
            res = report_gui.batch(d, formats=("html",), progress=lambda m: None)
            names = sorted(os.path.basename(k) for k in res)
            self.assertEqual(len(names), 2)
            self.assertIn("__vs__", names[1])          # main footprint with main reference
            self.assertIn("baseline_footprint", names[0])
            self.assertEqual(set(res.values()), {"written"})
            open(os.path.join(d, "20261211_000000_turbine-reference_c0009_X.ubx"), "wb").close()   # never had a fix
            again = report_gui.batch(d, formats=("html",), progress=lambda m: None)
            self.assertTrue(again.pop(os.path.join(d, "reports", "20261211_000000_turbine-reference_c0009_X")).startswith("failed: "))
            self.assertEqual(set(again.values()), {"up to date"})
            # asking for an additional format regenerates instead of reporting up to date
            with_pdf = report_gui.batch(d, formats=("html", "pdf"), progress=lambda m: None)
            with_pdf.pop(os.path.join(d, "reports", "20261211_000000_turbine-reference_c0009_X"))
            self.assertEqual(set(with_pdf.values()), {"written"})

    def test_cli_validation_and_fast_collect_span(self):
        from turbine_gnss import report_gui
        with tempfile.TemporaryDirectory() as d:
            p = simulator.write_demo(d, minutes=3, baseline_minutes=1)
            # ensure >512 KB chunked head/tail scan path is exercised
            self.assertGreater(os.path.getsize(p["footprint"]), 524288)
            span = report_gui.collect_span(p["footprint"])
            self.assertIsNotNone(span)
            self.assertAlmostEqual((span[1] - span[0]).total_seconds(), 180.0, delta=1.0)
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    report_gui.main(["--reference", p["reference"], "--formats", "bogus"])
                self.assertEqual(cm.exception.code, 2)
                with self.assertRaises(SystemExit) as cm:
                    report_gui.main(["--footprint", p["footprint"], "--reference", p["reference"], "--baseline-footprint", p["baseline_footprint"]])
                self.assertEqual(cm.exception.code, 2)


class Regressions(unittest.TestCase):
    def test_failed_open_closes_link_and_port(self):
        class SilentSerial:
            def __init__(self, *a, **kw):
                self.closed = False
                self.baudrate = 38400
                self.in_waiting = 0
            def read(self, n=1):
                time.sleep(0.02)
                return b""
            def write(self, data):
                return len(data)
            def close(self):
                self.closed = True

        holder = {}
        def make_serial(*a, **kw):
            holder["s"] = SilentSerial(*a, **kw)
            return holder["s"]

        link = ReceiverLink()
        with unittest.mock.patch.dict(sys.modules, {"serial": type("M", (), {"Serial": staticmethod(make_serial)})()}):
            with unittest.mock.patch.object(link, "poll_identity", return_value=False):
                ok, _ = link.open("/dev/fake", baud=38400)
        self.assertFalse(ok)
        self.assertFalse(link.connected)
        self.assertIsNone(link.ser)
        self.assertTrue(holder["s"].closed)

    def test_multipath_excludes_below_elevation_mask(self):
        with tempfile.TemporaryDirectory() as d:
            ds = analysis.load_ubx(simulator.write_demo(d, minutes=2, baseline_minutes=1)["reference"])
        ds.raw["el"][:] = 2.0   # below MIN_EL (5 deg)
        mp = analysis.multipath(ds, analysis.find_slips(ds.raw))
        self.assertEqual(len(mp["tk"]), 0)

    def test_week_rollover_interleaved_nav_and_rawx(self):
        # Saturday 23:59:59.8 GPS (week 2400) -> Sunday 00:00:00.2 GPS (week 2401),
        # with NAV-PVT for itow=0 arriving before RXM-RAWX for week 2401
        def rawx_frame(week, tow):
            m = np.zeros(1, ubx.RAWX_MEAS)
            m["gnss"], m["sv"], m["sig"], m["cno"], m["trk"] = 0, 1, 0, 42, 7
            return ubx.frame(ubx.RXM_RAWX, struct.pack("<dHbBBB2s", tow, week, 18, 1, 1, 1, b"\x00\x00") + m.tobytes())

        def pvt_frame(itow):
            f = [0] * len(struct.unpack(ubx.PVT_FMT, bytes(92)))
            f[0], f[7], f[10], f[11], f[29] = itow, 0x07, 3, 1, bytes(4)
            return ubx.frame(ubx.NAV_PVT, struct.pack(ubx.PVT_FMT, *f))

        stream = (rawx_frame(2400, 604799.8) + pvt_frame(604799800)
                  + pvt_frame(0) + rawx_frame(2401, 0.0)
                  + rawx_frame(2401, 0.2) + pvt_frame(200))
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "rollover.ubx")
            with open(path, "wb") as fh:
                fh.write(stream)
            ds = analysis.load_ubx(path)
        self.assertEqual(np.diff(ds.pvt["tk"]).tolist(), [200, 200])

    def test_watchdog_uses_monotonic_not_wall_clock(self):
        # even if wall clock jumps forward by 1 day after start_log, last_rx stays on monotonic time
        link = ReceiverLink()
        ok, _ = link.open("DEMO: simulated receiver (reference)")
        self.assertTrue(ok)
        ok, _ = link.configure(5, persist=False)
        self.assertTrue(ok)
        try:
            time.sleep(0.5)
            with link.lock:
                age = time.monotonic() - link.live.last_rx
            self.assertLess(age, 2.0)
            self.assertGreater(link.live.last_rx, 0.0)
        finally:
            link.close()


class NoTurbineMeasurements(unittest.TestCase):
    def _run(self, geometry):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d, True)
        p = simulator.write_demo(d, minutes=10, baseline_minutes=4, geometry=geometry)
        with open(p["site"]) as fh:
            site = json.load(fh)
        out = report.run(p["footprint"], p["reference"], site, os.path.join(d, "report"), p["baseline_footprint"],
                         p["baseline_reference"], formats=("html",), progress=lambda m: None)
        with open(out["metrics"]) as fh:
            m = json.load(fh)
        with open(out["html"], encoding="utf-8") as fh:
            return m, fh.read()

    def test_blind_mode_finds_the_affected_signals(self):
        m, html = self._run("none")
        f, r, s = m["footprint"], m["reference"], m["search"]
        self.assertIsNone(m["geometry"]["source"])
        self.assertTrue(s["detected"])
        self.assertAlmostEqual(s["f_med"], 0.65, delta=0.05)      # simulator's blade-passing rate
        self.assertLess(abs((s["az"] - 180 + 180) % 360 - 180), 40)  # simulator's turbine is due south
        self.assertEqual(m["baseline_search_hits"], 0)             # control: nothing flagged away from the turbine
        self.assertGreater(f["rotor_fraction"], 0.03)
        self.assertGreater(f["slipcount_rotor_L1"] + f["slipcount_rotor_L2"], 3 * (r["slipcount_rotor_L1"] + r["slipcount_rotor_L2"]))
        self.assertGreater(f["mp_rotor_L1"], 1.4 * r["mp_rotor_L1"])
        self.assertIn("No turbine measurements were taken", html)
        self.assertNotIn("behind the rotor", html)

    def test_geometry_from_coordinates(self):
        m, _ = self._run("coordinates")
        self.assertEqual(m["geometry"]["source"], "coordinates")
        self.assertAlmostEqual(m["geometry"]["distance_m"], 80, delta=3)
        self.assertLess(abs((m["geometry"]["bearing_deg"] - 180 + 180) % 360 - 180), 3)


if __name__ == "__main__":
    unittest.main()
