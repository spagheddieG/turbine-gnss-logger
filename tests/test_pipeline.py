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
from turbine_gnss.geom import Turbine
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
            figs = os.path.join(d, "report", "figures")
            self.assertEqual(len(glob.glob(os.path.join(figs, "fig*.png"))), 7)
            self.assertEqual(len(glob.glob(os.path.join(figs, "delta_*.png"))), 6)   # footprint minus reference
            for role in ("footprint", "reference"):   # each receiver on its own
                self.assertEqual(len(glob.glob(os.path.join(figs, f"{role}_*.png"))), 11, role)
            html = open(out["html"], encoding="utf-8").read()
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
            html = open(glob.glob(os.path.join(out_dir, "gnss_single_report_*.html"))[0], encoding="utf-8").read()
            m = json.load(open(os.path.join(out_dir, "metrics.json")))
            self.assertEqual(len(glob.glob(os.path.join(out_dir, "figures", "rx_*.png"))), 11)
        text = re.sub(r"data:[^\"']*", "", html)
        self.assertIn("One receiver only", text)
        self.assertNotIn("Footprint", text)             # nothing presented as a comparison
        self.assertNotIn("attributed", text)
        self.assertNotRegex(text, r"\bnan\b")
        self.assertNotIn("<td>LOW</td>", text)           # the simulator logs every message at its configured rate
        self.assertGreater(m["messages"]["RXM-RAWX"], 800)
        self.assertEqual(m["integrity"]["gaps"], 1)
        self.assertEqual(m["integrity"]["expected"] - m["integrity"]["logged"], 3)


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
                meta = json.load(open(os.path.join(d, name[:-4] + ".json")))
                self.assertEqual((meta["role"], meta["collect"], meta["unit"]), ("footprint", n, "turbine-footprint"))
                self.assertIn("GPS", meta["start_utc_source"])
                self.assertGreater(meta["epochs"], 0)
                self.assertTrue(meta["stop_utc"])
            self.assertEqual(open(os.path.join(d, ".collect_count")).read().strip(), "2")
            self.assertEqual(glob.glob(os.path.join(d, "*.tmp")), [])

    def test_role_comes_from_the_unit_name(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(self.run_field(d, "turbine-reference"), 0)
            self.assertEqual(json.load(open(glob.glob(os.path.join(d, "*.json"))[0]))["role"], "reference")
            self.assertEqual(self.run_field(d, "turbine-pi"), 2)   # neither role in the name: refuse

    def test_led_steady_on_an_inverted_led_is_never_on_in_kernel_terms(self):
        from turbine_gnss.headless import Led
        with tempfile.TemporaryDirectory() as d:
            read = lambda: tuple(int(open(os.path.join(d, f)).read()) for f in ("delay_on", "delay_off"))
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
            meta = json.load(open(ubx_path[:-4] + ".json"))   # whole and parseable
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
            m = json.load(open(out["metrics"]))
            self.assertEqual(m["integrity"]["expected"], 301)   # 60 s at 5 Hz, both ends included
            with self.assertRaises(ValueError):
                report.run_single(p["reference"], {}, os.path.join(d, "r"), ("html",), lambda m: None,
                                  window=(start + dt.timedelta(days=1), start + dt.timedelta(days=1, minutes=1)))


class SignalWarnings(unittest.TestCase):
    def test_missing_l2_and_a_bad_antenna_are_flagged(self):
        import types
        rf = lambda ant: types.SimpleNamespace(rf=dict(tk=np.arange(len(ant)), ant=np.array(ant, float)))
        good = dict(ntrk_L1=30.0, ntrk_L2=24.0, cno_L2=38.0)
        self.assertEqual(report._signal_warnings(rf([2] * 100), good), [])
        w = report._signal_warnings(rf([2] * 50 + [4] * 50), dict(ntrk_L1=35.0, ntrk_L2=0.3, cno_L2=12.0), "The reference receiver")
        self.assertEqual(len(w), 2)
        self.assertIn("0.3 L2 signals per epoch against 35.0", w[0])
        self.assertIn("open circuit 50%", w[1])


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
            return json.load(fh), open(out["html"], encoding="utf-8").read()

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
