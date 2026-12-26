"""Simulated F9P for demos and tests. Emits real UBX frames with invented content.

Nothing here models a real receiver or a real turbine: effect sizes are chosen by hand.
Run `python -m turbine_gnss.simulator --out demo_data` to write a complete dummy test.
"""
import argparse
import csv
import datetime as dt
import json
import os
import struct
import time

import numpy as np

from . import f9p_config, ubx
from .geom import C, Turbine, carrier_freq, enu_to_llh, unit

GPS_EPOCH = dt.datetime(1980, 1, 6, tzinfo=dt.timezone.utc)
LEAP = 18
DEFAULT_TURBINE = dict(distance_m=80.0, bearing_deg=180.0, hub_height_m=90.0, rotor_diameter_m=110.0)
ORIGIN = (41.9000, -93.5000, 300.0)


def gps_seconds(utc):
    return (utc - GPS_EPOCH).total_seconds() + LEAP


def gps_to_utc(sec):
    return GPS_EPOCH + dt.timedelta(seconds=sec - LEAP)


class Sky:
    """Synthetic constellation: smooth arcs, not real orbits. Shared by both receivers of a test."""

    def __init__(self, seed, t_ref):
        rng = np.random.default_rng(seed)
        self.t_ref = t_ref
        rows = []
        for gnss, n, l2frac, sigs in ((0, 10, 0.7, (0, 3)), (2, 8, 1.0, (0, 6)), (6, 7, 1.0, (0, 2)), (3, 9, 1.0, (0, 2))):
            for i in range(n):
                fid = int(rng.integers(0, 14)) if gnss == 6 else 0
                rows.append((gnss, i + 1, rng.uniform(-1.6, 3.6) * 3600, rng.uniform(15, 88), rng.uniform(70, 290),
                             rng.choice([-1, 1]) * rng.uniform(15, 40) / 3600, rng.random() < l2frac,
                             rng.uniform(3.5, 7.0), rng.random(), fid, sigs[0], sigs[1]))
        cols = list(zip(*rows))
        self.gnss, self.sv = np.array(cols[0], "u1"), np.array(cols[1], "u1")
        self.tc, self.emax, self.az0, self.rate = (np.array(c, float) for c in cols[2:6])
        self.has_l2 = np.array(cols[6], bool)
        self.depth, self.phase = np.array(cols[7]), np.array(cols[8])
        self.freq_id = np.array(cols[9], "u1")
        self.sigs = np.array([cols[10], cols[11]], "u1").T
        self.hz = np.array([[carrier_freq(g, b, f) for b in ("L1", "L2")] for g, f in zip(self.gnss, self.freq_id)])
        self.n = len(rows)
        self.err_phase = rng.uniform(0, 2 * np.pi, (3, 3))

    def azel(self, t):
        el = self.emax * np.cos(np.pi / 2 * (t - self.tc) / (3 * 3600))
        return (self.az0 + self.rate * (t - self.tc)) % 360, el

    def common_error(self, t):
        """Position error shared by both sites (orbits, clocks, atmosphere), metres ENU."""
        periods = np.array([2400.0, 1100.0, 620.0])
        sig = np.array([0.55, 0.65, 1.30])[:, None] * np.sqrt(2 / 3)
        return (sig * np.sin(2 * np.pi * t / periods + self.err_phase)).sum(1)


def blade_freq(t):
    return 0.65 + 0.03 * np.sin(2 * np.pi * t / 2400.0)


def blade_phase(t):
    return 0.65 * t - 0.03 * 2400.0 / (2 * np.pi) * np.cos(2 * np.pi * t / 2400.0)


class SimReceiver:
    def __init__(self, sky, start_gps, in_footprint=False, seed=1, rate=5, turbine=None, origin=ORIGIN, uid="0102030405"):
        self.sky, self.start, self.rate, self.fp = sky, start_gps, rate, in_footprint
        self.turbine = Turbine(**(turbine or DEFAULT_TURBINE)) if in_footprint else None
        self.rng = np.random.default_rng(seed)
        self.origin, self.uid = origin, uid
        n = sky.n
        self.lock = np.zeros((n, 2))
        self.amb = np.round(self.rng.uniform(-1e6, 1e6, (n, 2)))
        self.slow = self.rng.standard_normal((n, 2)) * 0.6
        self.pos = np.zeros(3)
        self.drop = set()  # epoch indices to skip, for exercising gap detection

    def ver_frame(self):
        def pad(s, n):
            return s.encode().ljust(n, b"\x00")
        ext = ["ROM BASE 0x118B2060", "FWVER=HPG 1.32", "PROTVER=27.31", "MOD=ZED-F9P-SIM"]
        return ubx.frame(ubx.MON_VER, pad("EXT CORE 1.00 (simulated)", 30) + pad("00190000", 10) + b"".join(pad(e, 30) for e in ext))

    def uniqid_frame(self):
        return ubx.frame(ubx.SEC_UNIQID, b"\x01\x00\x00\x00" + bytes.fromhex(self.uid))

    def epoch(self, k):
        """All frames for navigation epoch k."""
        if k in self.drop:
            return b""
        sky, rng, rate = self.sky, self.rng, self.rate
        dts = 1.0 / rate
        tg = self.start + k * dts
        t = tg - sky.t_ref
        az, el = sky.azel(t)
        vis = el > 5
        se = np.sin(np.radians(np.clip(el, 0, 90)))
        if self.turbine is not None:
            rotor, tower = self.turbine.masks(az, el)
            near = np.degrees(np.arccos(np.clip(unit(az, np.clip(el, 0, 90)) @ self.turbine.hub_vec, -1, 1))) < 40
        else:
            rotor = tower = near = np.zeros(sky.n, bool)

        a = np.exp(-dts / 120.0)
        self.slow = a * self.slow + 0.6 * np.sqrt(1 - a * a) * rng.standard_normal(self.slow.shape)
        cno = 35 + 13 * se[:, None] ** 0.8 + np.array([0.0, -3.0]) + self.slow + 0.5 * rng.standard_normal((sky.n, 2))
        if self.fp:
            frac = (blade_phase(t) + sky.phase) % 1.0
            dip = (sky.depth[:, None] + np.array([0.0, 0.8])) * np.exp(-((frac - 0.5) ** 2) / (2 * 0.06 ** 2))[:, None]
            cno = cno - rotor[:, None] * (0.4 + dip) - tower[:, None] * 14.0
        cno = np.round(cno)
        trk = vis[:, None] & (cno >= 25) & np.stack([np.ones(sky.n, bool), sky.has_l2], 1)

        p_slip = (2e-5 * (1 + 8 * (el < 15)) + rotor * 5e-4 + tower * 4e-3)[:, None] * np.array([1.0, 1.3])
        slip = trk & (rng.random((sky.n, 2)) < p_slip)
        self.amb = self.amb + slip * rng.integers(1, 40, (sky.n, 2))
        self.lock = np.where(trk & ~slip, np.minimum(self.lock + dts * 1000, 64500), 0.0)

        rho = 2.0e7 + 5.0e6 * (1 - se)
        sig_mp = (0.22 + 0.33 * np.sqrt(1 - se ** 2)) * (1 + 0.9 * rotor + 0.15 * near)
        mp = sig_mp[:, None] * np.array([1.0, 1.15]) * rng.standard_normal((sky.n, 2))
        lam = C / sky.hz
        pr = rho[:, None] + mp
        cp = rho[:, None] / lam + self.amb + 0.003 * rng.standard_normal((sky.n, 2))

        idx = np.argwhere(trk)
        meas = np.zeros(len(idx), ubx.RAWX_MEAS)
        s, b = idx[:, 0], idx[:, 1]
        meas["pr"], meas["cp"], meas["cno"] = pr[s, b], cp[s, b], cno[s, b]
        meas["do"] = rng.normal(0.0, 0.25 + 0.5 * rotor[s])
        meas["gnss"], meas["sv"], meas["sig"], meas["freq"] = sky.gnss[s], sky.sv[s], sky.sigs[s, b], sky.freq_id[s]
        meas["prstd"] = np.clip(np.round(np.log2(np.maximum(sig_mp[s] / 0.01, 1.0))), 0, 15).astype("u1")
        meas["cpstd"] = np.where(rotor[s], 3, 1).astype("u1")
        meas["lock"], meas["trk"] = self.lock[s, b], 0x07
        week, tow = divmod(tg, 604800.0)
        itow = int(round(tow * 1000))
        out = [ubx.frame(ubx.RXM_RAWX, struct.pack("<dHbBBB2s", tow, int(week), LEAP, len(meas), 1, 1, b"\x00\x00") + meas.tobytes())]

        used = trk[:, 0] & (el > 10)
        g = np.c_[unit(az[used], el[used]), np.ones(used.sum())]
        try:
            q = np.linalg.inv(g.T @ g)
            pdop = float(np.sqrt(q[0, 0] + q[1, 1] + q[2, 2]))
        except np.linalg.LinAlgError:
            pdop = 99.0
        sg = np.array([0.40, 0.44, 0.80]) if self.fp else np.array([0.25, 0.25, 0.50])
        bias = np.array([0.08, -0.12, 0.20]) if self.fp else np.zeros(3)
        a = np.exp(-dts / 60.0)
        self.pos = a * self.pos + sg * np.sqrt(1 - a * a) * rng.standard_normal(3)
        enu = sky.common_error(tg) + bias + self.pos + 0.05 * rng.standard_normal(3)
        lat, lon, h = enu_to_llh(enu[0], enu[1], enu[2], self.origin)
        vel = (0.030 if self.fp else 0.022) * rng.standard_normal(3)
        hacc = (1.08 if self.fp else 1.02) + 0.04 * rng.standard_normal()
        vacc = (1.63 if self.fp else 1.55) + 0.06 * rng.standard_normal()
        utc = gps_to_utc(tg)
        out.append(ubx.frame(ubx.NAV_PVT, struct.pack(
            ubx.PVT_FMT, itow, utc.year, utc.month, utc.day, utc.hour, utc.minute, utc.second, 0x07, 30, 0, 3, 0x01, 0,
            int(used.sum()), int(round(lon * 1e7)), int(round(lat * 1e7)), int(round(h * 1e3)), int(round((h - 30) * 1e3)),
            int(hacc * 1e3), int(vacc * 1e3), int(vel[1] * 1e3), int(vel[0] * 1e3), int(vel[2] * 1e3),
            int(np.hypot(vel[0], vel[1]) * 1e3), 0, 50, 0, int(round(pdop * 100)), 0, b"\x00" * 4, 0, 0, 0)))

        if k % rate == 0:
            sat = np.zeros(int(vis.sum()), ubx.SAT_REC)
            sat["gnss"], sat["sv"], sat["cno"] = sky.gnss[vis], sky.sv[vis], np.where(trk[vis, 0], cno[vis, 0], 0)
            sat["el"], sat["az"] = np.round(el[vis]), np.round(az[vis])
            sat["prres"], sat["flags"] = np.round(10 * mp[vis, 0]), np.where(used[vis], 0x0F, 0x07)
            out.append(ubx.frame(ubx.NAV_SAT, struct.pack("<IBB2s", itow, 1, len(sat), b"\x00\x00") + sat.tobytes()))
            sig = np.zeros(len(idx), ubx.SIG_REC)
            sig["gnss"], sig["sv"], sig["sig"], sig["freq"] = meas["gnss"], meas["sv"], meas["sig"], meas["freq"]
            sig["prres"], sig["cno"], sig["qual"] = np.round(10 * mp[s, b]), meas["cno"], 7
            sig["flags"] = np.where(used[s], 0x0079, 0x0061)   # bit 3: prUsed, bit 4: crUsed
            out.append(ubx.frame(ubx.NAV_SIG, struct.pack("<IBB2s", itow, 0, len(sig), b"\x00\x00") + sig.tobytes()))
            d = int(round(pdop * 100))
            out.append(ubx.frame(ubx.NAV_DOP, struct.pack("<I7H", itow, int(d * 1.15), d, int(d * 0.55), int(d * 0.8), int(d * 0.6), int(d * 0.45), int(d * 0.4))))
            out.append(ubx.frame(ubx.NAV_CLOCK, struct.pack("<IiiII", itow, 123456, 78, 30, 500)))
            out.append(ubx.frame(ubx.NAV_STATUS, struct.pack("<IBBBBII", itow, 3, 0x01, 0, 0x08, 12000, int((k * dts + 15) * 1000))))
            cn, ce, cd = (hacc ** 2) * 0.52, (hacc ** 2) * 0.48, vacc ** 2
            out.append(ubx.frame(ubx.NAV_COV, struct.pack("<IBBB9s6f6f", itow, 0, 1, 1, b"\x00" * 9, cn, 0.0, 0.0, ce, 0.0, cd, 0.001, 0.0, 0.0, 0.001, 0.0, 0.002)))
            rf = b"".join(struct.pack("<BBBBI4sHHBbBbB3s", blk, 1, 2, 1, 0, b"\x00" * 4, 90 + blk, 5200 - 300 * blk,
                                      int(np.clip(round(11 + 2 * rng.standard_normal()), 0, 255)), 3, 150, -2, 148, b"\x00" * 3)
                          for blk in (0, 1))
            out.append(ubx.frame(ubx.MON_RF, struct.pack("<BB2s", 0, 2, b"\x00\x00") + rf))
            port = struct.pack("<HHIBBHIBBH4H8sI", 0x0300, 0, 1000 * k, 12, 30, 0, 100, 0, 1, 0, 0, 0, 0, 0, b"\x00" * 8, 0)
            out.append(ubx.frame(ubx.MON_COMMS, struct.pack("<BBBB4s", 0, 1, 0, 0, b"\x00\x01\x05\xff") + port))
            sf = struct.pack("<BBBBBBBB", 0, 1 + (k // rate) % 10, 0, 0, 10, 0, 2, 0) + rng.bytes(40)
            out.append(ubx.frame(ubx.RXM_SFRBX, sf))
        if k % (10 * rate) == 0:
            fo = np.linspace(-64, 64, 256)
            blocks = b""
            for bw, centre in ((38, 1575420000), (44, 1227600000)):
                shape = 42 - 26 / (1 + np.exp(-(np.abs(fo) - bw) / 4)) + 0.5 * rng.standard_normal(256)
                blocks += np.clip(np.round(shape / 0.25), 0, 255).astype("u1").tobytes() + struct.pack("<IIIB3s", 128000000, 500000, centre, 50, b"\x00" * 3)
            out.append(ubx.frame(ubx.MON_SPAN, struct.pack("<BB2s", 0, 2, b"\x00\x00") + blocks))
            cpu = int(np.clip(round(34 + 3 * rng.standard_normal()), 10, 95))
            temp = int(np.clip(round(42 + 1 * rng.standard_normal()), -20, 85))
            out.append(ubx.frame(ubx.MON_SYS, struct.pack("<8BIHHHb5s", 1, 1, cpu, max(cpu, 42), 28, 32, 18, 24, int(k * dts + 15), 0, 0, 0, temp, b"\x00" * 5)))
        return b"".join(out)


class FakeSerial:
    """Stands in for a serial port: a simulated F9P that answers MON-VER, SEC-UNIQID, VALSET and VALGET."""

    def __init__(self, in_footprint=True, seed=None, timeout=0.2):
        now = dt.datetime.now(dt.timezone.utc)
        self.t0 = time.monotonic()
        seed = int(now.timestamp()) % 100000 if seed is None else seed
        self.rx = SimReceiver(Sky(7, gps_seconds(now)), gps_seconds(now), in_footprint=in_footprint, seed=seed,
                              uid="%010X" % (0x5A00000000 + seed))
        self.timeout, self.baudrate, self.is_open = timeout, 38400, True
        self.cfg = {}
        self.out = bytearray()
        self.inp = ubx.UbxStream()
        self.next_k = 0
        self.streaming = False
        self.last_nmea = -1

    def _produce(self):
        el = time.monotonic() - self.t0
        if self.streaming:
            k_due = int(el * self.rx.rate)
            self.next_k = max(self.next_k, k_due - 5 * self.rx.rate)  # never replay a long backlog
            while self.next_k <= k_due:
                self.out += self.rx.epoch(self.next_k)
                self.next_k += 1
        elif int(el) != self.last_nmea:
            self.last_nmea = int(el)
            self.out += b"$GNGGA,000000.00,,,,,0,00,99.99,,,,,,*56\r\n"

    def read(self, size=1):
        end = time.monotonic() + self.timeout
        while True:
            self._produce()
            if self.out or time.monotonic() >= end:
                data = bytes(self.out[:size])
                del self.out[:size]
                return data
            time.sleep(0.02)

    @property
    def in_waiting(self):
        self._produce()
        return len(self.out)

    def write(self, data):
        for key, payload in self.inp.feed(data):
            if key == ubx.MON_VER:
                self.out += self.rx.ver_frame()
            elif key == ubx.SEC_UNIQID:
                self.out += self.rx.uniqid_frame()
            elif key == ubx.CFG_VALSET:
                self.cfg.update(f9p_config.parse_valset(payload))
                if self.cfg.get("CFG_MSGOUT_UBX_RXM_RAWX_USB"):
                    self.rx.rate = int(round(1000 / self.cfg.get("CFG_RATE_MEAS", 200)))
                    self.rx.start += (time.monotonic() - self.t0)
                    self.t0, self.next_k, self.streaming = time.monotonic(), 0, True
                self.out += ubx.frame(ubx.ACK_ACK, bytes(key))
            elif key == ubx.CFG_VALGET:
                body = struct.pack("<BBH", 1, payload[1], 0)
                for i in range(4, len(payload), 4):
                    k = struct.unpack_from("<I", payload, i)[0]
                    name = f9p_config.NAME_OF.get(k)
                    body += struct.pack("<I", k) + struct.pack(f9p_config._FMT[f9p_config.key_size(k)], self.cfg.get(name, 0))
                self.out += ubx.frame(ubx.CFG_VALGET, body) + ubx.frame(ubx.ACK_ACK, bytes(key))
        return len(data)

    def reset_input_buffer(self):
        self.out.clear()

    def flush(self):
        pass

    def close(self):
        self.is_open = False


def write_session(path, sky, start_utc, minutes, in_footprint, seed, role, session, rate=5, drop=(), uid="0102030405"):
    """Write one .ubx file plus the sidecar files the logger would write."""
    rx = SimReceiver(sky, gps_seconds(start_utc), in_footprint=in_footprint, seed=seed, rate=rate, uid=uid)
    rx.drop = set(drop)
    n = int(minutes * 60 * rate)
    with open(path, "wb") as f:
        f.write(rx.ver_frame())
        for k in range(n):
            f.write(rx.epoch(k))
    stop = start_utc + dt.timedelta(minutes=minutes)
    meta = dict(role=role, session=session, receiver_id=uid, firmware="HPG 1.32", module="ZED-F9P-SIM", rate_hz=rate,
                antenna_height_m=1.5, antenna="Example L1/L2 survey antenna", start_utc=start_utc.isoformat(),
                stop_utc=stop.isoformat(), config=f9p_config.describe(rate), simulated=True)
    with open(os.path.splitext(path)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def write_demo(out, minutes=30.0, baseline_minutes=10.0, seed=7, geometry="measured"):
    """geometry: "measured" (tape-measure numbers and a field log), "coordinates" (turbine position and
    published dimensions only) or "none" (nothing about the turbine)."""
    os.makedirs(out, exist_ok=True)
    start = dt.datetime(2026, 12, 10, 15, 0, 0, tzinfo=dt.timezone.utc)
    sky = Sky(seed, gps_seconds(start))
    base = start - dt.timedelta(minutes=50)
    paths = {}
    for role, fp, sd, uid, drop in (("footprint", True, 101, "5A00000001", ()), ("reference", False, 202, "5A00000002", (1000, 1001, 1002))):
        p = os.path.join(out, f"20261210_150000_main_{role}_{uid}.ubx")
        write_session(p, sky, start, minutes, fp, sd, role, "main", drop=drop, uid=uid)
        paths[role] = p
        if baseline_minutes:
            pb = os.path.join(out, f"20261210_141000_baseline_{role}_{uid}.ubx")
            write_session(pb, sky, base, baseline_minutes, False, sd + 1000, role, "baseline", uid=uid)
            paths["baseline_" + role] = pb
    if geometry == "measured":
        rows = []
        for m in np.arange(0, minutes + 0.1, 15 if minutes >= 30 else 5):
            f = float(blade_freq(m * 60))
            rows.append([(start + dt.timedelta(minutes=float(m))).strftime("%Y-%m-%dT%H:%M:%SZ"), f"{10 / f:.1f}", "200", "SSW 8 m/s", ""])
        with open(os.path.splitext(paths["footprint"])[0] + "_fieldlog.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time_utc", "seconds_for_10_blade_passes", "nacelle_heading_deg", "wind", "note"])
            w.writerows(rows)
    site = dict(
        test=dict(title="Wind Turbine GNSS Field Test (SIMULATED DATA)", personnel="Engineer A (footprint), Engineer B (reference)",
                  weather="Overcast, 4 C, wind SSW 8 m/s", turbine_state="Turning for the whole session",
                  deviations=["Simulated data: every number in this report is fictitious."]),
        turbine=dict(model="Example Wind EW-2.5 (fictitious)", hub_height_m=90, rotor_diameter_m=110, tower_diameter_m=4,
                     tower_lat=41.89928, tower_lon=-93.5),
        footprint=dict(distance_to_tower_m=80, bearing_to_tower_deg=180, antenna_height_m=1.5, reference_llh=list(ORIGIN),
                       position_note="About 260 ft north of the tower"),
        reference=dict(distance_from_turbine_km=2.4, antenna_height_m=1.5, reference_llh=list(ORIGIN)),
    )
    if geometry != "measured":
        del site["footprint"]["distance_to_tower_m"], site["footprint"]["bearing_to_tower_deg"]
        site["test"]["deviations"].append("No tape-measure or stopwatch measurements of the turbine were taken.")
    if geometry == "none":
        site["turbine"] = dict(model="not identified")
        site["footprint"]["reference_llh"] = site["reference"]["reference_llh"] = None
        site["footprint"]["position_note"] = "Within about 300 ft of the tower, north side"
        site["reference"]["distance_from_turbine_km"] = 1.6
    with open(os.path.join(out, "site.json"), "w") as f:
        json.dump(site, f, indent=1)
    paths["site"] = os.path.join(out, "site.json")
    return paths


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Write a simulated turbine test (four .ubx files, sidecars and site.json).")
    ap.add_argument("--out", default="demo_data")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--baseline-minutes", type=float, default=10.0)
    ap.add_argument("--geometry", choices=["measured", "coordinates", "none"], default="measured",
                    help="how much is known about the turbine in the demo site file")
    a = ap.parse_args()
    for k, v in write_demo(a.out, a.minutes, a.baseline_minutes, geometry=a.geometry).items():
        print(f"{k}: {v}")
