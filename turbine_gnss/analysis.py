"""Load logger .ubx files and compute the test plan's comparison metrics (plan section 8)."""
import csv
import datetime as dt
import json
import os

import numpy as np

from . import ubx
from .geom import BAND, C, carrier_freq, llh_to_enu

GPS_EPOCH = dt.datetime(1980, 1, 6, tzinfo=dt.timezone.utc)
WEEK_MS = 604800000
_BAND_LUT = np.full((8, 16), -1, np.int8)
for (_g, _s), _b in BAND.items():
    _BAND_LUT[_g, _s] = 0 if _b == "L1" else 1
BANDS = ("L1", "L2")
MIN_EL = 5.0


class Dataset:
    """One receiver's log. Times (`tk`) are GPS milliseconds snapped to the measurement grid."""

    def utc(self, tk):
        return GPS_EPOCH + dt.timedelta(milliseconds=int(tk)) - dt.timedelta(seconds=self.leap)

    def tk_of(self, utc):
        """Inverse of utc(): GPS milliseconds for a UTC datetime."""
        return int(round(((utc - GPS_EPOCH).total_seconds() + self.leap) * 1000))

    def clamp(self, t0, t1, window, what="time"):
        """Narrow [t0, t1] to a (start, end) UTC window; None leaves it unchanged."""
        if not window:
            return t0, t1
        t0, t1 = max(t0, self.tk_of(window[0])), min(t1, self.tk_of(window[1]))
        if t1 <= t0:
            raise ValueError(f"The {what} window {window[0]:%Y-%m-%d %H:%M:%S} to {window[1]:%H:%M:%S} UTC has no data in {self.name}.")
        return t0, t1

    @property
    def epochs(self):
        return np.unique(self.raw["tk"])

    def trim(self, t0, t1):
        out = Dataset()
        out.__dict__.update(self.__dict__)
        for name in ("raw", "pvt", "sat", "rf", "dop", "clock", "span_t"):
            d = getattr(self, name)
            keep = (d["tk"] >= t0) & (d["tk"] <= t1)
            setattr(out, name, {k: v[keep] for k, v in d.items()})
        return out


def valid_fix(fix, flags):
    """NAV-PVT fixes usable as a position: 2D, 3D or GNSS+DR, and marked gnssFixOK. The receiver also
    reports a fix type for solutions it has rejected, which can be hundreds of metres off."""
    return np.isin(fix, (2, 3, 4)) & ((np.asarray(flags).astype(int) & 1) == 1)


def _read_sidecars(path):
    base = os.path.splitext(path)[0]
    meta, log = {}, []
    if os.path.exists(base + ".json"):
        with open(base + ".json") as f:
            meta = json.load(f)
    if os.path.exists(base + "_fieldlog.csv"):
        with open(base + "_fieldlog.csv", newline="") as f:
            log = list(csv.DictReader(f))
    return meta, log


def load_ubx(path, progress=None):
    with open(path, "rb") as f:
        data = f.read()
    ds = Dataset()
    ds.path, ds.name = path, os.path.basename(path)
    ds.meta, ds.fieldlog = _read_sidecars(path)
    ds.ver, ds.leap = None, 18
    meas, meas_ms, pvt, sat, sat_ms, rf, dop, clock, span_t = [], [], [], [], [], [], [], [], []
    span_sum, span_n, span_info = {}, {}, {}
    ds.msg_counts = {}
    over, txerr = [], 0
    week, last_ms = None, 0
    pending = []  # NAV records seen before the first RAWX gave us the week number

    def ms_of(itow):
        return week * WEEK_MS + itow

    for key, p in ubx.iter_frames(data):
        name = ubx.NAMES.get(key, "%02X-%02X" % key)
        ds.msg_counts[name] = ds.msg_counts.get(name, 0) + 1
        if key == ubx.RXM_RAWX:
            h, m = ubx.decode_rawx(p)
            if week is None:
                week = h["week"]
                for kind, itow, rec in pending:
                    (pvt if kind == "pvt" else sat_ms).append((ms_of(itow), rec) if kind == "pvt" else ms_of(itow))
                pending = []
            week, ds.leap = h["week"], h["leap"]
            last_ms = week * WEEK_MS + int(round(h["tow"] * 1000))
            meas.append(m)
            meas_ms.append(last_ms)
        elif key == ubx.NAV_PVT:
            d = ubx.decode_pvt(p)
            if week is None:
                pending.append(("pvt", d["itow"], d))
            else:
                pvt.append((ms_of(d["itow"]), d))
        elif key == ubx.NAV_SAT:
            itow, rec = ubx.decode_sat(p)
            sat.append(rec)
            if week is None:
                pending.append(("sat", itow, None))
            else:
                sat_ms.append(ms_of(itow))
        elif key == ubx.NAV_DOP and week is not None:
            d = ubx.decode_dop(p)
            dop.append((ms_of(d["itow"]), d["gdop"], d["pdop"], d["hdop"], d["vdop"], d["tdop"]))
        elif key == ubx.NAV_CLOCK and week is not None:
            d = ubx.decode_clock(p)
            clock.append((ms_of(d["itow"]), d["bias"], d["drift"], d["tacc"], d["facc"]))
        elif key == ubx.MON_RF:
            for b in ubx.decode_rf(p):
                rf.append((last_ms, b["block"], b["jam"], b["agc"], b["noise"], b["ant_status"]))
        elif key == ubx.MON_SPAN:
            for i, b in enumerate(ubx.decode_span(p)):
                span_sum[i] = span_sum.get(i, 0) + b["spectrum"]
                span_n[i] = span_n.get(i, 0) + 1
                span_info[i] = (b["center"], b["span"])
                span_t.append((last_ms, i, b["spectrum"]))
        elif key == ubx.MON_COMMS:
            c = ubx.decode_comms(p)
            over.append(c["overruns"])
            txerr |= c["tx_errors"]
        elif key == ubx.MON_VER:
            ds.ver = ubx.decode_ver(p)
    if not meas:
        raise ValueError(f"{ds.name}: no RXM-RAWX messages found. Was the receiver configured before logging?")

    ms = np.array(meas_ms, np.int64)
    step = int(np.median(np.diff(ms))) if len(ms) > 1 else 200
    ds.dt_ms = min((1000, 500, 200, 100, 50, 40), key=lambda s: abs(s - step))
    ds.rate_hz = 1000 / ds.dt_ms
    snap = lambda a: (np.round(np.asarray(a, np.int64) / ds.dt_ms) * ds.dt_ms).astype(np.int64)

    counts = np.array([len(m) for m in meas])
    allm = np.concatenate(meas)
    g, s = allm["gnss"], allm["sig"]
    band = np.where((g < 8) & (s < 16), _BAND_LUT[np.minimum(g, 7), np.minimum(s, 15)], -1)
    ds.raw = dict(tk=np.repeat(snap(ms), counts), gnss=g.copy(), sv=allm["sv"].copy(), sig=s.copy(), freq=allm["freq"].copy(),
                  pr=allm["pr"].copy(), cp=allm["cp"].copy(), cno=allm["cno"].astype(float), lock=allm["lock"].astype(np.int32),
                  trk=allm["trk"].copy(), band=band)

    f = lambda name: np.array([d[name] for _, d in pvt], float)
    ds.pvt = dict(tk=snap([m for m, _ in pvt]), lat=f("lat"), lon=f("lon"), h=f("height"), fix=f("fix"), flags=f("flags"),
                  numsv=f("numsv"), hacc=f("hacc"), vacc=f("vacc"), vn=f("veln"), ve=f("vele"), vd=f("veld"), pdop=f("pdop"))
    n = min(len(sat), len(sat_ms))
    sc = np.array([len(r) for r in sat[:n]])
    alls = np.concatenate(sat[:n]) if n else np.zeros(0, ubx.SAT_REC)
    ds.sat = dict(tk=np.repeat(np.array(sat_ms[:n], np.int64), sc), gnss=alls["gnss"].copy(), sv=alls["sv"].copy(),
                  az=alls["az"].astype(float), el=alls["el"].astype(float), cno=alls["cno"].astype(float),
                  used=(alls["flags"] & 8) > 0)   # NAV-SAT flags bit 3: svUsed
    r = np.array(rf, float).reshape(-1, 6)
    ds.rf = dict(tk=r[:, 0].astype(np.int64), block=r[:, 1], jam=r[:, 2], agc=r[:, 3], noise=r[:, 4], ant=r[:, 5])
    r = np.array(dop, float).reshape(-1, 6)
    ds.dop = dict(tk=r[:, 0].astype(np.int64), gdop=r[:, 1], pdop=r[:, 2], hdop=r[:, 3], vdop=r[:, 4], tdop=r[:, 5])
    r = np.array(clock, float).reshape(-1, 5)
    ds.clock = dict(tk=r[:, 0].astype(np.int64), bias=r[:, 1], drift=r[:, 2], tacc=r[:, 3], facc=r[:, 4])
    ds.span_t = dict(tk=np.array([t for t, _, _ in span_t], np.int64), block=np.array([b for _, b, _ in span_t], int),
                     spectrum=np.array([x for _, _, x in span_t]).reshape(-1, 256))
    ds.span = {i: dict(spectrum=span_sum[i] / span_n[i], center=span_info[i][0], span=span_info[i][1]) for i in span_sum}
    ds.overruns = int(max(over) - min(over)) if over else None
    ds.tx_errors = txerr
    _attach_azel(ds)
    return ds


def _attach_azel(ds):
    """Interpolate NAV-SAT azimuth/elevation (1 Hz, whole degrees) onto every raw measurement."""
    raw, sat = ds.raw, ds.sat
    az = np.full(len(raw["tk"]), np.nan)
    el = np.full(len(raw["tk"]), np.nan)
    rk = raw["gnss"].astype(np.int32) * 256 + raw["sv"]
    sk = sat["gnss"].astype(np.int32) * 256 + sat["sv"]
    for k in np.unique(rk):
        si = np.flatnonzero(sk == k)
        if len(si) < 1:
            continue
        ri = np.flatnonzero(rk == k)
        t = sat["tk"][si].astype(float)
        el[ri] = np.interp(raw["tk"][ri], t, sat["el"][si])
        az[ri] = np.interp(raw["tk"][ri], t, np.degrees(np.unwrap(np.radians(sat["az"][si])))) % 360
    raw["az"], raw["el"] = az, el


def require_raw(ds):
    if not len(ds.raw["tk"]):
        raise ValueError(f"{ds.name} has no raw measurements: the receiver never had a fix while it recorded, so there is nothing to report.")


def common_window(a, b):
    require_raw(a), require_raw(b)
    t0 = max(a.raw["tk"].min(), b.raw["tk"].min())
    t1 = min(a.raw["tk"].max(), b.raw["tk"].max())
    if t1 <= t0:
        raise ValueError(f"{a.name} and {b.name} do not overlap in time, so they cannot be compared.")
    return int(t0), int(t1)


def integrity(ds, t0, t1):
    ep = ds.epochs
    ep = ep[(ep >= t0) & (ep <= t1)]
    expected = int((t1 - t0) // ds.dt_ms) + 1
    d = np.diff(ep)
    gi = np.flatnonzero(d > ds.dt_ms)
    gaps = [(ds.utc(ep[i] + ds.dt_ms), int(d[i] // ds.dt_ms) - 1) for i in gi]
    return dict(expected=expected, logged=len(ep), gaps=gaps, overruns=ds.overruns, tx_errors=ds.tx_errors)


def find_slips(raw):
    """Boolean per raw row: carrier lock time restarted since this signal's previous sample (a cycle slip)."""
    key = (raw["gnss"].astype(np.int64) << 16) | (raw["sv"].astype(np.int64) << 8) | raw["sig"]
    order = np.lexsort((raw["tk"], key))
    k, t, lock = key[order], raw["tk"][order], raw["lock"][order]
    hit = (k[1:] == k[:-1]) & (t[1:] - t[:-1] <= 10000) & (lock[1:] < lock[:-1])
    slip = np.zeros(len(key), bool)
    slip[order[1:][hit]] = True
    return slip


def multipath(ds, slip):
    """Code-minus-carrier multipath (MP1, MP2) per satellite, mean removed per continuous arc."""
    raw = ds.raw
    ok = (raw["band"] >= 0) & ((raw["trk"] & 3) == 3)
    sk = raw["gnss"].astype(np.int32) * 256 + raw["sv"]
    out = dict(tk=[], mp1=[], mp2=[], az=[], el=[], key=[])
    for k in np.unique(sk[ok]):
        rows = []
        for b in (0, 1):
            i = np.flatnonzero(ok & (sk == k) & (raw["band"] == b))
            if len(i):
                sigs, n = np.unique(raw["sig"][i], return_counts=True)
                i = i[raw["sig"][i] == sigs[np.argmax(n)]]
                i = i[np.argsort(raw["tk"][i], kind="stable")]
            rows.append(i)
        if not len(rows[0]) or not len(rows[1]):
            continue
        t, a, b = np.intersect1d(raw["tk"][rows[0]], raw["tk"][rows[1]], return_indices=True)
        if len(t) < 10:
            continue
        i1, i2 = rows[0][a], rows[1][b]
        g = int(raw["gnss"][i1[0]])
        try:
            f1, f2 = carrier_freq(g, "L1", raw["freq"][i1[0]]), carrier_freq(g, "L2", raw["freq"][i1[0]])
        except KeyError:
            continue
        ph1, ph2 = raw["cp"][i1] * C / f1, raw["cp"][i2] * C / f2
        alpha = (f1 / f2) ** 2
        mp1 = raw["pr"][i1] - ph1 - 2 / (alpha - 1) * (ph1 - ph2)
        mp2 = raw["pr"][i2] - ph2 - 2 * alpha / (alpha - 1) * (ph1 - ph2)
        brk = np.r_[True, (np.diff(t) > 2 * ds.dt_ms) | slip[i1][1:] | slip[i2][1:]]
        arc0 = np.cumsum(brk) - 1
        start = t[np.flatnonzero(brk)][arc0]
        arc = np.unique(np.stack([arc0, (t - start) // 900000]), axis=1, return_inverse=True)[1].ravel()
        n = np.bincount(arc)
        long_enough = (n * ds.dt_ms >= 30000)[arc]
        mp1 = mp1 - (np.bincount(arc, mp1) / n)[arc]
        mp2 = mp2 - (np.bincount(arc, mp2) / n)[arc]
        for name, v in (("tk", t), ("mp1", mp1), ("mp2", mp2), ("az", raw["az"][i1]), ("el", raw["el"][i1]), ("key", np.full(len(t), k))):
            out[name].append(v[long_enough])
    return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}


def _rms(x):
    x = np.asarray(x, float)
    return float(np.sqrt(np.mean(x ** 2))) if len(x) else float("nan")


def _mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def metrics(ds, turbine=None, ref_llh=None, affected=None):
    """All template metrics for one (already trimmed) dataset. Also returns arrays the figures need.

    The "rotor" subset is geometric when a turbine is given. Without one, `affected(sat_keys, tk)` may
    supply a data-defined subset instead (see blade_search); the tower subset is then empty."""
    raw, pvt = ds.raw, ds.pvt
    sky = (raw["band"] >= 0) & ~(raw["el"] < MIN_EL)
    n_ep = max(1, len(ds.epochs))
    hours = max(1e-9, (raw["tk"].max() - raw["tk"].min() + ds.dt_ms) / 3.6e6)
    slip = find_slips(raw) & sky
    mp = multipath(ds, slip)
    if turbine is not None:
        rotor, tower = turbine.masks(np.nan_to_num(raw["az"]), np.nan_to_num(raw["el"], nan=-1))
        mrot, _ = turbine.masks(np.nan_to_num(mp["az"]), np.nan_to_num(mp["el"], nan=-1))
    elif affected is not None:
        rotor = affected(raw["gnss"].astype(np.int32) * 256 + raw["sv"], raw["tk"])
        tower = np.zeros(len(raw["tk"]), bool)
        mrot = affected(mp["key"], mp["tk"])
    else:
        rotor = tower = np.zeros(len(raw["tk"]), bool)
        mrot = np.zeros(len(mp["tk"]), bool)
    m = dict(hours=hours, epochs=n_ep)
    for b, name in enumerate(BANDS):
        sel = sky & (raw["band"] == b)
        m[f"cno_{name}"] = _mean(raw["cno"][sel])
        m[f"ntrk_{name}"] = float(sel.sum() / n_ep)
        m[f"slips_{name}"] = float((slip & sel).sum() / hours)
        m[f"slipcount_{name}"] = int((slip & sel).sum())
        m[f"cno_rotor_{name}"] = _mean(raw["cno"][sel & rotor])
        m[f"slipcount_rotor_{name}"] = int((slip & sel & rotor).sum())
    m["mp_L1"], m["mp_L2"] = _rms(mp["mp1"]), _rms(mp["mp2"])
    m["mp_rotor_L1"], m["mp_rotor_L2"] = _rms(mp["mp1"][mrot]), _rms(mp["mp2"][mrot])
    m["rotor_fraction"] = float((sky & rotor).sum() / max(1, sky.sum()))
    keys = raw["gnss"].astype(np.int32) * 256 + raw["sv"]
    m["sats_rotor"] = int(len(np.unique(keys[sky & rotor])))
    m["sats_tower"] = int(len(np.unique(keys[sky & tower])))

    good = valid_fix(pvt["fix"], pvt["flags"])
    # no-fix epochs report PDOP 99.99 and hAcc ~4000 km; average them only over valid fixes
    m["nused"], m["pdop"] = _mean(pvt["numsv"]), _mean(pvt["pdop"][good])
    m["fix"] = float(100 * np.mean((pvt["fix"] == 3) & ((pvt["flags"].astype(int) & 1) == 1))) if len(pvt["tk"]) else float("nan")
    m["ref_is_mean"] = ref_llh is None
    ref = ref_llh if ref_llh is not None else (np.mean(pvt["lat"][good]), np.mean(pvt["lon"][good]), np.mean(pvt["h"][good]))
    e, n, u = llh_to_enu(pvt["lat"], pvt["lon"], pvt["h"], ref)
    h = np.hypot(e, n)[good]
    v = np.abs(u[good])
    m["h_mean"], m["h_rms"], m["h_95"] = _mean(h), _rms(h), float(np.percentile(h, 95)) if len(h) else float("nan")
    m["v_mean"], m["v_rms"], m["v_95"] = _mean(v), _rms(v), float(np.percentile(v, 95)) if len(v) else float("nan")
    m["vel_rms"] = _rms(np.hypot(pvt["vn"], pvt["ve"])[good])
    m["hacc"], m["vacc"] = _mean(pvt["hacc"][good]), _mean(pvt["vacc"][good])
    m["jam_mean"] = _mean(ds.rf["jam"])
    m["jam_max"] = float(np.max(ds.rf["jam"])) if len(ds.rf["jam"]) else float("nan")
    arrays = dict(slip=slip, rotor=rotor, tower=tower, sky=sky, mp=mp, enu=(e, n, u), good=good)
    return m, arrays


def welch(x, fs, nperseg=1024):
    x = np.asarray(x, float)
    nperseg = min(nperseg, len(x))
    win = np.hanning(nperseg)
    step = nperseg // 2
    segs = [x[i:i + nperseg] for i in range(0, len(x) - nperseg + 1, step)]
    p = np.mean([np.abs(np.fft.rfft((s - s.mean()) * win)) ** 2 for s in segs], axis=0) / (fs * (win ** 2).sum())
    p[1:-1] *= 2
    return np.fft.rfftfreq(nperseg, 1 / fs), p


def _sat_series(ds, band=0):
    """{sat key: (tk, cno, az, el)} for each satellite's main signal in a band, time sorted."""
    raw = ds.raw
    sel = (raw["band"] == band) & ~(raw["el"] < MIN_EL)
    sk = raw["gnss"].astype(np.int32) * 256 + raw["sv"]
    out = {}
    for k in np.unique(sk[sel]):
        i = np.flatnonzero(sel & (sk == k))
        sigs, n = np.unique(raw["sig"][i], return_counts=True)
        i = i[raw["sig"][i] == sigs[np.argmax(n)]]
        i = i[np.argsort(raw["tk"][i], kind="stable")]
        out[int(k)] = (raw["tk"][i], raw["cno"][i], raw["az"][i], raw["el"][i])
    return out


def blade_search(fp, rf, window_s=120.0, fmin=0.2, fmax=2.0, threshold=10.0, local=4.0, spread=45.0):
    """Look for blade-rate modulation without knowing anything about the turbine.

    Every satellite's L1 C/N0 at the footprint receiver is cut into windows. A window is a hit when its
    spectrum has a peak between fmin and fmax more than `threshold` times the median level and the
    reference receiver, tracking the same satellite at the same time, has no such peak. The peak must
    also be a real line: higher than the bins beside it and more than `local` times the level around
    it, so the rising low-frequency end of a drifting signal does not count. Hits must then agree on
    one frequency (within 20%), and at least half of them must sit within `spread` degrees of azimuth
    of one direction, in at least three windows, to count as a detection: a turbine is in one place.

    The counts at each stage are returned (n_spectral, n_rate, n_hit) so a report can show how often
    the rule is met by chance, for example on a co-located baseline."""
    fs = fp.rate_hz
    fmax = min(fmax, 0.96 * fs / 2)
    wms, n = int(window_s * 1000), int(window_s * fs)
    A, B = _sat_series(fp), _sat_series(rf)
    out = dict(segments=[], detected=False, n_windows=0, n_spectral=0, n_rate=0, n_hit=0, wms=wms, t_start=0, window_s=window_s, fs=fs, A=A, B=B, sats=[])
    if not A or fmax <= fmin:
        return out
    t_start = out["t_start"] = int(min(v[0][0] for v in A.values()))
    segs = out["segments"]
    for k, (t, x, az, el) in A.items():
        tr, xr = (B[k][0], B[k][1]) if k in B else (np.zeros(0, np.int64), np.zeros(0))
        w = (t - t_start) // wms
        for wi in np.unique(w):
            j = np.flatnonzero(w == wi)
            if len(j) < 0.9 * n:
                continue
            f, p = welch(x[j], fs, 256)
            band = (f >= fmin) & (f <= fmax)
            if band.sum() < 5:
                continue
            pk = int(np.argmax(np.where(band, p, 0)))
            ratio = float(p[pk] / max(np.median(p[band]), 1e-3))
            near = np.r_[p[max(pk - 10, 1):max(pk - 2, 1)], p[pk + 3:pk + 11]]   # the level around the peak, clear of its own skirts
            line = bool(p[pk] >= p[pk - 1] and p[pk] >= p[min(pk + 1, len(p) - 1)] and len(near) and p[pk] > local * max(np.median(near), 1e-3))
            lo = t_start + int(wi) * wms
            jr = np.flatnonzero((tr >= lo) & (tr < lo + wms))
            ratio_ref = float("nan")
            if len(jr) >= 0.9 * n:
                _, pr = welch(xr[jr], fs, 256)
                ratio_ref = float(pr[max(pk - 1, 0):pk + 2].max() / max(np.median(pr[band]), 1e-3))
            a = np.radians(az[j])
            segs.append(dict(key=k, wi=int(wi), t0=lo, t1=lo + wms, f=float(f[pk]), ratio=ratio, ratio_ref=ratio_ref,
                             az=float(np.degrees(np.arctan2(np.nanmean(np.sin(a)), np.nanmean(np.cos(a)))) % 360), el=float(np.nanmean(el[j])),
                             hit=bool(ratio > threshold and line and not ratio_ref > threshold / 2)))
    out["n_windows"] = len(segs)
    hits = [g for g in segs if g["hit"]]
    out["n_spectral"] = len(hits)
    if len(hits) >= 3:
        f0 = float(np.median([g["f"] for g in hits]))
        for g in hits:
            g["hit"] = abs(g["f"] / f0 - 1) < 0.2
        hits = [g for g in hits if g["hit"]]
    out["n_rate"] = len(hits) if len(hits) >= 3 else 0
    if len(hits) >= 3:
        # one place on the sky: the direction with the most hits within `spread` degrees must hold at least half of them
        az = np.array([g["az"] for g in hits])
        close = np.abs((az[:, None] - az[None, :] + 180) % 360 - 180) <= spread
        best = close[int(np.argmax(close.sum(1)))]
        if best.sum() < max(3, 0.5 * len(hits)):
            best[:] = False
        for g, keep in zip(hits, best):
            g["hit"] = bool(keep)
        hits = [g for g in hits if g["hit"]]
    if len(hits) < 3:
        for g in segs:
            g["hit"] = False
        return out
    fr = np.array([g["f"] for g in hits])
    a = np.radians([g["az"] for g in hits])
    el = np.array([g["el"] for g in hits])
    out.update(detected=True, n_hit=len(hits), f_med=float(np.median(fr)), f_lo=float(fr.min()), f_hi=float(fr.max()),
               rpm3=float(np.median(fr) * 20), az=float(np.degrees(np.arctan2(np.sin(a).mean(), np.cos(a).mean())) % 360),
               el_lo=float(el.min()), el_hi=float(el.max()), minutes=len(hits) * window_s / 60,
               sats=sorted({ubx.sat_name(g["key"] // 256, g["key"] % 256) for g in hits}))
    return out


def affected_fn(search):
    """Mask function for metrics(): True for measurements in windows where blade-rate modulation was found."""
    ids = np.array(sorted({g["key"] * 100000 + g["wi"] for g in search["segments"] if g["hit"]}), np.int64)
    t_start, wms = search["t_start"], search["wms"]

    def mask(keys, tk):
        if not len(ids) or not len(tk):
            return np.zeros(len(tk), bool)
        return np.isin(np.asarray(keys, np.int64) * 100000 + (np.asarray(tk, np.int64) - t_start) // wms, ids)
    return mask


def blade_analysis(search, fbp_log=None):
    """Time series and spectrum for the satellite with the longest run of modulated windows."""
    hits = [g for g in search["segments"] if g["hit"]]
    if not hits:
        return None
    keys, counts = np.unique([g["key"] for g in hits], return_counts=True)
    k = int(keys[np.argmax(counts)])
    mine = sorted((g for g in hits if g["key"] == k), key=lambda g: g["wi"])
    runs, cur = [], [mine[0]]
    for g in mine[1:]:
        if g["wi"] == cur[-1]["wi"] + 1:
            cur.append(g)
        else:
            runs.append(cur)
            cur = [g]
    runs.append(cur)
    run = max(runs, key=len)
    t0, t1 = run[0]["t0"], run[-1]["t1"]
    fs = search["fs"]
    t, x = search["A"][k][0], search["A"][k][1]
    j = (t >= t0) & (t < t1)
    t, x = t[j], x[j]
    tr, xr = (search["B"][k][0], search["B"][k][1]) if k in search["B"] else (np.zeros(0, np.int64), np.zeros(0))
    jr = (tr >= t0) & (tr < t1)
    tr, xr = tr[jr], xr[jr]
    out = dict(sat=ubx.sat_name(k // 256, k % 256), minutes=float(counts.max() * search["window_s"] / 60), t=t, fp=x, rt=tr, rf=xr, fs=fs,
               fbp_log=fbp_log, fbp_data=search.get("f_med"), peak=None, ratio=None)
    if len(x) >= 256:
        out["f"], out["p_fp"] = welch(x, fs)
        if len(xr) >= 256:
            out["f_rf"], out["p_rf"] = welch(xr, fs)
        f, p = out["f"], out["p_fp"]
        band = (f >= 0.2) & (f <= min(2.0, 0.96 * fs / 2))
        if band.any():
            pk = np.argmax(np.where(band, p, 0))
            out["peak"], out["ratio"] = float(f[pk]), float(p[pk] / max(np.median(p[band]), 1e-9))
    def offset(g):
        # prefer a window where only the blades are in the way: footprint level closest to the reference level
        a_, b_ = x[(t >= g["t0"]) & (t < g["t1"])], xr[(tr >= g["t0"]) & (tr < g["t1"])]
        return abs(np.median(a_) - np.median(b_)) if len(a_) and len(b_) else 99.0
    best = min(run, key=offset)
    i0 = int(np.searchsorted(t, best["t0"]))
    w = out["win"] = slice(i0, i0 + int(30 * fs))
    seg = x[w]
    if len(seg):
        out["dip_from"], out["dip_to"] = float(np.median(seg)), float(np.min(seg))
    return out


def fieldlog_blade_freq(log):
    f = []
    for row in log:
        try:
            f.append(10.0 / float(row.get("seconds_for_10_blade_passes", "")))
        except (ValueError, ZeroDivisionError):
            pass
    return (float(np.mean(f)), float(np.min(f)), float(np.max(f))) if f else None


def sat_passes(ds, arrays):
    raw = ds.raw
    keys = raw["gnss"].astype(np.int32) * 256 + raw["sv"]
    out = []
    for k in np.unique(keys[arrays["sky"] & arrays["rotor"]]):
        out.append((ubx.sat_name(k // 256, k % 256), float((arrays["rotor"] & (keys == k) & (raw["band"] == 0)).sum() / ds.rate_hz / 60)))
    return sorted(out, key=lambda r: -r[1])
