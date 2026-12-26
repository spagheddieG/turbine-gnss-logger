"""Build the test report and write it as HTML, DOCX and PDF: test overview, each receiver on its own, then the differences."""
import base64
import datetime as dt
import html
import json
import math
import os
import re

import numpy as np

from . import __version__, analysis, figures
from .geom import Turbine, llh_to_enu, nearest_city

# (label, metric keys, decimals)
ROWS = [
    ("Mean C/N0, L1 band (dB-Hz)", ["cno_L1"], 1),
    ("Mean C/N0, L2 band (dB-Hz)", ["cno_L2"], 1),
    ("Mean signals tracked, L1 band", ["ntrk_L1"], 2),
    ("Mean signals tracked, L2 band", ["ntrk_L2"], 2),
    ("Cycle slips per hour, L1 band", ["slips_L1"], 1),
    ("Cycle slips per hour, L2 band", ["slips_L2"], 1),
    ("Losses of lock per hour, L1 / L2 (10 s to 10 min)", ["losses_L1", "losses_L2"], 1),
    ("Code multipath RMS, MP1 (m)", ["mp_L1"], 2),
    ("Code multipath RMS, MP2 (m)", ["mp_L2"], 2),
    ("Code multipath, typical, MP1 / MP2 (m)", ["mptyp_L1", "mptyp_L2"], 2),
    ("Pseudorange residual RMS, L1 / L2 (m, NAV-SIG)", ["prres_L1", "prres_L2"], 2),
    ("Tracked signals used in fix, L1 / L2 (%)", ["sig_used_L1", "sig_used_L2"], 1),
    ("Mean satellites used", ["nused"], 2),
    ("Mean PDOP", ["pdop"], 2),
    ("3D fix availability (%)", ["fix"], 1),
    ("Horizontal error: mean / RMS / 95% (m)", ["h_mean", "h_rms", "h_95"], 2),
    ("Vertical error: mean / RMS / 95% (m)", ["v_mean", "v_rms", "v_95"], 2),
    ("Horizontal velocity error RMS (m/s)", ["vel_rms"], 3),
    ("Mean reported hAcc / vAcc (m)", ["hacc", "vacc"], 2),
    ("Mean reported E / N / U σ (m, NAV-COV)", ["cov_e", "cov_n", "cov_u"], 2),
    ("Jamming indicator, mean / max", ["jam_mean", "jam_max"], 1),
    ("Receiver CPU mean / peak (%, MON-SYS)", ["cpu_mean", "cpu_max"], 0),
    ("Receiver temperature mean / max (°C)", ["temp_mean", "temp_max"], 1),
]
SPOOF_LABEL = {0: "unknown / off", 1: "no spoofing", 2: "spoofing indicated", 3: "multiple spoofing"}


def _spoof_str(v):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "not logged"
    return SPOOF_LABEL.get(int(v), str(int(v)))
BASELINE_ROWS = [r for r in ROWS if r[1][0] in ("cno_L1", "cno_L2", "slips_L1", "slips_L2", "losses_L1", "mp_L1", "mp_L2", "mptyp_L1", "nused")] + [
    ("Horizontal error RMS (m)", ["h_rms"], 2), ("Vertical error RMS (m)", ["v_rms"], 2), ("Horizontal velocity error RMS (m/s)", ["vel_rms"], 3)]


def _num(v, d, sign=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def _cells(m, keys, d, sign=False):
    return " / ".join(_num(m.get(k), d, sign) for k in keys)


def _diff(a, b):
    return {k: (a[k] - b[k]) for k in a if isinstance(a[k], (int, float)) and isinstance(b.get(k), (int, float))}


CONST_HEAD = ["Constellation", "Satellites", "L1 obs.", "L1 C/N0 (dB-Hz)", "L2 obs.", "L2 C/N0 (dB-Hz)", "Cycle slips"]
INV_HEAD = ["Message", "Count", "Logged per second", "Configured per second", "Check"]


def _const_rows(ds, arr):
    """One row per constellation: what was tracked above the elevation mask, and how strongly."""
    raw, rows = ds.raw, []
    for g, (name, _) in figures.CONST.items():
        sel = arr["sky"] & (raw["gnss"] == g)
        if sel.any():
            l1, l2 = sel & (raw["band"] == 0), sel & (raw["band"] == 1)
            cno = lambda x: _num(float(raw["cno"][x].mean()) if x.any() else float("nan"), 1)
            rows.append((name, len(np.unique(raw["sv"][sel])), f"{int(l1.sum()):,}", cno(l1), f"{int(l2.sum()):,}", cno(l2), int((arr["slip"] & sel).sum())))
    return rows


def _inventory(full, t0, t1):
    """Message counts over the whole file against the configured rates: (logging run in seconds, table rows)."""
    meta = full.meta
    dur = 0.0
    if meta.get("start_utc") and meta.get("stop_utc"):
        try:
            dur = (dt.datetime.fromisoformat(meta["stop_utc"]) - dt.datetime.fromisoformat(meta["start_utc"])).total_seconds()
        except ValueError:
            dur = 0.0
    if dur <= 0:
        # clock times are unreliable until the first signal (1980, or days out), so those epochs are counted, not timed
        raw, pvt = full.raw["tk"], full.pvt["tk"]
        lo, hi = (int(raw.min()), max(int(raw.max()), int(pvt.max(initial=0)))) if len(raw) else (t0, t1)
        dur = (hi - lo + int((pvt < lo).sum()) * full.dt_ms) / 1000
    rows = []
    for name, n in sorted(full.msg_counts.items(), key=lambda kv: -kv[1]):
        exp = MSG_RATE.get(name)
        exp = full.rate_hz if exp == "rate" else exp
        rows.append((name, f"{n:,}", f"{n / dur:.2f}" if dur > 0 else "n/a", "event driven" if exp is None else f"{exp:g}",
                     "" if exp is None or dur <= 0 else ("ok" if n >= 0.95 * exp * dur else "LOW")))
    return dur, rows


def _place(ds):
    """(coordinates, nearest city) of the antenna: the median of the valid fixes."""
    good = analysis.valid_fix(ds.pvt["fix"], ds.pvt["flags"])
    if not good.any():
        return "no valid fix", "no valid fix"
    lat, lon = float(np.median(ds.pvt["lat"][good])), float(np.median(ds.pvt["lon"][good]))
    return f"{lat:.5f}, {lon:.5f}", nearest_city(lat, lon)


def _notes(ds, who=""):
    """Plain notes on things in one receiver's data that change how its numbers read."""
    out = []
    mv = analysis.movement(ds)
    if mv:
        fix = (f" The longest stretch in one place is {ds.utc(mv['start']):%Y-%m-%dT%H:%M:%S} to {ds.utc(mv['stop']):%Y-%m-%dT%H:%M:%S} UTC; "
               "rerun with those times after --window for static results.") if mv["start"] else ""
        out.append(("note", f"The {who}position moved up to {mv['max_m']:.0f} m from its median during this window: either the antenna was moved or reception was poor. "
                            f"The position, multipath and slip figures include that.{fix}"))
    for (g, s), n in ds.code_only.items():
        out.append(("note", f"{figures.CONST[g][0] if g in figures.CONST else 'Constellation ' + str(g)} signal type {s} is left out: the {who}receiver never "
                            f"had a valid carrier phase on it ({n:,} observations in the file)."))
    return out


DIR_HEAD = ["Direction", "L1 C/N0 (dB-Hz)", "L1 cycle slips", "L2 C/N0 (dB-Hz)", "L2 cycle slips"]
DIR_NOTE = ("Signals 5 to 20 degrees above the horizon, by the direction of the satellite. A side that is much weaker, or has far more "
            "slips, than the others points to something there (an obstruction, a tilted antenna or interference); the table cannot say which.")


def _direction_rows(ds, arr):
    """Low-elevation C/N0 and slips per compass quadrant and band."""
    raw = ds.raw
    quad = ((np.nan_to_num(raw["az"]) + 45) % 360) // 90
    low = arr["sky"] & (raw["el"] >= analysis.MIN_EL) & (raw["el"] < 20)
    rows = []
    for q, name in enumerate(("North", "East", "South", "West")):
        row = [name]
        for band in (0, 1):
            sel = low & (quad == q) & (raw["band"] == band)
            row += [_num(float(raw["cno"][sel].mean()), 1), f"{int(arr['slip'][sel].sum()):,}"] if sel.any() else ["n/a", "n/a"]
        rows.append(tuple(row))
    return rows


def _hm(t):
    return t.strftime("%H:%M:%S")


def run(fp_path, rf_path, site=None, out_dir="report", base_fp=None, base_rf=None, formats=("html", "docx", "pdf"), progress=print,
        window=None, base_window=None):
    """Analyse the files and write the report. Returns {format: path}. `window` and `base_window` are optional
    (start, end) UTC datetimes that cut the main and baseline sessions out of longer recordings."""
    site = site or {}
    os.makedirs(out_dir, exist_ok=True)
    progress(f"Reading {os.path.basename(fp_path)}")
    fp = analysis.load_ubx(fp_path)
    progress(f"Reading {os.path.basename(rf_path)}")
    rf = analysis.load_ubx(rf_path)
    sf, sr = dict(site.get("footprint", {})), dict(site.get("reference", {}))
    for k in ("distance_to_tower_m", "bearing_to_tower_deg", "antenna_height_m"):
        if sf.get(k) in (None, "") and fp.meta.get(k) not in (None, ""):
            sf[k] = float(fp.meta[k])
    st = dict(site.get("turbine", {}))
    for k in ("hub_height_m", "rotor_diameter_m"):
        if st.get(k) in (None, "") and fp.meta.get(k) not in (None, ""):
            st[k] = float(fp.meta[k])
    geom = "measured" if sf.get("distance_to_tower_m") not in (None, "") and sf.get("bearing_to_tower_deg") not in (None, "") else None
    if geom is None and all(st.get(k) not in (None, "") for k in ("tower_lat", "tower_lon", "hub_height_m", "rotor_diameter_m")):
        # distance and bearing from the turbine's published coordinates and the antenna's own position
        good = analysis.valid_fix(fp.pvt["fix"], fp.pvt["flags"])
        ant = tuple(sf["reference_llh"]) if sf.get("reference_llh") else (
            (float(fp.pvt["lat"][good].mean()), float(fp.pvt["lon"][good].mean()), float(fp.pvt["h"][good].mean())) if good.any() else None)
        if ant is not None:
            e, n, _ = llh_to_enu(float(st["tower_lat"]), float(st["tower_lon"]), ant[2], ant)
            sf["distance_to_tower_m"], sf["bearing_to_tower_deg"] = round(float(np.hypot(e, n)), 1), round(float(np.degrees(np.arctan2(e, n)) % 360), 1)
            geom = "coordinates"
    turbine = Turbine.from_site(dict(turbine=st, footprint=sf))
    if turbine is None:
        geom = None
    simulated = bool(fp.meta.get("simulated") or rf.meta.get("simulated"))
    stamp = "SIMULATED DATA" if simulated else ""

    t0, t1 = fp.clamp(*analysis.common_window(fp, rf), window, "main session")
    fpt, rft = fp.trim(t0, t1), rf.trim(t0, t1)
    progress("Computing metrics")
    ref_f = tuple(sf["reference_llh"]) if sf.get("reference_llh") else None
    ref_r = tuple(sr["reference_llh"]) if sr.get("reference_llh") else None
    progress("Searching for blade-rate modulation")
    search = analysis.blade_search(fpt, rft)
    aff = analysis.affected_fn(search) if turbine is None and search["detected"] else None
    mf, af = analysis.metrics(fpt, turbine, ref_f, aff)
    mr, ar = analysis.metrics(rft, turbine, ref_r, aff)
    pair = analysis.pair_metrics(fpt, rft, af, ar)
    d = _diff(mf, mr)
    integ_f, integ_r = analysis.integrity(fp, t0, t1), analysis.integrity(rf, t0, t1)

    base = None
    if base_fp and base_rf:
        progress("Reading baseline files")
        ba, bb = analysis.load_ubx(base_fp), analysis.load_ubx(base_rf)
        b0, b1 = ba.clamp(*analysis.common_window(ba, bb), base_window, "baseline")
        bat, bbt = ba.trim(b0, b1), bb.trim(b0, b1)
        ma, baf = analysis.metrics(bat, None, None)
        mb, bar = analysis.metrics(bbt, None, None)
        bpair = analysis.pair_metrics(bat, bbt, baf, bar)
        bsearch = analysis.blade_search(bat, bbt)
        base = dict(search=bsearch, a=ma, b=mb, pair=bpair, diff={k: abs(v) for k, v in _diff(ma, mb).items()}, minutes=(b1 - b0) / 60000,
                    start=ba.utc(b0), stop=ba.utc(b1), names=(ba.meta.get("receiver_id") or ba.name, bb.meta.get("receiver_id") or bb.name))
    bd = base["diff"] if base else {}
    bp = base["pair"] if base else {}

    log = fp.fieldlog or site.get("field_log") or []
    fbp = analysis.fieldlog_blade_freq(log)
    blade = analysis.blade_analysis(search, fbp)
    # how the affected subset of observations is defined, and what to call it
    zone = "behind the rotor" if turbine else "in blade-modulated windows"

    progress("Drawing figures")
    figdir = os.path.join(out_dir, "figures")
    os.makedirs(figdir, exist_ok=True)
    figs = dict(
        sky=figures.fig_sky_cn0(fpt, rft, af, ar, turbine, figdir, stamp, search["segments"]),
        elev=figures.fig_cn0_elevation(fpt, rft, af, ar, turbine, figdir, stamp),
        slips=figures.fig_slips(fpt, rft, af, ar, turbine, figdir, stamp, search["segments"]),
        pos=figures.fig_position(fpt, rft, af, ar, mf, mr, figdir, stamp),
        sats=figures.fig_sats_pdop(fpt, rft, figdir, stamp),
        rf=figures.fig_spectrum(fpt, rft, figdir, stamp),
    )

    # ---------- narrative: evidence first, per receiver and then the differences; judgement is left to the engineer ----------
    B = []
    test = site.get("test", {})
    start, stop = fp.utc(t0), fp.utc(t1)
    hours = (t1 - t0) / 3.6e6
    title = test.get("title") or "Wind Turbine GNSS Field Test Report"
    B.append(("title", title))
    B.append(("meta", f"Test date {start:%A %d %B %Y} · generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC by turbine_gnss {__version__}"))
    if simulated:
        B.append(("warn", "SIMULATED DATA. At least one input file came from the simulator. Every number and figure in this report is fictitious."))
    if fp.rate_hz != rf.rate_hz:
        B.append(("warn", f"Different logging rates: footprint logged at {fp.rate_hz:g} Hz and reference at {rf.rate_hz:g} Hz."))
    B.append(("note", "This report presents the data as evidence: each receiver on its own (Parts 2 and 3), then footprint minus reference (Part 4). "
                      "Text is generated from the data by fixed rules and states measurements, not conclusions. Sections marked [Engineer] are for a person's judgement."))
    B.append(("toc",))

    has_rotor = mf["rotor_fraction"] > 0
    rot_drop = (mr["cno_rotor_L1"] - mf["cno_rotor_L1"]) if has_rotor else float("nan")
    modulated = search["detected"]
    slip_total_f = mf["slipcount_L1"] + mf["slipcount_L2"]
    slip_total_r = mr["slipcount_L1"] + mr["slipcount_L2"]
    slip_rotor = mf["slipcount_rotor_L1"] + mf["slipcount_rotor_L2"]
    tw = lambda m, k, default="not recorded": str(m.get(k)) if m.get(k) not in (None, "") else default
    unit = lambda m, k, u, default="not recorded": f"{m[k]} {u}" if m.get(k) not in (None, "") else default
    vs_base = lambda k, dec: (f"baseline difference {_num(bd.get(k), dec)}" if base else "no baseline run")
    rx_f = tw(fp.meta, "receiver_id", fp.uid or fp.name)
    rx_r = tw(rf.meta, "receiver_id", rf.uid or rf.name)

    B.append(("h1", "Part 1. Test overview"))
    B.append(("h2", "1.1 Summary of the data"))
    rate_desc = f"{fp.rate_hz:g} Hz" if fp.rate_hz == rf.rate_hz else f"{fp.rate_hz:g} Hz (footprint) and {rf.rate_hz:g} Hz (reference)"
    B.append(("p", f"Two receivers logged {hours * 60:.0f} minutes of concurrent data from {_hm(start)} to {_hm(stop)} UTC at {rate_desc}: "
                   f"receiver {rx_f} as the footprint unit and receiver {rx_r} as the reference unit. "
                   + (f"The footprint antenna was {sf['distance_to_tower_m']:g} m from the tower on a bearing of {sf['bearing_to_tower_deg']:g} degrees to it"
                      + (", computed from the turbine coordinates in the site file." if geom == "coordinates" else ".") if turbine else
                      "No turbine measurements were taken. Signals are split into affected and unaffected from the data alone: two-minute windows whose signal strength is modulated at a blade-like rate that the reference receiver does not see." if modulated else
                      "No turbine measurements were taken and the blade-rate search flagged nothing, so results are not split into affected and unaffected signals.")))
    B.append(("table", ["Quantity", "Footprint", "Reference", "Footprint minus reference"], [
        ("Epochs logged / expected", f"{integ_f['logged']:,} / {integ_f['expected']:,}", f"{integ_r['logged']:,} / {integ_r['expected']:,}", ""),
        ("Mean C/N0, L1 / L2 (dB-Hz)", _cells(mf, ["cno_L1", "cno_L2"], 1), _cells(mr, ["cno_L1", "cno_L2"], 1), _cells(d, ["cno_L1", "cno_L2"], 1, True)),
        ("Matched ΔC/N0 mean, L1 / L2 (dB)", "", "", _cells(pair, ["mcno_mean_L1", "mcno_mean_L2"], 2, True)),
        ("Tracking availability vs. ref, L1 / L2 (%)", _cells(pair, ["avail_L1", "avail_L2"], 1), "100.0 / 100.0", ""),
        ("Signals tracked per epoch, L1 / L2", _cells(mf, ["ntrk_L1", "ntrk_L2"], 1), _cells(mr, ["ntrk_L1", "ntrk_L2"], 1), _cells(d, ["ntrk_L1", "ntrk_L2"], 1, True)),
        ("Cycle slips, L1 / L2 (count)", f"{mf['slipcount_L1']} / {mf['slipcount_L2']}", f"{mr['slipcount_L1']} / {mr['slipcount_L2']}",
         f"{mf['slipcount_L1'] - mr['slipcount_L1']:+d} / {mf['slipcount_L2'] - mr['slipcount_L2']:+d}"),
        ("Code multipath RMS, MP1 / MP2 (m)", _cells(mf, ["mp_L1", "mp_L2"], 2), _cells(mr, ["mp_L1", "mp_L2"], 2), _cells(d, ["mp_L1", "mp_L2"], 2, True)),
        ("Satellites used / PDOP", _cells(mf, ["nused", "pdop"], 2), _cells(mr, ["nused", "pdop"], 2), _cells(d, ["nused", "pdop"], 2, True)),
        ("3D fix availability (%)", _num(mf["fix"], 1), _num(mr["fix"], 1), _num(d.get("fix"), 1, True)),
        ("Horizontal / vertical RMS error (m)", _cells(mf, ["h_rms", "v_rms"], 2), _cells(mr, ["h_rms", "v_rms"], 2), _cells(d, ["h_rms", "v_rms"], 2, True)),
        ("Jamming indicator, mean / max", _cells(mf, ["jam_mean", "jam_max"], 1), _cells(mr, ["jam_mean", "jam_max"], 1), _cells(d, ["jam_mean", "jam_max"], 1, True)),
    ]))
    if math.isnan(mf["mp_L1"]) or math.isnan(mr["mp_L1"]):
        B.append(("note", "Code multipath is not available for at least one receiver: it needs the same satellite tracked on L1 and L2 for 30 s or more, and too few L2 signals were tracked (see the signals-per-epoch row)."))

    B.append(("h2", "1.2 Test record"))
    rec = [
        ("Test date (UTC)", f"{start:%A %d %B %Y}"),
        ("Footprint location (latitude, longitude)", _place(fpt)[0]),
        ("Footprint nearest city", _place(fpt)[1]),
        ("Reference location (latitude, longitude)", _place(rft)[0]),
        ("Reference nearest city", _place(rft)[1]),
        ("Personnel", tw(test, "personnel")),
        ("Turbine manufacturer and model", tw(st, "model")),
        ("Hub height / rotor diameter", f"{unit(st, 'hub_height_m', 'm')} / {unit(st, 'rotor_diameter_m', 'm')}"),
        ("Tower base coordinates", f"{st['tower_lat']}, {st['tower_lon']}" if st.get("tower_lat") not in (None, "") and st.get("tower_lon") not in (None, "") else "not recorded"),
        ("Footprint antenna: distance / bearing to tower", f"{unit(sf, 'distance_to_tower_m', 'm', 'not measured')} / {unit(sf, 'bearing_to_tower_deg', 'deg', 'not measured')}"),
        ("Footprint antenna position note", tw(sf, "position_note")),
        ("Turbine geometry source", {"measured": "measured on site", "coordinates": "computed from turbine coordinates and published dimensions"}.get(geom, "none: affected signals identified from the data")),
        ("Turbine state (observed)", tw(test, "turbine_state")),
        ("Footprint antenna height", unit(sf, "antenna_height_m", "m", unit(fp.meta, "antenna_height_m", "m"))),
        ("Reference antenna distance from turbine", unit(sr, "distance_from_turbine_km", "km")),
        ("Reference antenna height", unit(sr, "antenna_height_m", "m", unit(rf.meta, "antenna_height_m", "m"))),
        ("Receiver IDs (footprint / reference)", f"{rx_f} / {rx_r}"),
        ("Unit names (footprint / reference)", f"{tw(fp.meta, 'unit')} / {tw(rf.meta, 'unit')}"),
        ("Antennas (footprint / reference)", f"{tw(fp.meta, 'antenna')} / {tw(rf.meta, 'antenna')}"),
        ("Firmware (footprint / reference)", f"{(fp.ver or {}).get('fw') or tw(fp.meta, 'firmware')} / {(rf.ver or {}).get('fw') or tw(rf.meta, 'firmware')}"),
        ("Receiver configuration", tw(fp.meta, "config")),
        ("Baseline session (UTC)", f"{_hm(base['start'])} to {_hm(base['stop'])}" if base else "not run"),
        ("Main session, common window (UTC)", f"{_hm(start)} to {_hm(stop)}"),
        ("Data files", f"{fp.name} ({os.path.getsize(fp.path) / 1e6:.0f} MB); {rf.name} ({os.path.getsize(rf.path) / 1e6:.0f} MB)"),
        ("Weather", tw(test, "weather")),
    ]
    B.append(("table", ["Item", "Value"], rec))

    B.append(("h2", "1.3 Deviations from the plan"))
    B.append(("ul", [("", x) for x in test.get("deviations", [])]) if test.get("deviations") else ("p", "[Engineer] None recorded in the site file. List anything done differently from the test plan, or write \"None\"."))

    B.append(("h2", "1.4 Turbine state during the session"))
    if log:
        if fbp:
            B.append(("p", f"Blade-passing frequency from the field log: mean {fbp[0]:.2f} Hz, range {fbp[1]:.2f} to {fbp[2]:.2f} Hz ({fbp[0] * 20:.1f} rpm for a three-blade rotor)."))
        rows = []
        for r in log:
            try:
                f = f"{10 / float(r.get('seconds_for_10_blade_passes', '')):.2f}"
            except (ValueError, ZeroDivisionError):
                f = ""
            rows.append((r.get("time_utc", "")[11:19] or r.get("time_utc", ""), r.get("seconds_for_10_blade_passes", ""), f, r.get("nacelle_heading_deg", ""), r.get("wind", ""), r.get("note", "")))
        B.append(("table", ["Time (UTC)", "Seconds for 10 blade passes", "Blade-pass frequency (Hz)", "Nacelle heading (deg)", "Wind", "Notes"], rows))
    else:
        B.append(("p", f"No field log was kept. Observed state from the site file: {tw(test, 'turbine_state')}."))

    B.append(("h2", "1.5 Data integrity"))
    gaps = lambda g: "0" if not g["gaps"] else "; ".join(f"{n} epoch(s) at {_hm(t)}" for t, n in g["gaps"][:5]) + (f"; and {len(g['gaps']) - 5} more" if len(g["gaps"]) > 5 else "")
    ov = lambda g: "not logged" if g["overruns"] is None else str(g["overruns"]) + (" (transmit buffer errors flagged)" if g["tx_errors"] else "")
    clean = not integ_f["gaps"] and not integ_r["gaps"]
    B.append(("p", "Both files are complete over the common window." if clean else "At least one file has missing epochs; see the table. Metrics use the epochs each receiver logged inside the common window."))
    B.append(("table", ["Check", "Footprint", "Reference"], [
        ("Epochs expected / logged", f"{integ_f['expected']:,} / {integ_f['logged']:,}", f"{integ_r['expected']:,} / {integ_r['logged']:,}"),
        ("Epoch gaps", gaps(integ_f), gaps(integ_r)),
        ("Receiver port overruns (MON-COMMS)", ov(integ_f), ov(integ_r)),
        ("Spoofing detector peak (NAV-STATUS)", _spoof_str(mf["spoof_max"]), _spoof_str(mr["spoof_max"])),
        ("Receiver CPU peak / max temp (MON-SYS)",
         f"{_num(mf['cpu_max'], 0)}% / {_num(mf['temp_max'], 0)} °C" if not math.isnan(mf["cpu_max"]) else "not logged",
         f"{_num(mr['cpu_max'], 0)}% / {_num(mr['temp_max'], 0)} °C" if not math.isnan(mr["cpu_max"]) else "not logged"),
        ("Whole recording (UTC)", f"{_hm(fp.utc(fp.raw['tk'].min()))} to {_hm(fp.utc(fp.raw['tk'].max()))}", f"{_hm(rf.utc(rf.raw['tk'].min()))} to {_hm(rf.utc(rf.raw['tk'].max()))}"),
        ("Common time window used (UTC)", f"{_hm(start)} to {_hm(stop)}", f"{_hm(start)} to {_hm(stop)}"),
    ]))

    B.append(("h2", "1.6 Co-located baseline"))
    if base:
        B.append(("p", f"Both receivers ran side by side for {base['minutes']:.0f} minutes. The differences below show how far the two units differ in the same place; Part 4 lists them beside the main-session differences. They do not cover differences between the two sites (trees, buildings, terrain) or between times of day. Position error here is measured about each receiver's own mean."))
        B.append(("table", ["Metric", f"Receiver {base['names'][0]}", f"Receiver {base['names'][1]}", "Difference"],
                  [(lab, _cells(base["a"], keys, dec + 1 if dec < 3 else dec), _cells(base["b"], keys, dec + 1 if dec < 3 else dec), _cells(base["diff"], keys, dec + 1 if dec < 3 else dec)) for lab, keys, dec in BASELINE_ROWS]))
    else:
        B.append(("p", "No baseline files were supplied. Without a co-located baseline differences between the two units cannot be separated from differences between the two sites."))

    # ---------- Parts 2 and 3: each receiver on its own ----------
    for part, letter, label, full, ds, arr, m in ((2, "F", "footprint", fp, fpt, af, mf), (3, "R", "reference", rf, rft, ar, mr)):
        B.append(("h1", f"Part {part}. {label.capitalize()} receiver"))
        B.append(("p", f"Receiver {tw(full.meta, 'receiver_id', full.name)}, file {full.name}. Everything in this part comes from this receiver alone, over the common window {_hm(start)} to {_hm(stop)} UTC."))
        B.append(("h2", f"{part}.1 Metrics"))
        B.append(("table", ["Metric", "Value"], [(lab, _cells(m, keys, dec)) for lab, keys, dec in ROWS]))
        if m["ref_is_mean"]:
            B.append(("note", "Position error is measured about the session's own mean position because no reference coordinates were supplied. It shows scatter only: a constant position bias would not appear."))
        B.append(("h2", f"{part}.2 Signals by constellation"))
        B.append(("table", CONST_HEAD, _const_rows(ds, arr)))
        B.extend(_notes(ds, f"{label} "))
        B.append(("p", DIR_NOTE))
        B.append(("table", DIR_HEAD, _direction_rows(ds, arr)))
        B.append(("h2", f"{part}.3 Messages logged"))
        dur, inv = _inventory(full, t0, t1)
        B.append(("p", f"Every message in the file, over the whole logging run ({dur / 60:.1f} minutes). \"LOW\" marks a message logged at under 95% of its configured rate."))
        B.append(("table", INV_HEAD, inv))
        B.append(("h2", f"{part}.4 Figures"))
        for i, (path, cap) in enumerate(figures.data_figures(ds, arr, m, figdir, label, stamp), start=1):
            B.append(("img", path, f"Figure {letter}{i}. {cap}"))

    # ---------- Part 4: differences ----------
    B.append(("h1", "Part 4. Differences: footprint minus reference"))
    B.append(("p", "Every difference is footprint minus reference over the common window. Where a figure matches the two sites, it compares the same satellite over the same time bin, so satellite geometry and transmit power cancel."))
    B.append(("h2", "4.1 Metric differences"))
    if turbine:
        B.append(("p", f"{mf['sats_rotor']} satellites passed behind the rotor disc and {mf['sats_tower']} behind the tower; {100 * mf['rotor_fraction']:.0f}% of footprint observations were behind the rotor."))
    B.append(("table", ["Metric", "Footprint", "Reference", "Difference", "Baseline difference"],
              [(lab, _cells(mf, keys, dec), _cells(mr, keys, dec), _cells(d, keys, dec, True), _cells(bd, keys, dec) if base else "not run") for lab, keys, dec in ROWS]))
    if mf["ref_is_mean"] or mr["ref_is_mean"]:
        B.append(("note", "Position error is measured about each session's own mean position because no reference coordinates were supplied. It shows scatter only: a constant position bias would not appear."))
    B.append(("p", "Matched-satellite metrics below compare the same satellite over the same time bin at both sites. "
                   "The C/N0 difference covers only signals both receivers tracked, so a signal lost completely at one site is not in it; "
                   "tracking availability shows those losses. Read the two together:"))
    B.append(("table", ["Matched metric (same satellite, same time)", "Main session", "Co-located baseline"], [
        ("Matched L1 C/N0 diff: mean / median / 5th pct (dB)", _cells(pair, ["mcno_mean_L1", "mcno_med_L1", "mcno_p05_L1"], 2, True),
         _cells(bp, ["mcno_mean_L1", "mcno_med_L1", "mcno_p05_L1"], 2, True) if base else "not run"),
        ("Matched L2 C/N0 diff: mean / median / 5th pct (dB)", _cells(pair, ["mcno_mean_L2", "mcno_med_L2", "mcno_p05_L2"], 2, True),
         _cells(bp, ["mcno_mean_L2", "mcno_med_L2", "mcno_p05_L2"], 2, True) if base else "not run"),
        ("Tracking availability vs. reference, L1 / L2 (%)", _cells(pair, ["avail_L1", "avail_L2"], 1),
         _cells(bp, ["avail_L1", "avail_L2"], 1) if base else "not run"),
    ]))
    if has_rotor:
        B.append(("p", f"Split between observations {zone} ({100 * mf['rotor_fraction']:.0f}% of footprint observations) and the rest of the sky:"))
        B.append(("table", ["Metric", zone.capitalize(), "Rest of sky"], [
            ("Matched ΔC/N0 mean, L1 / L2 (dB)", _cells(pair, ["mcno_rotor_L1", "mcno_rotor_L2"], 2, True), _cells(pair, ["mcno_clear_L1", "mcno_clear_L2"], 2, True)),
            ("Tracking availability vs. ref, L1 / L2 (%)", _cells(pair, ["avail_rotor_L1", "avail_rotor_L2"], 1), _cells(pair, ["avail_clear_L1", "avail_clear_L2"], 1)),
            ("Footprint mean C/N0, L1 / L2 (dB-Hz)", _cells(mf, ["cno_rotor_L1", "cno_rotor_L2"], 1), _cells(mf, ["cno_clear_L1", "cno_clear_L2"], 1)),
            ("Reference mean C/N0, L1 / L2 (dB-Hz)", _cells(mr, ["cno_rotor_L1", "cno_rotor_L2"], 1), _cells(mr, ["cno_clear_L1", "cno_clear_L2"], 1)),
            ("Code multipath RMS MP1 / MP2, footprint (m)", _cells(mf, ["mp_rotor_L1", "mp_rotor_L2"], 2), _cells(mf, ["mp_clear_L1", "mp_clear_L2"], 2)),
            ("Code multipath RMS MP1 / MP2, reference (m)", _cells(mr, ["mp_rotor_L1", "mp_rotor_L2"], 2), _cells(mr, ["mp_clear_L1", "mp_clear_L2"], 2)),
            ("Cycle slips L1 / L2, footprint (count)", f"{mf['slipcount_rotor_L1']} / {mf['slipcount_rotor_L2']}", f"{mf['slipcount_clear_L1']} / {mf['slipcount_clear_L2']}"),
            ("Cycle slips L1 / L2, reference (count)", f"{mr['slipcount_rotor_L1']} / {mr['slipcount_rotor_L2']}", f"{mr['slipcount_clear_L1']} / {mr['slipcount_clear_L2']}"),
        ]))
        if not turbine:
            B.append(("note", "The modulated windows were selected because their signal strength dips, so lower C/N0 inside them is expected by construction. Cycle slips and multipath in those windows are independent of the selection."))

    n = [0]

    def fig(path, cap):
        if path:
            n[0] += 1
            B.append(("img", path, f"Figure D{n[0]}. {cap}"))

    B.append(("h2", "4.2 Signal strength"))
    fig(figs["sky"], "L1 and L2 C/N0 on the sky at both sites, and footprint minus reference for matching 30 second bins."
        + (" The black outline is the rotor disc and tower as seen from the footprint antenna." if turbine else "")
        + (" Black rings mark two-minute windows flagged by the blade-rate search." if modulated else ""))
    fig(figs["elev"], "Mean C/N0 against elevation at both sites, per band." + (" The shaded span is the range of elevations the rotor covers." if turbine else ""))
    fig(figures.fig_x_cn0(fpt, rft, af, ar, figdir, stamp), "C/N0 difference for the same satellite over the same 30 seconds: its distribution, and how it varies with elevation and with time.")
    fig(figures.fig_x_cn0_sats(fpt, rft, af, ar, figdir, stamp), "L1 and L2 C/N0 difference per satellite against time. A site effect shows as colour on particular satellites at particular times; a receiver or antenna offset shows as the same colour everywhere.")
    fig(figures.fig_x_azimuth(fpt, rft, af, ar, turbine, figdir, stamp), "Matched C/N0 difference, tracking availability relative to reference, and cycle slips binned by azimuth."
        + (" The shaded band marks the rotor's azimuth span." if turbine else ""))
    B.append(("h2", "4.3 Tracking, cycle slips and multipath"))
    fig(figures.fig_x_tracking(fpt, rft, figdir, stamp), "Signals tracked per epoch at both sites, and the differences in signals tracked, satellites used and PDOP.")
    fig(figs["slips"], f"Cycle slip locations on the sky. Footprint: {slip_total_f} slips" + (f", {slip_rotor} of them {zone}" if has_rotor else "") + f". Reference: {slip_total_r} slips."
        + (" Black rings mark two-minute windows flagged by the blade-rate search." if modulated else ""))
    fig(figures.fig_x_slips(fpt, rft, af, ar, figdir, stamp), "Cycle slips against time at both sites: running total per band, and slips per minute.")
    fig(figures.fig_x_multipath(fpt, rft, af, ar, turbine, figdir, stamp), "Dual-frequency code multipath RMS (MP1, MP2) at both sites against elevation, azimuth and time.")
    fig(figures.fig_x_signals(fpt, rft, af, ar, figdir, stamp), "Signal quality and solution usage: NAV-SIG pseudorange residual RMS, RXM-RAWX reported pseudorange stdev, and fraction of tracked signals used in the navigation solution.")
    B.append(("h2", "4.4 Navigation solution"))
    fig(figs["pos"], "Horizontal position error scatter at each site, and horizontal error against time. Axes are scaled to the bulk of the data; larger values run off the top.")
    fig(figures.fig_x_position(fpt, rft, af, ar, figdir, stamp), "Footprint position error minus reference position error at matching seconds, the cumulative distributions of horizontal and vertical error at each site, and the accuracy each receiver reported. Errors common to both sites (satellite orbits and clocks, atmosphere) cancel in the difference.")
    fig(figs["sats"], "Satellites used and PDOP against time at both sites.")
    B.append(("h2", "4.5 RF environment"))
    if figs["rf"]:
        fig(figs["rf"], "Mean RF spectrum per RF block (MON-SPAN) at both sites, and footprint minus reference.")
    else:
        B.append(("p", "The RF spectrum comparison was not produced: MON-SPAN was not logged by both receivers."))
    fig(figures.fig_x_rf(fpt, rft, figdir, stamp), "RF front-end state at both sites against time: AGC gain, noise level and jamming indicator, per RF block.")

    B.append(("h2", "4.6 Evidence for each study question"))
    B.append(("table", ["Question", "Measured", "Where to look"], [
        ("1. Does the turbine block or weaken signals?",
         f"Matched L1 C/N0 diff {_num(pair['mcno_mean_L1'], 2, True)} dB (5th pct {_num(pair['mcno_p05_L1'], 1, True)} dB"
         + (f"; baseline {_num(bp['mcno_mean_L1'], 2, True)} dB)" if base else ")")
         + f"; tracking availability vs. reference {_num(pair['avail_L1'], 1)}% (L1) / {_num(pair['avail_L2'], 1)}% (L2)."
         + (f" {zone.capitalize()}: matched L1 ΔC/N0 {_num(pair['mcno_rotor_L1'], 2, True)} dB, availability {_num(pair['avail_rotor_L1'], 1)}%." if has_rotor else ""),
         "Figures D1 to D5; F1 to F3, R1 to R3"),
        ("2. Does the rotor modulate the signals?",
         (f"No automated verdict (search counts are in metrics.json): {search['n_hit']} two-minute windows flagged near {search['f_med']:.2f} Hz "
          f"(ringed on D1 and D7). Inspect individual satellites for periodic C/N0 dips absent at the reference.") if modulated else
         "No automated verdict (blade-rate search flagged 0 windows; counts in metrics.json). A rotor in the signal path shows as a periodic dip in one satellite's C/N0 that the reference does not share.",
         "Figures D1, D4, D7; the C/N0 per satellite figures in Parts 2 and 3"),
        ("3. Does the turbine increase cycle slips and multipath?",
         f"L1 cycle slips {mf['slipcount_L1']} against {mr['slipcount_L1']} ({mf['slips_L1']:.1f} against {mr['slips_L1']:.1f} per hour; {vs_base('slips_L1', 1)}). "
         f"MP1 RMS {_num(mf['mp_L1'], 2)} against {_num(mr['mp_L1'], 2)} m ({vs_base('mp_L1', 2)}); "
         f"NAV-SIG L1 pseudorange residual RMS {_num(mf['prres_L1'], 2)} against {_num(mr['prres_L1'], 2)} m."
         + (f" {slip_rotor} of the {slip_total_f} footprint slips fell in the {100 * mf['rotor_fraction']:.0f}% of observations {zone}." if has_rotor and slip_total_f else ""),
         "Section 4.3; the slip and multipath figures in Parts 2 and 3"),
        ("4. Does this change the navigation solution?",
         f"Horizontal RMS {_num(mf['h_rms'], 2)} against {_num(mr['h_rms'], 2)} m ({_num(d.get('h_rms'), 2, True)} m; {vs_base('h_rms', 2)}). "
         f"Vertical RMS {_num(mf['v_rms'], 2)} against {_num(mr['v_rms'], 2)} m ({_num(d.get('v_rms'), 2, True)} m; {vs_base('v_rms', 2)}). "
         f"Satellites used {_num(mf['nused'], 1)} against {_num(mr['nused'], 1)}; 3D fix {_num(mf['fix'], 1)}% against {_num(mr['fix'], 1)}%; reported hAcc {_num(mf['hacc'], 2)} against {_num(mr['hacc'], 2)} m.",
         "Section 4.4; the position figures in Parts 2 and 3"),
    ]))

    B.append(("h1", "Part 5. Engineer's assessment"))
    B.append(("h2", "5.1 Results by turbine state"))
    B.append(("p", "[Engineer] Not produced automatically. If controlled turbine states were run (plan section 7), rerun this tool on each state's time window and compare the Part 4 tables. Stopped, running and stopped again at the same antenna position is the strongest evidence of a turbine effect, because the site stays the same."))
    B.append(("h2", "5.2 Discussion"))
    B.append(("p", "[Engineer] Interpret the evidence in section 4.6 for each question: which differences exceed the baseline, whether the site itself (obstructions, terrain) could explain them, which effects matter for the customer's use, and anything in the field log (vehicles, weather, turbine behaviour) that could explain a result."))
    B.append(("h2", "5.3 Conclusions and recommendations"))
    B.append(("p", "[Engineer] State the conclusions for the customer and the recommended follow-up testing."))
    B.append(("h2", "5.4 Limits of this data"))
    B.append(("p", "These results describe one turbine, one antenna position, one receiver type and one session. They do not show how the effect changes with distance, bearing, turbine state or positioning mode."))
    if not base:
        B.append(("p", "No co-located baseline was run, so differences between the two units (receiver, antenna, cable) cannot be separated from differences between the two sites."))
    if not turbine and not modulated:
        B.append(("p", "Turbine dimensions, rotor speed and rotor direction were not measured and no blade-rate modulation was found, so no signals were identified as affected and no effect is attributed to the turbine. "
                       "Signals the turbine blocked or reflected without modulating them would not be found by this search."))
    elif not turbine:
        B.append(("p", "Turbine dimensions, rotor speed and rotor direction were not measured, so the affected set is defined by the blade-rate search alone. "
                       "Signals the turbine blocked or reflected without modulating them are not in the affected set, so the figures for that set understate the turbine's total reach."))

    B.append(("h1", "Part 6. Method and files"))
    files = [("", f"Footprint file: {fp.name}"), ("", f"Reference file: {rf.name}")]
    if base:
        files += [("", f"Baseline files: {os.path.basename(base_fp)}; {os.path.basename(base_rf)}")]
    files += [("", f"Analysis: turbine_gnss {__version__}; cycle slips counted as losses of carrier lock lasting up to 10 s, longer ones (to 10 minutes) as losses of lock; typical multipath is 1.4826 times the median size, which a few outliers do not set; multipath from dual-frequency code-minus-carrier combinations with the mean removed per arc (arcs under 30 s dropped); observations below {analysis.MIN_EL:g} degrees elevation excluded; blade-rate search over two-minute windows of each satellite's L1 C/N0 (a line between 0.2 and 2 Hz more than 10 times the band median and 4 times the level around it, absent at the reference; at least three windows agreeing on the rate within 20%, at least half of them within 45 degrees of azimuth of one direction)."),
              ("", "Position, velocity and reported-accuracy figures, and the PDOP and hAcc/vAcc metrics, use only epochs the receiver flagged as a valid fix (gnssFixOK)."),
              ("", "Reference coordinates: " + ("supplied in the site file" if not (mf["ref_is_mean"] or mr["ref_is_mean"]) else "session mean position (scatter only)") + "."),
              ("", "[Engineer] Attach site photos, sky-view photos and the scanned field log sheets.")]
    B.append(("ul", files))

    out = {}
    stem = os.path.join(out_dir, f"turbine_gnss_report_{start:%Y%m%d}")
    for fmt, fn in (("html", write_html), ("docx", write_docx), ("pdf", write_pdf)):
        if fmt in formats:
            progress(f"Writing {fmt.upper()}")
            out[fmt] = fn(B, f"{stem}.{fmt}")
    # written last: the batch run takes this file to mean the report is complete
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(dict(footprint=mf, reference=mr, difference=d, pair=pair, baseline_difference=bd, baseline_pair=bp,
                       blade=dict(sat=blade["sat"], peak_hz=blade["peak"], ratio=blade["ratio"]) if blade else None,
                       search={k: v for k, v in search.items() if k not in ("segments", "A", "B")}, baseline_search_hits=base["search"]["n_hit"] if base else None,
                       geometry=dict(source=geom, distance_m=sf.get("distance_to_tower_m"), bearing_deg=sf.get("bearing_to_tower_deg")),
                       window_utc=[start.isoformat(), stop.isoformat()]), f, indent=1, default=str)
    out["metrics"] = os.path.join(out_dir, "metrics.json")
    return out


# expected output per second for each message under the logger's configuration (None: event driven)
MSG_RATE = {"RXM-RAWX": "rate", "NAV-PVT": "rate", "NAV-SAT": 1, "NAV-SIG": 1, "NAV-DOP": 1, "NAV-CLOCK": 1,
            "NAV-STATUS": 1, "NAV-COV": 1, "MON-RF": 1, "MON-COMMS": 1, "MON-SPAN": 0.1, "MON-SYS": 0.1,
            "RXM-SFRBX": None, "MON-VER": None, "SEC-UNIQID": None}


def run_single(path, site=None, out_dir="report", formats=("html", "docx", "pdf"), progress=print, window=None):
    """One receiver, no comparison: what was logged and how good it was. Returns {format: path}.
    `window` is an optional (start, end) UTC datetime pair to report on part of the recording."""
    site = site or {}
    os.makedirs(out_dir, exist_ok=True)
    progress(f"Reading {os.path.basename(path)}")
    full = analysis.load_ubx(path)
    analysis.require_raw(full)
    t0, t1 = full.clamp(int(full.raw["tk"].min()), int(full.raw["tk"].max()), window)
    ds = full.trim(t0, t1)   # records stamped before the receiver knew the time fall outside this window
    progress("Computing metrics")
    role = ds.meta.get("role")
    st = dict(site.get(role) or site.get("site") or {}) if role else dict(site.get("site") or site.get("footprint") or site.get("reference") or {})
    m, arr = analysis.metrics(ds, None, tuple(st["reference_llh"]) if st.get("reference_llh") else None)
    integ = analysis.integrity(full, t0, t1)
    stamp = "SIMULATED DATA" if ds.meta.get("simulated") else ""
    progress("Drawing figures")
    figdir = os.path.join(out_dir, "figures")
    os.makedirs(figdir, exist_ok=True)
    figs = figures.data_figures(ds, arr, m, figdir, "rx", stamp)

    test = site.get("test", {})
    tw = lambda d, k, default="not recorded": str(d.get(k)) if d.get(k) not in (None, "") else default
    start, stop = ds.utc(t0), ds.utc(t1)
    minutes = (t1 - t0) / 60000
    rx = tw(ds.meta, "receiver_id", ds.uid or ds.name)
    B = [("title", test.get("title") or "GNSS Receiver Data Report: single receiver")]
    B.append(("meta", f"Data date {start:%A %d %B %Y} · generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC by turbine_gnss {__version__}"))
    if stamp:
        B.append(("warn", "SIMULATED DATA. The input file came from the simulator. Every number and figure in this report is fictitious."))
    B.append(("note", "One receiver only. This report describes what the receiver logged and how well it performed. It makes no comparison between sites and draws no conclusion about a turbine."))
    B.append(("toc",))

    B.append(("h2", "1. Summary"))
    B.append(("ul", [
        ("Location: ", "{}; nearest city {}.".format(*_place(ds))),
        ("Session: ", f"{minutes:.1f} minutes of raw measurements from {_hm(start)} to {_hm(stop)} UTC at {ds.rate_hz:g} Hz, receiver {rx}."),
        ("Completeness: ", f"{integ['logged']:,} of {integ['expected']:,} epochs logged, {len(integ['gaps'])} gap(s)."),
        ("Signal: ", f"mean C/N0 {_num(m['cno_L1'], 1)} dB-Hz on L1 and {_num(m['cno_L2'], 1)} dB-Hz on L2, with {_num(m['ntrk_L1'], 1)} L1 and {_num(m['ntrk_L2'], 1)} L2 signals tracked per epoch."),
        ("Solution: ", f"valid 3D fix {_num(m['fix'], 1)}% of epochs, {_num(m['nused'], 1)} satellites used on average, mean PDOP {_num(m['pdop'], 2)}."),
        ("Position: ", f"horizontal RMS {_num(m['h_rms'], 2)} m and vertical RMS {_num(m['v_rms'], 2)} m about the "
                       + ("supplied reference position." if not m["ref_is_mean"] else "session mean (scatter only; a constant bias would not show).")),
        ("Tracking: ", f"{m['slipcount_L1'] + m['slipcount_L2']} cycle slips ({_num(m['slips_L1'], 0)} per hour on L1); code multipath RMS {_num(m['mp_L1'], 2)} m (MP1) and {_num(m['mp_L2'], 2)} m (MP2)."),
        ("RF: ", f"jamming indicator mean {_num(m['jam_mean'], 1)}, max {_num(m['jam_max'], 0)} (0 to 255)."),
    ]))

    B.append(("h2", "2. Test record"))
    B.append(("table", ["Item", "Value"], [
        ("Data date (UTC)", f"{start:%A %d %B %Y}"),
        ("Location (latitude, longitude)", _place(ds)[0]),
        ("Nearest city", _place(ds)[1]),
        ("Personnel", tw(test, "personnel")),
        ("Role recorded by the logger", tw(ds.meta, "role")),
        ("Receiver ID", rx),
        ("Module and firmware", f"{(ds.ver or {}).get('module') or tw(ds.meta, 'module')}, {(ds.ver or {}).get('fw') or tw(ds.meta, 'firmware')}"),
        ("Antenna", tw(ds.meta, "antenna")),
        ("Antenna height (m)", tw(st, "antenna_height_m", tw(ds.meta, "antenna_height_m"))),
        ("Antenna position note", tw(st, "position_note")),
        ("Receiver configuration", tw(ds.meta, "config")),
        ("Configuration saved to flash", {True: "yes", False: "no (RAM only)"}.get(ds.meta.get("persisted"), "not recorded")),
        ("Logger start / stop (UTC)", f"{tw(ds.meta, 'start_utc')} / {tw(ds.meta, 'stop_utc')}"),
        ("Window reported (UTC)", f"{_hm(start)} to {_hm(stop)}" + (" (chosen with --window)" if window else ", first to last raw measurement")),
        ("Data file", f"{ds.name} ({os.path.getsize(path) / 1e6:.1f} MB)"),
        ("Weather", tw(test, "weather")),
    ]))

    B.append(("h2", "3. Deviations from the plan"))
    B.append(("ul", [("", x) for x in test["deviations"]]) if test.get("deviations") else ("p", "[Engineer] None recorded in the site file."))

    B.append(("h2", "4. Data integrity"))
    gaps = "0" if not integ["gaps"] else "; ".join(f"{n} epoch(s) at {_hm(t)}" for t, n in integ["gaps"][:5]) + (f"; and {len(integ['gaps']) - 5} more" if len(integ["gaps"]) > 5 else "")
    B.append(("table", ["Check", "Result"], [
        ("RXM-RAWX epochs in the file / with at least one signal", f"{full.msg_counts.get('RXM-RAWX', 0):,} / {integ['logged']:,}"
         + ("" if full.msg_counts.get("RXM-RAWX", 0) == integ["logged"] else " (the rest are outside the reported window or came before the receiver tracked any signal)")),
        ("Epochs expected / logged, first to last signal", f"{integ['expected']:,} / {integ['logged']:,}"),
        ("Epoch gaps", gaps),
        ("Receiver port overruns (MON-COMMS)", "not logged" if integ["overruns"] is None else str(integ["overruns"]) + (" (transmit buffer errors flagged)" if integ["tx_errors"] else "")),
        ("Spoofing detector peak (NAV-STATUS)", _spoof_str(m["spoof_max"])),
        ("Receiver CPU peak / max temp (MON-SYS)", f"{_num(m['cpu_max'], 0)}% / {_num(m['temp_max'], 0)} °C" if not math.isnan(m["cpu_max"]) else "not logged"),
        ("Logger's own counts (epochs, gaps, overruns)", f"{tw(ds.meta, 'epochs')}, {tw(ds.meta, 'epoch_gaps')}, {tw(ds.meta, 'overruns')}"),
    ]))
    dur, inv = _inventory(full, t0, t1)
    B.append(("p", f"Every message in the file, over the whole logging run ({dur / 60:.1f} minutes). \"LOW\" marks a message logged at under 95% of its configured rate."))
    B.append(("table", INV_HEAD, inv))

    B.append(("h2", "5. Results"))
    B.append(("table", ["Metric", "Value"], [(lab, _cells(m, keys, dec)) for lab, keys, dec in ROWS]))
    B.append(("table", CONST_HEAD, _const_rows(ds, arr)))
    B.extend(_notes(ds))
    B.append(("p", DIR_NOTE))
    B.append(("table", DIR_HEAD, _direction_rows(ds, arr)))
    if m["ref_is_mean"]:
        B.append(("note", "Position error is measured about the session's mean position because no reference coordinates were supplied. It shows scatter only."))

    B.append(("h2", "6. Figures"))
    for i, (p, cap) in enumerate(figs, start=1):
        B.append(("img", p, f"Figure {i}. {cap}"))

    B.append(("h2", "7. Method"))
    B.append(("ul", [
        ("", f"Analysis: turbine_gnss {__version__}. Metrics use the raw measurement window; records stamped before the receiver had valid time are left out."),
        ("", f"Observations below {analysis.MIN_EL:g} degrees elevation are excluded. Cycle slips are losses of carrier lock lasting up to 10 s; longer ones, to 10 minutes, are listed as losses of lock. Typical multipath is 1.4826 times the median size, which a few outliers do not set. Multipath is the dual-frequency code-minus-carrier combination with the mean removed per arc; arcs under 30 s are dropped."),
        ("", "Position, velocity and reported-accuracy figures, and the PDOP and hAcc/vAcc metrics, use only epochs the receiver flagged as a valid fix (gnssFixOK). The DOP figure leaves out epochs with no solution."),
    ]))

    out = {}
    stem = os.path.join(out_dir, f"gnss_single_report_{start:%Y%m%d}")
    for fmt, fn in (("html", write_html), ("docx", write_docx), ("pdf", write_pdf)):
        if fmt in formats:
            progress(f"Writing {fmt.upper()}")
            out[fmt] = fn(B, f"{stem}.{fmt}")
    # written last: the batch run takes this file to mean the report is complete
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(dict(receiver=m, integrity=dict(expected=integ["expected"], logged=integ["logged"], gaps=len(integ["gaps"]), overruns=integ["overruns"]),
                       messages=full.msg_counts, window_utc=[start.isoformat(), stop.isoformat()]), f, indent=1, default=str)
    out["metrics"] = os.path.join(out_dir, "metrics.json")
    return out


# ---------- renderers ----------
NAVY, RULE, SOFT, MUTED = "#12355b", "#c3c2b7", "#f4f4f1", "#52514e"
CSS = """body{font:15px/1.55 -apple-system,'Segoe UI',Helvetica,Arial,sans-serif;color:#0b0b0b;max-width:1000px;margin:0 auto;padding:36px 24px 80px;background:#fff}
h1.doc{font-size:30px;line-height:1.2;margin:0 0 6px;color:#12355b}
h1.part{font-size:23px;margin:64px 0 8px;padding:10px 14px;background:#12355b;color:#fff;border-radius:3px}
h2{font-size:18px;margin:36px 0 8px;padding-bottom:4px;border-bottom:2px solid #12355b;color:#12355b}
.meta{color:#52514e;font-size:13px;margin:0 0 18px}.warn{background:#fdecea;border-left:4px solid #d03b3b;padding:10px 14px;font-weight:600}
.note{background:#f4f4f1;border-left:4px solid #898781;padding:8px 14px;color:#52514e;font-size:14px}
nav{background:#f4f4f1;padding:14px 22px;margin:22px 0;border-radius:3px;font-size:14px}nav b{display:block;margin-bottom:6px;color:#12355b}
nav a{color:#12355b;text-decoration:none}nav a:hover{text-decoration:underline}nav .l1{font-weight:600;margin-top:8px}nav .l2{padding-left:20px}
table{border-collapse:collapse;width:100%;margin:12px 0 18px;font-size:13.5px}th,td{border-bottom:1px solid #e1e0d9;padding:6px 10px;text-align:left;vertical-align:top}
th{background:#12355b;color:#fff;font-weight:600}tbody tr:nth-child(even){background:#f7f7f4}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
figure{margin:26px 0;text-align:center}img{max-width:100%;border:1px solid #e1e0d9}figcaption{color:#52514e;font-size:13.5px;margin:6px auto 0;max-width:860px;text-align:left}
@media print{h1.part{break-before:page}figure,table{break-inside:avoid}nav{display:none}}"""
_NUMERIC = re.compile(r"^[\s\d.,+\-/%naNA]+$")


def _num_cols(head, rows):
    """Columns to right-align: every filled cell holds only numbers ("41.7", "0.80 / 0.89", "n/a"). Two-column tables stay left-aligned."""
    if len(head) < 3:
        return set()
    return {j for j in range(1, len(head)) if rows and all(_NUMERIC.match(str(r[j])) for r in rows if str(r[j]))
            and any(ch.isdigit() for r in rows for ch in str(r[j]))}


def _headings(blocks):
    """(level, text, anchor) for every part and section heading, for the contents list."""
    return [(1 if b[0] == "h1" else 2, b[1], f"s{i}") for i, b in enumerate(blocks) if b[0] in ("h1", "h2")]


def write_html(blocks, path):
    e = html.escape
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{e(blocks[0][1])}</title><style>{CSS}</style></head><body>"]
    for i, b in enumerate(blocks):
        k = b[0]
        if k == "title":
            out.append(f"<h1 class='doc'>{e(b[1])}</h1>")
        elif k in ("meta", "warn", "note"):
            out.append(f"<p class='{k}'>{e(b[1])}</p>")
        elif k == "toc":
            out.append("<nav><b>Contents</b>" + "".join(f"<div class='l{lv}'><a href='#{a}'>{e(t)}</a></div>" for lv, t, a in _headings(blocks)) + "</nav>")
        elif k == "h1":
            out.append(f"<h1 class='part' id='s{i}'>{e(b[1])}</h1>")
        elif k == "h2":
            out.append(f"<h2 id='s{i}'>{e(b[1])}</h2>")
        elif k == "p":
            out.append(f"<p>{e(b[1])}</p>")
        elif k == "pb":
            out.append(f"<p><strong>{e(b[1])}</strong>{e(b[2])}</p>")
        elif k in ("ul", "ol"):
            out.append(f"<{k}>" + "".join(f"<li><strong>{e(lead)}</strong>{e(text)}</li>" for lead, text in b[1]) + f"</{k}>")
        elif k == "table":
            nc = _num_cols(b[1], b[2])
            td = lambda j, c: f"<td class='n'>{e(c)}</td>" if j in nc else f"<td>{e(c)}</td>"
            out.append("<table><thead><tr>" + "".join(f"<th class='n'>{e(h)}</th>" if j in nc else f"<th>{e(h)}</th>" for j, h in enumerate(b[1])) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(td(j, str(c)) for j, c in enumerate(row)) + "</tr>" for row in b[2]) + "</tbody></table>")
        elif k == "img" and b[1]:
            with open(b[1], "rb") as f:
                data = base64.b64encode(f.read()).decode()
            out.append(f"<figure><img alt='{e(b[2])}' src='data:image/png;base64,{data}'><figcaption>{e(b[2])}</figcaption></figure>")
    out.append("</body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    return path


def write_docx(blocks, path):
    from docx import Document
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Inches, Pt, RGBColor
    navy, muted = RGBColor(0x12, 0x35, 0x5B), RGBColor(0x52, 0x51, 0x4E)
    doc = Document()
    doc.styles["Normal"].font.name = "Calibri"
    doc.styles["Normal"].font.size = Pt(10.5)
    for name, size in (("Title", 24), ("Heading 1", 17), ("Heading 2", 13)):
        doc.styles[name].font.name = "Calibri"
        doc.styles[name].font.size = Pt(size)
        doc.styles[name].font.color.rgb = navy
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.9)
        s.top_margin = s.bottom_margin = Inches(0.9)

    def field(par, code):   # a live Word field, e.g. the page number
        for kind, text in (("begin", None), (None, code), ("end", None)):
            el = OxmlElement("w:fldChar" if kind else "w:instrText")
            if kind:
                el.set(qn("w:fldCharType"), kind)
            else:
                el.set(qn("xml:space"), "preserve")
                el.text = text
            par.add_run()._r.append(el)

    def shade(cell, colour):
        sh = OxmlElement("w:shd")
        sh.set(qn("w:val"), "clear")
        sh.set(qn("w:color"), "auto")
        sh.set(qn("w:fill"), colour)
        cell._tc.get_or_add_tcPr().append(sh)

    foot = doc.sections[0].footer.paragraphs[0]
    foot.add_run(f"{blocks[0][1]}  ·  page ").font.size = Pt(8)
    field(foot, "PAGE")
    foot.alignment = WD_ALIGN_PARAGRAPH.CENTER
    for b in blocks:
        k = b[0]
        if k == "title":
            doc.add_heading(b[1], 0)
        elif k == "toc":
            doc.add_paragraph().add_run("Contents").bold = True
            for lv, text, _ in _headings(blocks):
                p = doc.add_paragraph()
                p.paragraph_format.left_indent = Inches(0.3 * (lv - 1))
                p.paragraph_format.space_after = Pt(1)
                p.add_run(text).bold = lv == 1
        elif k == "h1":
            doc.add_page_break()
            doc.add_heading(b[1], 1)
        elif k == "h2":
            doc.add_heading(b[1], 2)
        elif k in ("meta", "note", "warn"):
            r = doc.add_paragraph().add_run(b[1])
            r.italic = k != "warn"
            r.bold = k == "warn"
            r.font.color.rgb = RGBColor(0xD0, 0x3B, 0x3B) if k == "warn" else muted
        elif k == "p":
            doc.add_paragraph(b[1])
        elif k == "pb":
            p = doc.add_paragraph()
            p.add_run(b[1]).bold = True
            p.add_run(b[2])
        elif k in ("ul", "ol"):
            for lead, text in b[1]:
                p = doc.add_paragraph(style="List Bullet" if k == "ul" else "List Number")
                if lead:
                    p.add_run(lead).bold = True
                p.add_run(text)
        elif k == "table":
            t = doc.add_table(rows=1, cols=len(b[1]))
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            nc = _num_cols(b[1], b[2])
            for j, (c, h) in enumerate(zip(t.rows[0].cells, b[1])):
                c.text = h
                shade(c, "12355B")
                if j in nc:
                    c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
            for i, row in enumerate(b[2]):
                cells = t.add_row().cells
                for j, (c, v) in enumerate(zip(cells, row)):
                    c.text = str(v)
                    if j in nc:
                        c.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.RIGHT
                    if i % 2:
                        shade(c, "F4F4F1")
            for i, row in enumerate(t.rows):
                for c in row.cells:
                    for p in c.paragraphs:
                        for r in p.runs:
                            r.font.size = Pt(9)
                            if i == 0:
                                r.bold = True
                                r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            doc.add_paragraph()
        elif k == "img" and b[1]:
            doc.add_picture(b[1], width=Inches(6.6))
            doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            doc.paragraphs[-1].paragraph_format.keep_with_next = True
            r = doc.add_paragraph().add_run(b[2])
            r.italic = True
            r.font.size = Pt(9)
            r.font.color.rgb = muted
    doc.save(path)
    return path


def write_pdf(blocks, path):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import HRFlowable, Image, KeepTogether, ListFlowable, ListItem, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    from reportlab.platypus.tableofcontents import TableOfContents
    navy, rule, soft, muted = (colors.HexColor(c) for c in (NAVY, RULE, SOFT, MUTED))
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13.5)
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10.5)
    num = ParagraphStyle("num", parent=cell, alignment=2)
    head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)
    headn = ParagraphStyle("headn", parent=head, alignment=2)
    cap = ParagraphStyle("cap", parent=body, fontSize=8.5, leading=11.5, textColor=muted, spaceBefore=4)
    note = ParagraphStyle("note", parent=body, textColor=muted, backColor=soft, borderPadding=(5, 7, 5, 7), leftIndent=7, rightIndent=7, spaceBefore=6, spaceAfter=8)
    meta = ParagraphStyle("meta", parent=body, textColor=muted, fontSize=9)
    warn = ParagraphStyle("warn", parent=note, textColor=colors.HexColor("#d03b3b"), backColor=colors.HexColor("#fdecea"), fontName="Helvetica-Bold")
    ttl = ParagraphStyle("ttl", parent=ss["Title"], fontName="Helvetica-Bold", fontSize=24, leading=29, alignment=0, textColor=navy, spaceAfter=4)
    h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=17, leading=21, textColor=colors.white, backColor=navy,
                        borderPadding=(7, 9, 7, 9), leftIndent=9, rightIndent=9, spaceBefore=4, spaceAfter=14)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12.5, leading=16, textColor=navy, spaceBefore=14, spaceAfter=2)
    e = html.escape
    width = letter[0] - 1.5 * inch
    max_h = letter[1] - 2.6 * inch   # tallest picture that still leaves room for its caption on one page
    title = blocks[0][1]

    class Doc(SimpleDocTemplate):
        def afterFlowable(self, fl):   # feed the table of contents and the PDF outline
            level = getattr(fl, "toc_level", None)
            if level is not None:
                key = f"toc{fl.toc_no}"
                self.canv.bookmarkPage(key)
                self.canv.addOutlineEntry(fl.getPlainText(), key, level, closed=level == 0)
                self.notify("TOCEntry", (level, fl.getPlainText(), self.page, key))

    def page(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(muted)
        canvas.setStrokeColor(rule)
        canvas.line(0.75 * inch, 0.6 * inch, letter[0] - 0.75 * inch, 0.6 * inch)
        canvas.drawString(0.75 * inch, 0.43 * inch, title)
        canvas.drawRightString(letter[0] - 0.75 * inch, 0.43 * inch, f"Page {doc.page}")
        canvas.restoreState()

    flow, held = [], []
    parts = any(b[0] == "h1" for b in blocks)
    for i, b in enumerate(blocks):
        k = b[0]
        if k == "title":
            flow += [Spacer(1, 30), Paragraph(e(b[1]), ttl), HRFlowable(width="100%", thickness=2, color=navy, spaceAfter=8)]
        elif k == "toc":
            toc = TableOfContents()
            toc.levelStyles = [ParagraphStyle("t1", parent=body, fontName="Helvetica-Bold", textColor=navy, spaceBefore=6, spaceAfter=0),
                               ParagraphStyle("t2", parent=body, leftIndent=16, spaceBefore=0, spaceAfter=0, leading=12.5)]
            flow += [Spacer(1, 10), Paragraph("Contents", h2), toc]
        elif k in ("h1", "h2"):
            p = Paragraph(e(b[1]), h1 if k == "h1" else h2)
            p.toc_level, p.toc_no = (0 if k == "h1" or not parts else 1), i   # a report with no parts has sections at the top level
            if k == "h1":
                flow += [PageBreak(), p]
            elif i + 1 < len(blocks) and blocks[i + 1][0] == "img":
                held = [p, HRFlowable(width="100%", thickness=0.8, color=navy, spaceAfter=6)]
                continue
            else:
                flow += [p, HRFlowable(width="100%", thickness=0.8, color=navy, spaceAfter=6)]
        elif k == "meta":
            flow.append(Paragraph(e(b[1]), meta))
        elif k == "note":
            flow.append(Paragraph(e(b[1]), note))
        elif k == "warn":
            flow.append(Paragraph(e(b[1]), warn))
        elif k == "p":
            flow.append(Paragraph(e(b[1]), body))
        elif k == "pb":
            flow.append(Paragraph(f"<b>{e(b[1])}</b>{e(b[2])}", body))
        elif k in ("ul", "ol"):
            items = [ListItem(Paragraph(f"<b>{e(lead)}</b>{e(text)}", body)) for lead, text in b[1]]
            flow.append(ListFlowable(items, bulletType="bullet" if k == "ul" else "1", leftIndent=16))
        elif k == "table":
            n = len(b[1])
            first = 0.2 if n > 5 else 0.3 if n > 3 else 0.34 if n > 2 else 0.4
            widths = [width * first] + [width * (1 - first) / (n - 1)] * (n - 1)
            nc = _num_cols(b[1], b[2])
            data = [[Paragraph(e(h), headn if j in nc else head) for j, h in enumerate(b[1])]] + [[Paragraph(e(str(c)), num if j in nc else cell) for j, c in enumerate(row)] for row in b[2]]
            t = Table(data, colWidths=widths, repeatRows=1)
            t.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.4, rule), ("BACKGROUND", (0, 0), (-1, 0), navy),
                                   ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, soft]),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]))
            flow += [Spacer(1, 4), t, Spacer(1, 8)]
        elif k == "img" and b[1]:
            iw, ih = ImageReader(b[1]).getSize()
            w, h = width, width * ih / iw
            if h > max_h:
                w, h = w * max_h / h, max_h
            if held and h > max_h - 0.5 * inch:
                w, h = w * (max_h - 0.5 * inch) / h, max_h - 0.5 * inch
            flow.append(KeepTogether(held + [Spacer(1, 8), Image(b[1], width=w, height=h), Paragraph(e(b[2]), cap), Spacer(1, 6)]))
            held = []
        flow.append(Spacer(1, 3))
    Doc(path, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch, topMargin=0.75 * inch, bottomMargin=0.85 * inch,
        title=title).multiBuild(flow, onFirstPage=page, onLaterPages=page)
    return path
