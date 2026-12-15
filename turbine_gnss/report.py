"""Build the test report (template sections R1 to R11) and write it as HTML, DOCX and PDF."""
import base64
import datetime as dt
import html
import json
import math
import os

import numpy as np

from . import __version__, analysis, figures
from .geom import Turbine, llh_to_enu

# (label, metric keys, decimals)
ROWS = [
    ("Mean C/N0, L1 band (dB-Hz)", ["cno_L1"], 1),
    ("Mean C/N0, L2 band (dB-Hz)", ["cno_L2"], 1),
    ("Mean signals tracked, L1 band", ["ntrk_L1"], 2),
    ("Mean signals tracked, L2 band", ["ntrk_L2"], 2),
    ("Cycle slips per hour, L1 band", ["slips_L1"], 1),
    ("Cycle slips per hour, L2 band", ["slips_L2"], 1),
    ("Code multipath RMS, MP1 (m)", ["mp_L1"], 2),
    ("Code multipath RMS, MP2 (m)", ["mp_L2"], 2),
    ("Mean satellites used", ["nused"], 2),
    ("Mean PDOP", ["pdop"], 2),
    ("3D fix availability (%)", ["fix"], 1),
    ("Horizontal error: mean / RMS / 95% (m)", ["h_mean", "h_rms", "h_95"], 2),
    ("Vertical error: mean / RMS / 95% (m)", ["v_mean", "v_rms", "v_95"], 2),
    ("Horizontal velocity error RMS (m/s)", ["vel_rms"], 3),
    ("Mean reported hAcc / vAcc (m)", ["hacc", "vacc"], 2),
    ("Jamming indicator, mean / max", ["jam_mean", "jam_max"], 1),
]
BASELINE_ROWS = [r for r in ROWS if r[1][0] in ("cno_L1", "cno_L2", "slips_L1", "slips_L2", "mp_L1", "mp_L2", "nused")] + [
    ("Horizontal error RMS (m)", ["h_rms"], 2), ("Vertical error RMS (m)", ["v_rms"], 2), ("Horizontal velocity error RMS (m/s)", ["vel_rms"], 3)]


def _num(v, d, sign=False):
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:+.{d}f}" if sign else f"{v:.{d}f}"


def _cells(m, keys, d, sign=False):
    return " / ".join(_num(m.get(k), d, sign) for k in keys)


def _diff(a, b):
    return {k: (a[k] - b[k]) for k in a if isinstance(a[k], (int, float)) and isinstance(b.get(k), (int, float))}


def _judge(diff, base):
    """How a main-session difference compares with the co-located baseline difference."""
    if diff is None or math.isnan(diff):
        return "n/a"
    if base is None or math.isnan(base):
        return "no baseline"
    return "exceeds" if abs(diff) > 2 * abs(base) and abs(diff) > 1e-9 else "within"


def _judge_text(j):
    return {"exceeds": "more than twice the co-located baseline difference, so it is attributed to the site",
            "within": "within twice the co-located baseline difference, so it is not attributed to the turbine",
            "no baseline": "not assessed against a noise floor because no baseline was run",
            "n/a": "not available"}[j]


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
        ant = tuple(sf["reference_llh"]) if sf.get("reference_llh") else (float(fp.pvt["lat"][good].mean()), float(fp.pvt["lon"][good].mean()), float(fp.pvt["h"][good].mean()))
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
    d = _diff(mf, mr)
    integ_f, integ_r = analysis.integrity(fp, t0, t1), analysis.integrity(rf, t0, t1)

    base = None
    if base_fp and base_rf:
        progress("Reading baseline files")
        ba, bb = analysis.load_ubx(base_fp), analysis.load_ubx(base_rf)
        b0, b1 = ba.clamp(*analysis.common_window(ba, bb), base_window, "baseline")
        ma, _ = analysis.metrics(ba.trim(b0, b1), None, None)
        mb, _ = analysis.metrics(bb.trim(b0, b1), None, None)
        bsearch = analysis.blade_search(ba.trim(b0, b1), bb.trim(b0, b1))
        base = dict(search=bsearch, a=ma, b=mb, diff={k: abs(v) for k, v in _diff(ma, mb).items()}, minutes=(b1 - b0) / 60000,
                    start=ba.utc(b0), stop=ba.utc(b1), names=(ba.meta.get("receiver_id") or ba.name, bb.meta.get("receiver_id") or bb.name))
    bd = base["diff"] if base else {}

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
        blade=figures.fig_blade(blade, figdir, stamp),
        slips=figures.fig_slips(fpt, rft, af, ar, turbine, figdir, stamp, search["segments"]),
        pos=figures.fig_position(fpt, rft, af, ar, mf, mr, figdir, stamp),
        sats=figures.fig_sats_pdop(fpt, rft, figdir, stamp),
        rf=figures.fig_spectrum(fpt, rft, figdir, stamp),
    )

    # ---------- narrative ----------
    B = []
    test = site.get("test", {})
    start, stop = fp.utc(t0), fp.utc(t1)
    hours = (t1 - t0) / 3.6e6
    title = test.get("title") or "Wind Turbine GNSS Field Test Report"
    B.append(("title", title))
    B.append(("meta", f"Test date {start:%d %B %Y} · generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC by turbine_gnss {__version__}"))
    if simulated:
        B.append(("warn", "SIMULATED DATA. At least one input file came from the simulator. Every number and figure in this report is fictitious."))
    B.append(("note", "Text in this report is generated from the data by fixed rules. Sections marked [Engineer] need a person's judgement before the report is issued."))

    jh = _judge(d.get("h_rms"), bd.get("h_rms"))
    jv = _judge(d.get("v_rms"), bd.get("v_rms"))
    js = _judge(d.get("slips_L1"), bd.get("slips_L1"))
    has_rotor = mf["rotor_fraction"] > 0
    rot_drop = (mr["cno_rotor_L1"] - mf["cno_rotor_L1"]) if has_rotor else float("nan")
    modulated = search["detected"]
    slip_total_f = mf["slipcount_L1"] + mf["slipcount_L2"]
    slip_total_r = mr["slipcount_L1"] + mr["slipcount_L2"]
    slip_rotor = mf["slipcount_rotor_L1"] + mf["slipcount_rotor_L2"]

    B.append(("h2", "R1. Summary"))
    B.append(("p", f"Two receivers logged {hours * 60:.0f} minutes of concurrent data from {_hm(start)} to {_hm(stop)} UTC at {fp.rate_hz:g} Hz, "
                   f"one in the turbine footprint and one at the reference site. "
                   + (f"The footprint antenna was {sf['distance_to_tower_m']:g} m from the tower on a bearing of {sf['bearing_to_tower_deg']:g} degrees to it"
                      + (", computed from the turbine coordinates in the site file." if geom == "coordinates" else ".") if turbine else
                      "No turbine measurements were taken. The affected signals are identified from the data: two-minute windows whose signal strength is modulated at a blade-like rate that the reference receiver does not see." if modulated else
                      "No turbine measurements were taken and no blade-rate modulation was found, so results are not split into affected and unaffected signals.")))
    s1 = (f"Mean L1 C/N0 was {_num(mf['cno_L1'], 1)} dB-Hz in the footprint against {_num(mr['cno_L1'], 1)} at the reference ({_num(d['cno_L1'], 1, True)} dB)."
          + (f" For observations {zone} it was {_num(mf['cno_rotor_L1'], 1)} against {_num(mr['cno_rotor_L1'], 1)} ({_num(-rot_drop, 1, True)} dB)." if has_rotor else ""))
    if modulated:
        s2 = (f"Yes. {search['n_hit']} of {search['n_windows']} two-minute signal windows, on {len(search['sats'])} satellites, show a spectral peak near "
              f"{search['f_med']:.2f} Hz (range {search['f_lo']:.2f} to {search['f_hi']:.2f} Hz) that the reference receiver does not show for the same satellites at the same time. "
              f"For a three-blade rotor that rate is about {search['rpm3']:.0f} rpm."
              + (f" The blade-passing frequency timed in the field log is {fbp[0]:.2f} Hz." if fbp else " No blade-pass timing was recorded to compare it with."))
    elif search["n_windows"]:
        s2 = f"No. None of the {search['n_windows']} two-minute signal windows showed a consistent periodic peak between 0.2 and 2 Hz that was absent at the reference."
    else:
        s2 = "Not assessed: the data rate or session length was too low for the search."
    s3 = (f"L1 cycle slips were {mf['slips_L1']:.1f} per hour in the footprint against {mr['slips_L1']:.1f} at the reference; this difference is {_judge_text(js)}. "
          f"Code multipath RMS (MP1) was {_num(mf['mp_L1'], 2)} m against {_num(mr['mp_L1'], 2)} m.")
    s4 = (f"Horizontal RMS error was {mf['h_rms']:.2f} m against {mr['h_rms']:.2f} m ({d['h_rms']:+.2f} m); this is {_judge_text(jh)}. "
          f"Vertical RMS differed by {d['v_rms']:+.2f} m, which is {_judge_text(jv)}. "
          f"Mean satellites used: {mf['nused']:.1f} against {mr['nused']:.1f}; 3D fix availability: {mf['fix']:.1f}% against {mr['fix']:.1f}%.")
    B.append(("ol", [("Blocking and weakening: ", s1), ("Blade modulation: ", s2), ("Cycle slips and multipath: ", s3), ("Navigation solution: ", s4)]))

    B.append(("h2", "R2. Test record"))
    tw = lambda m, k, default="not recorded": str(m.get(k)) if m.get(k) not in (None, "") else default
    rec = [
        ("Test date", f"{start:%d %B %Y}"),
        ("Personnel", tw(test, "personnel")),
        ("Turbine manufacturer and model", tw(st, "model")),
        ("Hub height and rotor diameter (m)", f"{tw(st, 'hub_height_m')} and {tw(st, 'rotor_diameter_m')}"),
        ("Tower base coordinates", f"{tw(st, 'tower_lat')}, {tw(st, 'tower_lon')}"),
        ("Footprint antenna: distance (m) and bearing (deg) to tower", f"{tw(sf, 'distance_to_tower_m', 'not measured')} m, {tw(sf, 'bearing_to_tower_deg', 'not measured')} deg"),
        ("Footprint antenna position note", tw(sf, "position_note")),
        ("Turbine geometry source", {"measured": "measured on site", "coordinates": "computed from turbine coordinates and published dimensions"}.get(geom, "none: affected signals identified from the data")),
        ("Turbine state (observed)", tw(test, "turbine_state")),
        ("Footprint antenna height (m)", tw(sf, "antenna_height_m", tw(fp.meta, "antenna_height_m"))),
        ("Reference antenna distance from turbine", f"{tw(sr, 'distance_from_turbine_km')} km"),
        ("Reference antenna height (m)", tw(sr, "antenna_height_m", tw(rf.meta, "antenna_height_m"))),
        ("Receiver IDs (footprint / reference)", f"{tw(fp.meta, 'receiver_id')} / {tw(rf.meta, 'receiver_id')}"),
        ("Antennas (footprint / reference)", f"{tw(fp.meta, 'antenna')} / {tw(rf.meta, 'antenna')}"),
        ("Firmware (footprint / reference)", f"{(fp.ver or {}).get('fw') or tw(fp.meta, 'firmware')} / {(rf.ver or {}).get('fw') or tw(rf.meta, 'firmware')}"),
        ("Receiver configuration", tw(fp.meta, "config")),
        ("Baseline session (UTC)", f"{_hm(base['start'])} to {_hm(base['stop'])}" if base else "not run"),
        ("Main session, common window (UTC)", f"{_hm(start)} to {_hm(stop)}"),
        ("Data files", f"{fp.name} ({os.path.getsize(fp.path) / 1e6:.0f} MB); {rf.name} ({os.path.getsize(rf.path) / 1e6:.0f} MB)"),
        ("Weather", tw(test, "weather")),
    ]
    B.append(("table", ["Item", "Value"], rec))

    B.append(("h2", "R3. Deviations from the plan"))
    B.append(("ul", [("", x) for x in test.get("deviations", [])]) if test.get("deviations") else ("p", "[Engineer] None recorded in the site file. List anything done differently from the test plan, or write \"None\"."))

    B.append(("h2", "R4. Turbine state during the session"))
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
        B.append(("p", "No field log was kept." + (f" From the data, the blade-passing frequency was about {search['f_med']:.2f} Hz ({search['f_lo']:.2f} to {search['f_hi']:.2f} Hz), "
                       f"or roughly {search['rpm3']:.0f} rpm for a three-blade rotor, so the turbine was turning during at least {search['minutes']:.0f} minutes of signal windows." if modulated else
                       " The data shows no blade-rate modulation, so it cannot confirm that the turbine was turning.")
                       + f" Observed state from the site file: {tw(test, 'turbine_state')}."))

    B.append(("h2", "R5. Data integrity"))
    gaps = lambda g: "0" if not g["gaps"] else "; ".join(f"{n} epoch(s) at {_hm(t)}" for t, n in g["gaps"][:5]) + (f"; and {len(g['gaps']) - 5} more" if len(g["gaps"]) > 5 else "")
    ov = lambda g: "not logged" if g["overruns"] is None else str(g["overruns"]) + (" (transmit buffer errors flagged)" if g["tx_errors"] else "")
    clean = not integ_f["gaps"] and not integ_r["gaps"]
    B.append(("p", "Both files are complete over the common window." if clean else "At least one file has missing epochs; see the table. Metrics use the epochs each receiver logged inside the common window."))
    B.append(("table", ["Check", "Footprint", "Reference"], [
        ("Epochs expected / logged", f"{integ_f['expected']:,} / {integ_f['logged']:,}", f"{integ_r['expected']:,} / {integ_r['logged']:,}"),
        ("Epoch gaps", gaps(integ_f), gaps(integ_r)),
        ("Receiver output overruns (MON-COMMS)", ov(integ_f), ov(integ_r)),
        ("Common time window used (UTC)", f"{_hm(start)} to {_hm(stop)}", f"{_hm(start)} to {_hm(stop)}"),
    ]))

    B.append(("h2", "R6. Co-located baseline"))
    if base:
        B.append(("p", f"Blade-rate search on the baseline pair, as a control: {base['search']['n_hit']} of {base['search']['n_windows']} windows flagged"
                       + (" (none expected, since both receivers sat together away from the turbine)." if not base["search"]["detected"] else ". A detection here means the search is not specific to the turbine; treat the main-session detection with caution.")))
        B.append(("p", f"Both receivers ran side by side for {base['minutes']:.0f} minutes. The differences below are the noise floor: a main-session difference is attributed to the site only when it is more than twice the baseline difference. Position error here is measured about each receiver's own mean."))
        B.append(("table", ["Metric", f"Receiver {base['names'][0]}", f"Receiver {base['names'][1]}", "Difference"],
                  [(lab, _cells(base["a"], keys, dec + 1 if dec < 3 else dec), _cells(base["b"], keys, dec + 1 if dec < 3 else dec), _cells(base["diff"], keys, dec + 1 if dec < 3 else dec)) for lab, keys, dec in BASELINE_ROWS]))
    else:
        B.append(("p", "No baseline files were supplied. Without a co-located baseline there is no measured noise floor, so no difference in this report can be firmly attributed to the turbine."))

    B.append(("h2", "R7. Results"))
    if turbine:
        B.append(("p", f"{mf['sats_rotor']} satellites passed behind the rotor disc and {mf['sats_tower']} behind the tower; {100 * mf['rotor_fraction']:.0f}% of footprint observations were behind the rotor."))
    elif modulated:
        B.append(("p", f"{mf['sats_rotor']} satellites showed blade-rate modulation; {100 * mf['rotor_fraction']:.0f}% of footprint observations fall in modulated windows. "
                       f"Those windows centre on azimuth {search['az']:.0f} degrees and span {search['el_lo']:.0f} to {search['el_hi']:.0f} degrees elevation, which is where the turbine should stand as seen from the antenna."))
    B.append(("table", ["Metric", "Footprint", "Reference", "Difference", "Baseline difference"],
              [(lab, _cells(mf, keys, dec), _cells(mr, keys, dec), _cells(d, keys, dec, True), _cells(bd, keys, dec) if base else "not run") for lab, keys, dec in ROWS]))
    if mf["ref_is_mean"] or mr["ref_is_mean"]:
        B.append(("note", "Position error is measured about each session's own mean position because no reference coordinates were supplied. It shows scatter only: a constant position bias would not appear."))
    if has_rotor:
        if not turbine:
            B.append(("note", "The modulated windows were selected because their signal strength dips, so lower C/N0 inside them is expected by construction. Cycle slips and multipath in those windows are independent of the selection."))
        B.append(("p", f"For observations {zone} only, footprint against reference: mean L1 C/N0 {_num(mf['cno_rotor_L1'], 1)} against {_num(mr['cno_rotor_L1'], 1)} dB-Hz, "
                       f"L2 {_num(mf['cno_rotor_L2'], 1)} against {_num(mr['cno_rotor_L2'], 1)} dB-Hz; MP1 RMS {_num(mf['mp_rotor_L1'], 2)} against {_num(mr['mp_rotor_L1'], 2)} m, "
                       f"MP2 RMS {_num(mf['mp_rotor_L2'], 2)} against {_num(mr['mp_rotor_L2'], 2)} m."))
    B.append(("img", figs["sky"], "Figure 1. L1 C/N0 on the sky at both sites, and footprint minus reference for matching 30 second bins."
              + (" The black outline is the rotor disc and tower as seen from the footprint antenna." if turbine else "")
              + (" Black rings mark two-minute windows with blade-rate modulation." if modulated else "")))
    B.append(("img", figs["elev"], "Figure 2. Mean C/N0 against elevation, per band. The shaded span is the range of elevations the rotor covers."))
    if figs["blade"]:
        cap = f"Figure 3. {blade['sat']} L1 C/N0 during detected modulation ({blade['minutes']:.0f} minutes of modulated windows in total), and its spectrum at both sites."
        if modulated and blade.get("peak"):
            cap += f" Footprint C/N0 dips from about {blade['dip_from']:.0f} to {blade['dip_to']:.0f} dB-Hz; the spectrum peaks at {blade['peak']:.2f} Hz."
        B.append(("img", figs["blade"], cap))
    else:
        B.append(("p", "Figure 3 (blade modulation) was not produced: no blade-rate modulation was detected."))
    B.append(("img", figs["slips"], f"Figure 4. Cycle slip locations. Footprint: {slip_total_f} slips" + (f", {slip_rotor} of them {zone}" if has_rotor else "") + f". Reference: {slip_total_r} slips."))
    B.append(("img", figs["pos"], "Figure 5. Horizontal position error scatter at each site, and horizontal error against time."))
    B.append(("img", figs["sats"], "Figure 6. Satellites used and PDOP against time."))
    if figs["rf"]:
        B.append(("img", figs["rf"], "Figure 7. Mean RF spectrum per RF block (MON-SPAN) at both sites."))
    else:
        B.append(("p", "Figure 7 (RF spectrum) was not produced: MON-SPAN was not logged by both receivers."))

    B.append(("h2", "R8. Results by turbine state"))
    B.append(("p", "[Engineer] Not produced automatically. If controlled turbine states were run (plan section 7), rerun this tool on each state's time window and compare the R7 tables."))

    B.append(("h2", "R9. Discussion"))
    B.append(("pb", "1. Does the turbine block or weaken signals? ", s1 + f" The whole-sky difference of {_num(d['cno_L1'], 1, True)} dB is {_judge_text(_judge(d.get('cno_L1'), bd.get('cno_L1')))} (Figures 1 and 2)."))
    B.append(("pb", "2. Does the rotor modulate the signals? ", s2 + (" (Figure 3)" if figs["blade"] else "")))
    extra = f" {slip_rotor} of the {slip_total_f} footprint slips ({100 * slip_rotor / slip_total_f:.0f}%) fell in the {100 * mf['rotor_fraction']:.0f}% of observations {zone}." if has_rotor and slip_total_f else ""
    B.append(("pb", "3. Does the turbine increase cycle slips and multipath? ", s3 + extra + f" The MP1 difference of {_num(d['mp_L1'], 2, True)} m is {_judge_text(_judge(d.get('mp_L1'), bd.get('mp_L1')))} (Figure 4)."))
    B.append(("pb", "4. Does this change the navigation solution? ", s4 + f" Reported hAcc differed by {d['hacc']:+.2f} m (Figures 5 and 6)."))
    B.append(("p", "[Engineer] Add interpretation: which effects matter for the customer's use, and anything in the field log (vehicles, weather, turbine behaviour) that could explain a result."))

    B.append(("h2", "R10. Conclusions and recommendations"))
    facts = []
    if has_rotor and not math.isnan(rot_drop):
        facts.append(("", f"Signals {zone} were {rot_drop:.1f} dB weaker on L1 than the same signals at the reference site."))
    if search["n_windows"]:
        facts.append(("", f"Blade-rate modulation of C/N0 was {'detected near %.2f Hz on %d satellites' % (search['f_med'], len(search['sats'])) if modulated else 'not detected'}."))
    facts.append(("", f"Cycle-slip rate in the footprint was {mf['slips_L1'] / mr['slips_L1']:.1f} times the reference rate on L1 ({_judge_text(js)})." if mr["slips_L1"] > 0 else f"L1 cycle slips: {mf['slips_L1']:.1f} per hour in the footprint, none at the reference."))
    facts.append(("", f"Horizontal RMS error differed by {d['h_rms']:+.2f} m ({_judge_text(jh)})."))
    facts.append(("", f"Vertical RMS error differed by {d['v_rms']:+.2f} m ({_judge_text(jv)})."))
    facts.append(("", f"Satellites used, PDOP and fix availability differed by {d['nused']:+.2f}, {d['pdop']:+.2f} and {d['fix']:+.1f} percentage points."))
    facts.append(("", f"Jamming indicator: mean {mf['jam_mean']:.1f} in the footprint against {mr['jam_mean']:.1f} at the reference."))
    B.append(("ul", facts))
    B.append(("p", "These results describe one turbine, one antenna position, one receiver type and one session. They do not show how the effect changes with distance, bearing, turbine state or positioning mode."))
    if not turbine and not modulated:
        B.append(("p", "Turbine dimensions, rotor speed and rotor direction were not measured and no blade-rate modulation was found, so no signals were identified as affected and no effect is attributed to the turbine. "
                       "Signals the turbine blocked or reflected without modulating them would not be found by this search."))
    elif not turbine:
        B.append(("p", "Turbine dimensions, rotor speed and rotor direction were not measured. The effect is attributed to the turbine on three grounds: the footprint receiver was near it, the reference receiver saw the same satellites without the effect, and the modulation rate fits a turning rotor. "
                       "Signals the turbine blocked or reflected without modulating them are not in the affected set, so the figures for that set understate the turbine's total reach."))
    B.append(("p", "[Engineer] State the conclusions for the customer and the recommended follow-up testing."))

    B.append(("h2", "R11. Appendices"))
    files = [("", f"Footprint file: {fp.name}"), ("", f"Reference file: {rf.name}")]
    if base:
        files += [("", f"Baseline files: {os.path.basename(base_fp)}; {os.path.basename(base_rf)}")]
    files += [("", f"Analysis: turbine_gnss {__version__}; cycle slips counted as carrier lock-time resets; multipath from dual-frequency code-minus-carrier combinations with the mean removed per arc (arcs under 30 s dropped); observations below {analysis.MIN_EL:g} degrees elevation excluded; blade-rate search over two-minute windows of each satellite's L1 C/N0 (peak between 0.2 and 2 Hz more than 10 times the median, absent at the reference, at least three windows agreeing within 20%)."),
              ("", "Reference coordinates: " + ("supplied in the site file" if not (mf["ref_is_mean"] or mr["ref_is_mean"]) else "session mean position (scatter only)") + "."),
              ("", "[Engineer] Attach site photos, sky-view photos and the scanned field log sheets.")]
    B.append(("ul", files))
    for letter, (label, ds, arr, m) in zip("AB", (("footprint", fpt, af, mf), ("reference", rft, ar, mr))):
        B.append(("h2", f"Appendix {letter}. {label.capitalize()} receiver data"))
        for i, (path, cap) in enumerate(figures.data_figures(ds, arr, m, figdir, label, stamp), start=1):
            B.append(("img", path, f"Figure {letter}{i}. {cap}"))

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(dict(footprint=mf, reference=mr, difference=d, baseline_difference=bd, blade=dict(sat=blade["sat"], peak_hz=blade["peak"], ratio=blade["ratio"]) if blade else None,
                       search={k: v for k, v in search.items() if k not in ("segments", "A", "B")}, baseline_search_hits=base["search"]["n_hit"] if base else None,
                       geometry=dict(source=geom, distance_m=sf.get("distance_to_tower_m"), bearing_deg=sf.get("bearing_to_tower_deg")),
                       window_utc=[start.isoformat(), stop.isoformat()]), f, indent=1, default=str)
    out = {}
    stem = os.path.join(out_dir, f"turbine_gnss_report_{start:%Y%m%d}")
    for fmt, fn in (("html", write_html), ("docx", write_docx), ("pdf", write_pdf)):
        if fmt in formats:
            progress(f"Writing {fmt.upper()}")
            out[fmt] = fn(B, f"{stem}.{fmt}")
    out["metrics"] = os.path.join(out_dir, "metrics.json")
    return out


# expected output per second for each message under the logger's configuration (None: event driven)
MSG_RATE = {"RXM-RAWX": "rate", "NAV-PVT": "rate", "NAV-SAT": 1, "NAV-SIG": 1, "NAV-DOP": 1, "NAV-CLOCK": 1,
            "MON-RF": 1, "MON-COMMS": 1, "MON-SPAN": 0.1, "RXM-SFRBX": None, "MON-VER": None}


def run_single(path, site=None, out_dir="report", formats=("html", "docx", "pdf"), progress=print, window=None):
    """One receiver, no comparison: what was logged and how good it was. Returns {format: path}.
    `window` is an optional (start, end) UTC datetime pair to report on part of the recording."""
    site = site or {}
    os.makedirs(out_dir, exist_ok=True)
    progress(f"Reading {os.path.basename(path)}")
    full = analysis.load_ubx(path)
    t0, t1 = full.clamp(int(full.raw["tk"].min()), int(full.raw["tk"].max()), window)
    ds = full.trim(t0, t1)   # records stamped before the receiver knew the time fall outside this window
    progress("Computing metrics")
    st = dict(site.get("site", {}) or site.get("footprint", {}) or site.get("reference", {}))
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
    rx = tw(ds.meta, "receiver_id", ds.name)
    B = [("title", test.get("title") or "GNSS Receiver Data Report: single receiver")]
    B.append(("meta", f"Data date {start:%d %B %Y} · generated {dt.datetime.now(dt.timezone.utc):%Y-%m-%d %H:%M} UTC by turbine_gnss {__version__}"))
    if stamp:
        B.append(("warn", "SIMULATED DATA. The input file came from the simulator. Every number and figure in this report is fictitious."))
    B.append(("note", "One receiver only. This report describes what the receiver logged and how well it performed. It makes no comparison between sites and draws no conclusion about a turbine."))

    B.append(("h2", "1. Summary"))
    B.append(("ul", [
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
        ("Data date", f"{start:%d %B %Y}"),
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
         + ("" if full.msg_counts.get("RXM-RAWX", 0) == integ["logged"] else " (the rest came before the receiver tracked any signal)")),
        ("Epochs expected / logged, first to last signal", f"{integ['expected']:,} / {integ['logged']:,}"),
        ("Epoch gaps", gaps),
        ("Receiver output overruns (MON-COMMS)", "not logged" if integ["overruns"] is None else str(integ["overruns"]) + (" (transmit buffer errors flagged)" if integ["tx_errors"] else "")),
        ("Logger's own counts (epochs, gaps, overruns)", f"{tw(ds.meta, 'epochs')}, {tw(ds.meta, 'epoch_gaps')}, {tw(ds.meta, 'overruns')}"),
    ]))
    dur = (dt.datetime.fromisoformat(ds.meta["stop_utc"]) - dt.datetime.fromisoformat(ds.meta["start_utc"])).total_seconds() \
        if ds.meta.get("start_utc") and ds.meta.get("stop_utc") else (t1 - t0) / 1000
    inv = []
    for name, n in sorted(full.msg_counts.items(), key=lambda kv: -kv[1]):
        exp = MSG_RATE.get(name)
        exp = ds.rate_hz if exp == "rate" else exp
        inv.append((name, f"{n:,}", f"{n / dur:.2f}" if dur > 0 else "n/a", "event driven" if exp is None else f"{exp:g}",
                    "" if exp is None or dur <= 0 else ("ok" if n >= 0.95 * exp * dur else "LOW")))
    B.append(("p", f"Every message in the file, over the whole logging run ({dur / 60:.1f} minutes). \"LOW\" marks a message logged at under 95% of its configured rate."))
    B.append(("table", ["Message", "Count", "Logged per second", "Configured per second", "Check"], inv))

    B.append(("h2", "5. Results"))
    B.append(("table", ["Metric", "Value"], [(lab, _cells(m, keys, dec)) for lab, keys, dec in ROWS]))
    if m["ref_is_mean"]:
        B.append(("note", "Position error is measured about the session's mean position because no reference coordinates were supplied. It shows scatter only."))

    B.append(("h2", "6. Figures"))
    for i, (p, cap) in enumerate(figs, start=1):
        B.append(("img", p, f"Figure {i}. {cap}"))

    B.append(("h2", "7. Method"))
    B.append(("ul", [
        ("", f"Analysis: turbine_gnss {__version__}. Metrics use the raw measurement window; records stamped before the receiver had valid time are left out."),
        ("", f"Observations below {analysis.MIN_EL:g} degrees elevation are excluded. Cycle slips are carrier lock-time resets. Multipath is the dual-frequency code-minus-carrier combination with the mean removed per arc; arcs under 30 s are dropped."),
        ("", "Position, velocity and reported-accuracy figures, and the PDOP and hAcc/vAcc metrics, use only epochs the receiver flagged as a valid fix (gnssFixOK). The DOP figure leaves out epochs with no solution."),
    ]))

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(dict(receiver=m, integrity=dict(expected=integ["expected"], logged=integ["logged"], gaps=len(integ["gaps"]), overruns=integ["overruns"]),
                       messages=full.msg_counts, window_utc=[start.isoformat(), stop.isoformat()]), f, indent=1, default=str)
    out = {}
    stem = os.path.join(out_dir, f"gnss_single_report_{start:%Y%m%d}")
    for fmt, fn in (("html", write_html), ("docx", write_docx), ("pdf", write_pdf)):
        if fmt in formats:
            progress(f"Writing {fmt.upper()}")
            out[fmt] = fn(B, f"{stem}.{fmt}")
    out["metrics"] = os.path.join(out_dir, "metrics.json")
    return out


# ---------- renderers ----------
CSS = """body{font:15px/1.5 -apple-system,'Segoe UI',Helvetica,Arial,sans-serif;color:#0b0b0b;max-width:980px;margin:32px auto;padding:0 20px;background:#fff}
h1{font-size:26px;margin-bottom:4px}h2{font-size:19px;margin-top:34px;border-bottom:1px solid #e1e0d9;padding-bottom:4px}
.meta{color:#52514e;font-size:13px}.warn{background:#fdecea;border-left:4px solid #d03b3b;padding:10px 14px;font-weight:600}
.note{background:#f4f4f1;border-left:4px solid #898781;padding:8px 14px;color:#52514e;font-size:14px}
table{border-collapse:collapse;width:100%;margin:12px 0;font-size:14px}th,td{border:1px solid #e1e0d9;padding:6px 9px;text-align:left;vertical-align:top}
th{background:#f4f4f1}figure{margin:22px 0}img{max-width:100%}figcaption{color:#52514e;font-size:14px;margin-top:4px}"""


def write_html(blocks, path):
    e = html.escape
    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'><title>{e(blocks[0][1])}</title><style>{CSS}</style></head><body>"]
    for b in blocks:
        k = b[0]
        if k == "title":
            out.append(f"<h1>{e(b[1])}</h1>")
        elif k in ("meta", "warn", "note"):
            out.append(f"<p class='{k}'>{e(b[1])}</p>")
        elif k == "h2":
            out.append(f"<h2>{e(b[1])}</h2>")
        elif k == "p":
            out.append(f"<p>{e(b[1])}</p>")
        elif k == "pb":
            out.append(f"<p><strong>{e(b[1])}</strong>{e(b[2])}</p>")
        elif k in ("ul", "ol"):
            out.append(f"<{k}>" + "".join(f"<li><strong>{e(lead)}</strong>{e(text)}</li>" for lead, text in b[1]) + f"</{k}>")
        elif k == "table":
            out.append("<table><thead><tr>" + "".join(f"<th>{e(h)}</th>" for h in b[1]) + "</tr></thead><tbody>"
                       + "".join("<tr>" + "".join(f"<td>{e(str(c))}</td>" for c in row) + "</tr>" for row in b[2]) + "</tbody></table>")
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
    from docx.shared import Inches, Pt, RGBColor
    doc = Document()
    doc.styles["Normal"].font.size = Pt(10.5)
    for s in doc.sections:
        s.left_margin = s.right_margin = Inches(0.9)
    for b in blocks:
        k = b[0]
        if k == "title":
            doc.add_heading(b[1], 0)
        elif k == "h2":
            doc.add_heading(b[1], 1)
        elif k in ("meta", "note", "warn"):
            r = doc.add_paragraph().add_run(b[1])
            r.italic = k != "warn"
            r.bold = k == "warn"
            r.font.color.rgb = RGBColor(0xD0, 0x3B, 0x3B) if k == "warn" else RGBColor(0x52, 0x51, 0x4E)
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
            t.style = "Light Grid Accent 1"
            for c, h in zip(t.rows[0].cells, b[1]):
                c.text = h
            for row in b[2]:
                for c, v in zip(t.add_row().cells, row):
                    c.text = str(v)
            for row in t.rows:
                for c in row.cells:
                    for p in c.paragraphs:
                        for r in p.runs:
                            r.font.size = Pt(9)
            doc.add_paragraph()
        elif k == "img" and b[1]:
            doc.add_picture(b[1], width=Inches(6.6))
            r = doc.add_paragraph().add_run(b[2])
            r.italic = True
            r.font.size = Pt(9)
    doc.save(path)
    return path


def write_pdf(blocks, path):
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import inch
    from reportlab.lib.utils import ImageReader
    from reportlab.platypus import Image, KeepTogether, ListFlowable, ListItem, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
    ss = getSampleStyleSheet()
    body = ParagraphStyle("body", parent=ss["BodyText"], fontSize=9.5, leading=13)
    cell = ParagraphStyle("cell", parent=body, fontSize=8, leading=10)
    head = ParagraphStyle("head", parent=cell, fontName="Helvetica-Bold")
    cap = ParagraphStyle("cap", parent=body, fontSize=8.5, textColor=colors.HexColor("#52514e"), fontName="Helvetica-Oblique")
    note = ParagraphStyle("note", parent=body, textColor=colors.HexColor("#52514e"), fontName="Helvetica-Oblique")
    warn = ParagraphStyle("warn", parent=body, textColor=colors.HexColor("#d03b3b"), fontName="Helvetica-Bold")
    e = html.escape
    width = letter[0] - 1.5 * inch
    flow = []
    for b in blocks:
        k = b[0]
        if k == "title":
            flow.append(Paragraph(e(b[1]), ss["Title"]))
        elif k == "h2":
            flow += [Spacer(1, 8), Paragraph(e(b[1]), ss["Heading2"])]
        elif k in ("meta", "note"):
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
            first = 0.34 if n > 2 else 0.4
            widths = [width * first] + [width * (1 - first) / (n - 1)] * (n - 1)
            data = [[Paragraph(e(h), head) for h in b[1]]] + [[Paragraph(e(str(c)), cell) for c in row] for row in b[2]]
            t = Table(data, colWidths=widths, repeatRows=1)
            t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#c3c2b7")), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f0efec")),
                                   ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]))
            flow += [Spacer(1, 4), t, Spacer(1, 6)]
        elif k == "img" and b[1]:
            iw, ih = ImageReader(b[1]).getSize()
            h = width * ih / iw
            flow.append(KeepTogether([Spacer(1, 6), Image(b[1], width=width, height=h), Paragraph(e(b[2]), cap)]))
        flow.append(Spacer(1, 4))
    SimpleDocTemplate(path, pagesize=letter, leftMargin=0.75 * inch, rightMargin=0.75 * inch, topMargin=0.75 * inch, bottomMargin=0.75 * inch,
                      title=blocks[0][1]).build(flow)
    return path
